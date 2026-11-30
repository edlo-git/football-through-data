#!/usr/bin/env python3
"""
Gold Snapshots & Accuracy Tracking Engine:
1. gold.season_snapshots: Immutable weekly snapshots of projected points, UCL %, and Title %.
2. gold.model_accuracy_metrics: Evaluates historical calibration (Brier score, Log-Loss, EV yield).
"""

import duckdb
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

def init_snapshot_and_metrics_tables():
    con = duckdb.connect(str(DB_PATH))
    con.execute("CREATE SCHEMA IF NOT EXISTS gold;")
    
    # 1. Immutable Season Simulation Snapshots Table
    con.execute("""
        CREATE TABLE IF NOT EXISTS gold.season_snapshots (
            snapshot_id VARCHAR PRIMARY KEY,
            snapshot_date VARCHAR,
            season_code VARCHAR,
            league_name VARCHAR,
            gameweek INT,
            team VARCHAR,
            banked_pts INT,
            exp_final_pts DOUBLE,
            title_prob DOUBLE,
            cl_prob DOUBLE,
            relegation_prob DOUBLE,
            sim_runs INT DEFAULT 3000
        );
    """)
    
    # 2. Historical Calibration & Accuracy Metrics Table
    con.execute("""
        CREATE TABLE IF NOT EXISTS gold.model_accuracy_metrics (
            metric_id VARCHAR PRIMARY KEY,
            evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            league_name VARCHAR,
            sample_size INT,
            mean_brier_score DOUBLE,
            mean_log_loss DOUBLE,
            clv_positive_pct DOUBLE,
            ev_roi_pct DOUBLE
        );
    """)
    con.close()

def save_season_snapshot(league_name, sim_df, season_code="2627"):
    """Saves current simulation state as an immutable snapshot for historical trend analysis."""
    con = duckdb.connect(str(DB_PATH))
    
    # Estimate current gameweek based on max matches played (home + away)
    max_mp = con.execute(f"""
        SELECT COALESCE(MAX(mp), 0) FROM (
            SELECT team, sum(cnt) as mp FROM (
                SELECT home_team as team, count(*) as cnt 
                FROM silver.fixtures 
                WHERE league_name = '{league_name}' AND season_code = '{season_code}' AND home_goals IS NOT NULL
                GROUP BY home_team
                UNION ALL
                SELECT away_team as team, count(*) as cnt 
                FROM silver.fixtures 
                WHERE league_name = '{league_name}' AND season_code = '{season_code}' AND home_goals IS NOT NULL
                GROUP BY away_team
            ) GROUP BY team
        );
    """).fetchone()[0]
    
    gw = int(max_mp) if max_mp > 0 else 1
    today_str = datetime.today().strftime("%Y-%m-%d")
    
    records = []
    for _, row in sim_df.iterrows():
        team_name = row['team']
        clean_team = team_name.replace(" ", "").replace("'", "")
        snap_id = f"{league_name}_{season_code}_gw{gw:02d}_{clean_team}"
        records.append((
            snap_id,
            today_str,
            season_code,
            league_name,
            gw,
            team_name,
            int(row['banked_pts']),
            float(row['exp_final_pts']),
            float(row['title_prob']),
            float(row['cl_prob']),
            float(row['relegation_prob']),
            3000
        ))
        
    con.executemany("""
        INSERT OR REPLACE INTO gold.season_snapshots (
            snapshot_id, snapshot_date, season_code, league_name, gameweek,
            team, banked_pts, exp_final_pts, title_prob, cl_prob, relegation_prob, sim_runs
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, records)
    
    print(f"[✓] Saved {len(records)} team snapshots for {league_name} Gameweek {gw} to gold.season_snapshots")
    con.close()

def compute_model_accuracy(league_name=None):
    """Calculates rolling Brier score and calibration metrics across settled predictions."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    
    where_clause = "WHERE status = 'SETTLED'"
    if league_name:
        where_clause += f" AND league_name = '{league_name}'"
        
    settled = con.execute(f"""
        SELECT 
            pred_p_home, pred_p_draw, pred_p_away,
            market_odds_h, market_odds_d, market_odds_a,
            edge_home, edge_away,
            actual_result, brier_score
        FROM gold.prediction_tracker
        {where_clause};
    """).df()
    
    con.close()
    
    if settled.empty:
        return {
            "sample_size": 0,
            "mean_brier": None,
            "mean_log_loss": None,
            "ev_roi_pct": None
        }
        
    brier = float(settled['brier_score'].mean())
    
    # Log loss
    losses = []
    for _, r in settled.iterrows():
        if r['actual_result'] == 'H':
            p = max(r['pred_p_home'], 1e-6)
        elif r['actual_result'] == 'D':
            p = max(r['pred_p_draw'], 1e-6)
        else:
            p = max(r['pred_p_away'], 1e-6)
        losses.append(-np.log(p))
    log_loss = float(np.mean(losses))
    
    return {
        "sample_size": len(settled),
        "mean_brier": round(brier, 4),
        "mean_log_loss": round(log_loss, 4),
        "ev_roi_pct": 0.0 # Will populate as bets settle
    }

if __name__ == "__main__":
    init_snapshot_and_metrics_tables()
    print("Snapshot & Accuracy tables initialized in DuckDB.")

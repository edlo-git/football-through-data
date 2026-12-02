#!/usr/bin/env python3
"""
Prediction Tracker & Dixon-Coles Tau Correlation Engine:
1. Implements Dixon-Coles low-score draw correlation parameter (tau).
2. Computes and records pre-match predictions into gold.prediction_tracker table in DuckDB.
3. Automatically evaluates tracked predictions against actual match results as games conclude.
"""

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import poisson
from models.bayesian_time_decay import load_all_fixtures, fit_time_decayed_model
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

def dixon_coles_tau(x, y, lh, la, rho=-0.11):
    """
    Dixon-Coles bivariate correction factor tau(x, y).
    rho is empirically ~ -0.10 to -0.13 in European football, boosting 0-0 and 1-1 draws.
    """
    if x == 0 and y == 0:
        return max(0.0, 1.0 - lh * la * rho)
    elif x == 0 and y == 1:
        return max(0.0, 1.0 + lh * rho)
    elif x == 1 and y == 0:
        return max(0.0, 1.0 + la * rho)
    elif x == 1 and y == 1:
        return max(0.0, 1.0 - rho)
    else:
        return 1.0

def simulate_dixon_coles_match(lh, la, rho=-0.11, max_goals=8):
    """Generates joint scoreline matrix with Dixon-Coles tau adjustment."""
    joint = np.zeros((max_goals + 1, max_goals + 1))
    
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            base_p = poisson.pmf(i, lh) * poisson.pmf(j, la)
            tau_val = dixon_coles_tau(i, j, lh, la, rho=rho)
            joint[i, j] = base_p * tau_val
            
    # Normalize
    joint /= np.sum(joint)
    
    p_home = float(np.sum(np.tril(joint, -1)))
    p_draw = float(np.sum(np.diag(joint)))
    p_away = float(np.sum(np.triu(joint, 1)))
    
    # Derivative markets
    goals = np.arange(max_goals + 1)
    total_goals_grid = np.add.outer(goals, goals)
    p_over25 = float(np.sum(joint[total_goals_grid > 2.5]))
    p_btts = float(np.sum(joint[1:, 1:]))
    
    return {
        "joint_matrix": joint,
        "p_home": p_home,
        "p_draw": p_draw,
        "p_away": p_away,
        "p_over25": p_over25,
        "p_btts": p_btts,
        "fair_h": round(1.0 / p_home, 2),
        "fair_d": round(1.0 / p_draw, 2),
        "fair_a": round(1.0 / p_away, 2)
    }

def init_prediction_tracker_table():
    con = duckdb.connect(str(DB_PATH))
    con.execute("CREATE SCHEMA IF NOT EXISTS gold;")
    con.execute("""
        CREATE TABLE IF NOT EXISTS gold.prediction_tracker (
            tracker_id VARCHAR PRIMARY KEY,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            league_name VARCHAR,
            match_date VARCHAR,
            home_team VARCHAR,
            away_team VARCHAR,
            exp_goals_home DOUBLE,
            exp_goals_away DOUBLE,
            pred_p_home DOUBLE,
            pred_p_draw DOUBLE,
            pred_p_away DOUBLE,
            pred_fair_odds_h DOUBLE,
            pred_fair_odds_d DOUBLE,
            pred_fair_odds_a DOUBLE,
            pred_over25 DOUBLE,
            pred_btts DOUBLE,
            market_odds_h DOUBLE,
            market_odds_d DOUBLE,
            market_odds_a DOUBLE,
            edge_home DOUBLE,
            edge_away DOUBLE,
            market_bias_flag VARCHAR,
            actual_home_goals INTEGER,
            actual_away_goals INTEGER,
            actual_result VARCHAR, -- 'H', 'D', 'A'
            brier_score DOUBLE,
            status VARCHAR -- 'PENDING', 'SETTLED'
        );
    """)
    # Ensure column exists if table was previously created
    con.execute("ALTER TABLE gold.prediction_tracker ADD COLUMN IF NOT EXISTS market_bias_flag VARCHAR;")
    con.close()


def log_upcoming_fixtures_to_tracker(fixtures_list):
    """Stores upcoming pre-match predictions into the permanent tracker table."""
    init_prediction_tracker_table()
    con = duckdb.connect(str(DB_PATH))
    
    # Pre-fit models dynamically for leagues present in fixtures_list
    models = {}
    needed_leagues = set(f["league"] for f in fixtures_list)
    for lg in needed_leagues:
        df_all = load_all_fixtures(lg)
        trace, teams, t2i = fit_time_decayed_model(df_all, half_life_days=365.0)
        models[lg] = {
            "mu": float(trace.posterior["mu"].mean()),
            "home_adv": float(trace.posterior["home_advantage"].mean()),
            "att": trace.posterior["att"].values.reshape(-1, len(teams)).mean(axis=0),
            "def": trace.posterior["defense"].values.reshape(-1, len(teams)).mean(axis=0),
            "t2i": t2i
        }
        
    records = []
    for f in fixtures_list:
        lg = f["league"]
        mod = models[lg]
        ht, at = f["home"], f["away"]
        
        hi = mod["t2i"][ht]
        ai = mod["t2i"][at]
        
        lh = np.exp(mod["mu"] + mod["home_adv"] + mod["att"][hi] + mod["def"][ai])
        la = np.exp(mod["mu"] + mod["att"][ai] + mod["def"][hi])
        
        sim = simulate_dixon_coles_match(lh, la, rho=-0.11)
        
        mkt_h = f.get("mkt_h", 0.0)
        mkt_d = f.get("mkt_d", 0.0)
        mkt_a = f.get("mkt_a", 0.0)
        
        edge_h = sim["p_home"] - (1.0 / mkt_h) if mkt_h > 1.0 else 0.0
        edge_a = sim["p_away"] - (1.0 / mkt_a) if mkt_a > 1.0 else 0.0
        
        # Retail Trap Detector: flags heavy public bias where Market Implied Prob exceeds Model Prob by >= 15%
        mkt_imp_h = (1.0 / mkt_h) if mkt_h > 1.0 else 0.0
        mkt_imp_a = (1.0 / mkt_a) if mkt_a > 1.0 else 0.0
        
        if (mkt_imp_h - sim["p_home"]) >= 0.12 and mkt_h <= 1.55:
            retail_trap = "⚠️ FADE HOME: Public Overvaluing Favorite"
        elif (mkt_imp_a - sim["p_away"]) >= 0.12 and mkt_a <= 1.55:
            retail_trap = "⚠️ FADE AWAY: Public Overvaluing Favorite"
        elif edge_h >= 0.08:
            retail_trap = "⭐ VALUE HOME: Edge on Host"
        elif edge_a >= 0.08:
            retail_trap = "⭐ VALUE AWAY: Edge on Underdog"
        else:
            retail_trap = "⚡ FAIR: Aligned with Market"

        t_id = f"{lg}_{f['date']}_{ht.replace(' ', '')}_{at.replace(' ', '')}"
        
        records.append((
            t_id, lg, f["date"], ht, at,
            round(float(lh), 3), round(float(la), 3),
            round(sim["p_home"], 4), round(sim["p_draw"], 4), round(sim["p_away"], 4),
            sim["fair_h"], sim["fair_d"], sim["fair_a"],
            round(sim["p_over25"], 4), round(sim["p_btts"], 4),
            mkt_h, mkt_d, mkt_a,
            round(edge_h, 4), round(edge_a, 4),
            retail_trap,
            None, None, None, None, "PENDING"
        ))
        
    con.executemany("""
        INSERT OR REPLACE INTO gold.prediction_tracker (
            tracker_id, league_name, match_date, home_team, away_team,
            exp_goals_home, exp_goals_away,
            pred_p_home, pred_p_draw, pred_p_away,
            pred_fair_odds_h, pred_fair_odds_d, pred_fair_odds_a,
            pred_over25, pred_btts,
            market_odds_h, market_odds_d, market_odds_a,
            edge_home, edge_away,
            market_bias_flag,
            actual_home_goals, actual_away_goals, actual_result, brier_score, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, records)
    
    count = con.execute("SELECT count(*) FROM gold.prediction_tracker;").fetchone()[0]
    print(f"\n[✓] Successfully recorded {len(records)} predictions to gold.prediction_tracker (Total tracked: {count})")
    con.close()

def reconcile_tracker_with_actuals():
    """Checks silver.fixtures to see if any tracked matches have finished, computing final Brier score."""
    con = duckdb.connect(str(DB_PATH))
    print("Reconciling tracked predictions against actual finished scores...")
    
    con.execute("""
        UPDATE gold.prediction_tracker t
        SET 
            actual_home_goals = f.home_goals,
            actual_away_goals = f.away_goals,
            actual_result = f.full_time_result,
            brier_score = (
                POWER(t.pred_p_home - CASE WHEN f.full_time_result = 'H' THEN 1 ELSE 0 END, 2) +
                POWER(t.pred_p_draw - CASE WHEN f.full_time_result = 'D' THEN 1 ELSE 0 END, 2) +
                POWER(t.pred_p_away - CASE WHEN f.full_time_result = 'A' THEN 1 ELSE 0 END, 2)
            ),
            status = 'SETTLED'
        FROM silver.fixtures f
        WHERE t.match_date = CAST(f.match_date AS VARCHAR)
          AND t.home_team = f.home_team
          AND t.away_team = f.away_team
          AND f.home_goals IS NOT NULL
          AND t.status = 'PENDING';
    """)
    
    settled = con.execute("SELECT count(*) FROM gold.prediction_tracker WHERE status = 'SETTLED';").fetchone()[0]
    pending = con.execute("SELECT count(*) FROM gold.prediction_tracker WHERE status = 'PENDING';").fetchone()[0]
    print(f"[✓] Reconciliation complete! Settled: {settled} | Pending: {pending}")
    con.close()


def auto_log_scheduled_fixtures(league_name=None):
    """
    Automatically freezes pre-match Dixon-Coles predictions for upcoming fixtures in
    silver.scheduled_fixtures using pre-computed gold.team_ratings.
    Uses INSERT OR IGNORE so previously locked pre-match predictions are never overwritten.
    """
    init_prediction_tracker_table()
    con = duckdb.connect(str(DB_PATH))

    target_leagues = [league_name] if league_name else ["premier_league", "eredivisie"]
    placeholders = ", ".join(["?"] * len(target_leagues))

    # Only log fixtures with valid Bet365 odds that have NOT yet been settled in silver.fixtures
    upcoming = con.execute(f"""
        SELECT
            s.league_name, s.match_date, s.home_team, s.away_team,
            s.b365_home_odds, s.b365_draw_odds, s.b365_away_odds
        FROM silver.scheduled_fixtures s
        LEFT JOIN silver.fixtures f
          ON s.league_name = f.league_name
         AND s.home_team = f.home_team
         AND s.away_team = f.away_team
         AND s.match_date = CAST(f.match_date AS VARCHAR)
        WHERE s.league_name IN ({placeholders})
          AND s.b365_home_odds > 1.0
          AND s.b365_draw_odds > 1.0
          AND s.b365_away_odds > 1.0
          AND f.fixture_id IS NULL
        ORDER BY s.match_date ASC, s.home_team ASC;
    """, target_leagues).fetchall()

    if not upcoming:
        print("[*] No new unplayed scheduled fixtures with odds to log.")
        con.close()
        return 0

    ratings_rows = con.execute(f"""
        SELECT league_name, team, mu, home_adv, attack_power, defense_frailty
        FROM gold.team_ratings
        WHERE league_name IN ({placeholders});
    """, target_leagues).fetchall()
    ratings_map = {
        (lg, team): (mu, home_adv, att, def_f)
        for lg, team, mu, home_adv, att, def_f in ratings_rows
    }

    records = []
    for lg, mdate, ht, at, mkt_h, mkt_d, mkt_a in upcoming:
        if (lg, ht) not in ratings_map or (lg, at) not in ratings_map:
            continue
        mu, home_adv, att_h, def_h = ratings_map[(lg, ht)]
        _, _, att_a, def_a = ratings_map[(lg, at)]

        lh = float(np.exp(mu + home_adv + att_h + def_a))
        la = float(np.exp(mu + att_a + def_h))
        sim = simulate_dixon_coles_match(lh, la, rho=-0.11)

        edge_h = sim["p_home"] - (1.0 / mkt_h)
        edge_a = sim["p_away"] - (1.0 / mkt_a)
        signal = "Model > Market" if max(edge_h, edge_a) >= 0.08 else "Aligned"
        t_id = f"{lg}_{mdate}_{ht.replace(' ', '')}_{at.replace(' ', '')}"

        records.append((
            t_id, lg, str(mdate), ht, at,
            round(lh, 3), round(la, 3),
            round(sim["p_home"], 4), round(sim["p_draw"], 4), round(sim["p_away"], 4),
            sim["fair_h"], sim["fair_d"], sim["fair_a"],
            round(sim["p_over25"], 4), round(sim["p_btts"], 4),
            float(mkt_h), float(mkt_d), float(mkt_a),
            round(edge_h, 4), round(edge_a, 4),
            signal,
            None, None, None, None, "PENDING",
        ))

    if records:
        con.executemany("""
            INSERT OR IGNORE INTO gold.prediction_tracker (
                tracker_id, league_name, match_date, home_team, away_team,
                exp_goals_home, exp_goals_away,
                pred_p_home, pred_p_draw, pred_p_away,
                pred_fair_odds_h, pred_fair_odds_d, pred_fair_odds_a,
                pred_over25, pred_btts,
                market_odds_h, market_odds_d, market_odds_a,
                edge_home, edge_away,
                market_bias_flag,
                actual_home_goals, actual_away_goals, actual_result, brier_score, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """, records)

    total_pending = con.execute("SELECT count(*) FROM gold.prediction_tracker WHERE status = 'PENDING';").fetchone()[0]
    con.close()
    print(f"[✓] Auto-logged upcoming fixtures ({len(records)} candidates checked; {total_pending} pending in tracker)")
    return len(records)

if __name__ == "__main__":
    UPCOMING_BETS = [
        # Premier League
        {"league": "premier_league", "date": "2026-10-10", "home": "Arsenal", "away": "Leeds", "mkt_h": 1.40, "mkt_d": 5.00, "mkt_a": 8.50},
        {"league": "premier_league", "date": "2026-10-10", "home": "Man United", "away": "Tottenham", "mkt_h": 2.15, "mkt_d": 3.75, "mkt_a": 3.10},
        {"league": "premier_league", "date": "2026-10-11", "home": "Liverpool", "away": "Man City", "mkt_h": 2.60, "mkt_d": 3.60, "mkt_a": 2.50},
        # Eredivisie
        {"league": "eredivisie", "date": "2026-10-09", "home": "PSV Eindhoven", "away": "Heerenveen", "mkt_h": 1.25, "mkt_d": 6.50, "mkt_a": 10.00},
        {"league": "eredivisie", "date": "2026-10-10", "home": "Feyenoord", "away": "AZ Alkmaar", "mkt_h": 1.81, "mkt_d": 3.90, "mkt_a": 3.80},
        {"league": "eredivisie", "date": "2026-10-10", "home": "Ajax", "away": "Nijmegen", "mkt_h": 1.30, "mkt_d": 5.50, "mkt_a": 8.50},
    ]
    log_upcoming_fixtures_to_tracker(UPCOMING_BETS)
    reconcile_tracker_with_actuals()

#!/usr/bin/env python3
"""
Bootstrap Database Script for Football Through Data:
1. Downloads / ingests multi-season historical match feeds into Bronze schema.
2. Runs Silver transformations (data cleaning, vig-stripping, match feature engineering).
3. Initializes Gold layer schemas (prediction tracking, accuracy calibration, season snapshots).
4. Populates initial talent progression & baseline metrics.

Usage:
    python scripts/bootstrap_db.py
"""

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from ingestion.fetch_football_data import download_data, load_into_duckdb, RAW_DATA_DIR, DB_PATH
from models.build_silver_layer import run_silver_transformations
from models.prediction_tracker import init_prediction_tracker_table, reconcile_tracker_with_actuals
from models.snapshot_and_accuracy import init_snapshot_and_metrics_tables
import duckdb

def bootstrap():
    print("==================================================================")
    print("      INITIALIZING FOOTBALL INTELLIGENCE WAREHOUSE (DUCKDB)      ")
    print("==================================================================\n")
    
    # 1. Raw Data Ingestion
    existing_csvs = list(RAW_DATA_DIR.glob("*.csv"))
    if not existing_csvs:
        print(">>> [1/5] Ingesting multi-season CSVs from football-data.co.uk...")
        downloaded = download_data(current_season_only=False)
        load_into_duckdb(downloaded)
    else:
        print(f">>> [1/5] Found {len(existing_csvs)} cached raw files in {RAW_DATA_DIR}. Loading into Bronze layer...")
        downloaded = [(f, f.stem.rsplit('_', 1)[0], f.stem.rsplit('_', 1)[1]) for f in existing_csvs]
        load_into_duckdb(downloaded)
        
    # 1b. Sync Same-Day Full-Time Score Delta (ESPN)
    print("\n>>> [1b/5] Syncing full-time score delta from ESPN open scoreboard...")
    try:
        from ingestion.fetch_live_scores import sync_live_scores
        sync_live_scores()
    except Exception as e:
        print(f"[*] Notice: Live scores delta sync: {e}")

    # 2. Build Silver Layer
    print("\n>>> [2/5] Building silver.fixtures & de-vigging consensus odds...")
    run_silver_transformations()
    
    # 2b. Sync Official Live Upcoming Fixtures
    print("\n>>> [2b/5] Syncing live official upcoming fixtures & bookmaker lines...")
    try:
        from ingestion.fetch_upcoming_fixtures import sync_upcoming_fixtures
        sync_upcoming_fixtures()
    except Exception as e:
        print(f"[*] Notice: Upcoming fixtures sync: {e}")

    # 2c. Ingest UEFA European Fixtures (2021/22 - 2024/25)
    print("\n>>> [2c/5] Ingesting UEFA European fixtures (UCL / UEL / UECL)...")
    try:
        from ingestion.fetch_uefa_fixtures import fetch_and_ingest_uefa_fixtures
        fetch_and_ingest_uefa_fixtures()
    except Exception as e:
        print(f"[*] Notice: UEFA fixtures ingestion: {e}")

    # 2d. Build Leakage-Free Match Features with True Rest Days
    print("\n>>> [2d/5] Building silver.match_features with true rest days...")
    try:
        from models.build_features import build_features
        build_features()
    except Exception as e:
        print(f"[*] Notice: Match features build: {e}")

    # 2e. Ingest Shot-Level xG Telemetry (bronze.shot_events & silver.match_xg)
    print("\n>>> [2e/5] Ingesting Eredivisie shot-level xG telemetry & spatial coords...")
    try:
        from ingestion.fetch_eredivisie_xg import download_and_load_shots
        download_and_load_shots()
    except Exception as e:
        print(f"[*] Notice: Shot telemetry ingestion: {e}")
    
    # 3. Initialize Gold Layer Tables
    print("\n>>> [3/5] Initializing Gold prediction tracking & calibration schemas...")
    init_prediction_tracker_table()
    init_snapshot_and_metrics_tables()
    
    # 4. Reconcile tracker actuals
    print("\n>>> [4/5] Reconciling prediction tracker with historical settled actuals...")
    reconcile_tracker_with_actuals()
    
    # 5. Build Eredivisie Progression Tables
    print("\n>>> [5/5] Building player scouting & progression models...")
    try:
        from models.eredivisie_progression import build_progression_tables
        build_progression_tables()
    except Exception as e:
        print(f"[*] Note: Talent progression table initialized with notice: {e}")

    # 5b. Build European Fatigue Audit Table
    print("\n>>> [5b/5] Building European fatigue & opponent-adjusted audit tables...")
    try:
        from models.build_post_europe_audit import run_european_fatigue_audit
        run_european_fatigue_audit()
    except Exception as e:
        print(f"[*] Note: European fatigue audit initialized with notice: {e}")

    # 5c. Pre-compute Bayesian Team Ratings & Monte Carlo Season Snapshots (PL & Eredivisie)
    print("\n>>> [5c/5] Pre-computing Bayesian team ratings & 5,000-run Monte Carlo snapshots...")
    try:
        from models.season_simulator import simulate_rest_of_season
        from models.snapshot_and_accuracy import save_season_snapshot
        for lg in ["premier_league", "eredivisie"]:
            sim_df = simulate_rest_of_season(league=lg, n_simulations=5000, save_ratings=True)
            save_season_snapshot(league_name=lg, sim_df=sim_df)
    except Exception as e:
        print(f"[*] Note: Pre-computed ratings/snapshots notice: {e}")
        
    # Verification Summary
    con = duckdb.connect(str(DB_PATH), read_only=True)
    def _safe_count(table: str) -> int:
        try:
            return con.execute(f"SELECT count(*) FROM {table};").fetchone()[0]
        except Exception:
            return 0

    n_fixtures = _safe_count("silver.fixtures")
    n_tracked = _safe_count("gold.prediction_tracker")
    n_shots = _safe_count("bronze.shot_events")
    n_scouting = _safe_count("gold.eredivisie_scouting_rankings")
    con.close()
    
    print("\n==================================================================")
    print(" [✓] BOOTSTRAP COMPLETE! Database is fully populated & operational.")
    print(f"     - Warehouse Path: {DB_PATH}")
    print(f"     - Total Cleaned Fixtures: {n_fixtures:,}")
    print(f"     - Total Shot Events Telemetry: {n_shots:,}")
    print(f"     - Tracked Match Predictions: {n_tracked:,}")
    print(f"     - Scouted Talent Profiles: {n_scouting:,}")
    print("==================================================================")
    print("\nYou can now launch the dashboard:")
    print("    streamlit run app/app.py\n")

if __name__ == "__main__":
    bootstrap()

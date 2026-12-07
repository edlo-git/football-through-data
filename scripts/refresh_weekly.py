#!/usr/bin/env python3
"""
Weekly Refresh Runner:
1. Pulls the latest live match scores & xG from football-data.co.uk into bronze.fixtures.
2. Rebuilds silver.fixtures (stripping vig, updating tables).
3. Fits the time-decayed Bayesian model.
4. Runs 5,000 Monte Carlo season simulations (with optional regulatory point deductions).
5. Outputs the updated Champions League qualification and title odds.
"""

import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from ingestion.fetch_football_data import download_data, load_into_duckdb
from models.build_silver_layer import run_silver_transformations
from models.season_simulator import simulate_rest_of_season

def refresh_weekly_pipeline(league="premier_league", city_deduction=0):
    print("\n=======================================================")
    print(f"      REFRESHING WEEKLY PIPELINE ({league.upper()})      ")
    print("=======================================================\n")
    
    # Step 1: Download latest matches (targeted to active league and current season)
    print(">>> STEP 1: Ingesting latest weekend CSVs...")
    downloaded = download_data(target_leagues=[league], current_season_only=True)
    if downloaded:
        load_into_duckdb(downloaded)

    # Step 1b: Ingest official upcoming fixtures & live odds
    print("\n>>> STEP 1b: Fetching official upcoming fixtures & live odds from football-data.co.uk...")
    from ingestion.fetch_upcoming_fixtures import sync_upcoming_fixtures
    sync_upcoming_fixtures()

    # Step 1c: Sync same-day full-time ESPN score delta (eliminates CSV batch lag)
    print("\n>>> STEP 1c: Syncing full-time score delta from ESPN open scoreboard...")
    from ingestion.fetch_live_scores import sync_live_scores
    sync_live_scores(target_leagues=[league])
        
    # Step 2: Rebuild Silver Table
    print("\n>>> STEP 2: Rebuilding silver.fixtures & de-vigging odds...")
    run_silver_transformations()
    
    # Step 3: Reconcile Previous Tracked Predictions with Newly Settled Matches
    print("\n>>> STEP 3: Reconciling previous predictions with settled actuals...")
    from models.prediction_tracker import reconcile_tracker_with_actuals
    reconcile_tracker_with_actuals()
    
    # Step 4: Run Simulator and Save Immutable Season Snapshot
    print("\n>>> STEP 4: Running Monte Carlo Season Simulator & Taking Snapshot...")
    deductions = {}
    if city_deduction > 0 and league == "premier_league":
        deductions["Man City"] = city_deduction
        print(f"[*] Applying regulatory sanction: Man City -{city_deduction} points deduction!")
        
    sim_df = simulate_rest_of_season(
        league=league,
        n_simulations=5000,
        points_deductions=deductions,
        save_ratings=True,
    )
    
    # Step 5: Save Snapshot to gold.season_snapshots
    print("\n>>> STEP 5: Archiving gameweek snapshot to gold.season_snapshots...")
    from models.snapshot_and_accuracy import save_season_snapshot
    save_season_snapshot(league_name=league, sim_df=sim_df)

    # Step 5b: Freeze pre-match predictions for any newly published upcoming fixtures
    print("\n>>> STEP 5b: Auto-logging upcoming pre-match predictions to gold.prediction_tracker...")
    from models.prediction_tracker import auto_log_scheduled_fixtures
    auto_log_scheduled_fixtures(league_name=league)
    
    # Step 6: Refresh Eredivisie Talent Progression & Append to Immutable Scouting Audit Log
    if league == "eredivisie":
        print("\n>>> STEP 6: Refreshing Talent Progression & Appending Immutable Scouting Log...")
        from models.eredivisie_progression import build_progression_tables
        build_progression_tables()

    print("\n[✓] Weekly refresh, prediction reconciliation, and scouting audit archiving complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Refresh football intelligence pipeline weekly")
    parser.add_argument("--league", choices=["premier_league", "eredivisie"], default="premier_league")
    parser.add_argument("--city-penalty", type=int, default=0, help="Optional points deduction for Man City (e.g. 20)")
    args = parser.parse_args()
    
    refresh_weekly_pipeline(league=args.league, city_deduction=args.city_penalty)


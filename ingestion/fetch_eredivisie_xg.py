#!/usr/bin/env python3
"""
Ingestion script to fetch Eredivisie shot-level xG and telemetry,
load it into DuckDB bronze.shot_events, and aggregate to silver.match_xg.
"""

import io
import requests
import pandas as pd
import duckdb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"
RAW_DIR = BASE_DIR / "data" / "raw" / "xg"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Eredivisie multi-season shot datasets
XG_SOURCES = {
    "2122": "https://raw.githubusercontent.com/marclamberts/football-data/main/Expected%20goals/Eredivisie/Eredivisie%202021-2022.xlsx",
    "2223": "https://raw.githubusercontent.com/marclamberts/football-data/main/Expected%20goals/Eredivisie/Eredivisie%202022-2023.xlsx",
    "2324": "https://raw.githubusercontent.com/marclamberts/football-data/main/Expected%20goals/Eredivisie/Eredivisie%202023-2024.xlsx",
    "2425": "https://raw.githubusercontent.com/marclamberts/football-data/main/Expected%20goals/Eredivisie/Eredivisie%202024-2025.xlsx"
}

def download_and_load_shots():
    all_shots = []
    
    for season, url in XG_SOURCES.items():
        cache_file = RAW_DIR / f"eredivisie_shots_{season}.parquet"
        if cache_file.exists():
            print(f"Loading cached {season} from {cache_file.name}...")
            df = pd.read_parquet(cache_file)
        else:
            print(f"Fetching Eredivisie {season} xG shots from source...")
            resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code == 200:
                excel = pd.ExcelFile(io.BytesIO(resp.content))
                df = pd.read_excel(excel, sheet_name=excel.sheet_names[0])
                df["season_code"] = season
                df.to_parquet(cache_file)
                print(f" -> Cached {len(df)} shots to {cache_file.name}")
            else:
                print(f" -> Failed to fetch {url} (HTTP {resp.status_code})")
                continue
                
        all_shots.append(df)
        
    df_all = pd.concat(all_shots, ignore_index=True)
    print(f"\nTotal shot events compiled: {len(df_all)}")
    
    con = duckdb.connect(str(DB_PATH))
    con.execute("CREATE SCHEMA IF NOT EXISTS bronze;")
    con.execute("CREATE SCHEMA IF NOT EXISTS silver;")
    
    # 1. Load into bronze.shot_events
    print("Writing into bronze.shot_events...")
    con.execute("CREATE OR REPLACE TABLE bronze.shot_events AS SELECT * FROM df_all;")
    
    # 2. Build silver.match_xg: Aggregating match-level xG
    print("Aggregating into silver.match_xg...")
    con.execute("""
        CREATE OR REPLACE TABLE silver.match_xg AS
        WITH parsed_shots AS (
            SELECT 
                season_code,
                TRY_CAST(Date AS DATE) as match_date,
                trim(HomeTeam) as home_team,
                trim(AwayTeam) as away_team,
                trim(TeamId) as shooting_team,
                trim(PlayerId) as player_name,
                trim(relatedPlayerId) as assist_player,
                CAST(xG AS DOUBLE) as xg_val,
                CAST(x AS DOUBLE) as x_coord,
                CAST(y AS DOUBLE) as y_coord,
                CAST(distance AS DOUBLE) as shot_dist,
                CAST(angle AS DOUBLE) as shot_angle,
                Type_of_play as play_type,
                CASE WHEN lower(CAST(isGoal AS VARCHAR)) = 'true' THEN 1 ELSE 0 END as is_goal
            FROM bronze.shot_events
            WHERE HomeTeam IS NOT NULL AND AwayTeam IS NOT NULL AND xG IS NOT NULL
        )
        SELECT 
            season_code,
            match_date,
            home_team,
            away_team,
            -- Home team stats
            round(sum(CASE WHEN shooting_team = home_team THEN xg_val ELSE 0 END), 3) as home_xg,
            sum(CASE WHEN shooting_team = home_team THEN 1 ELSE 0 END) as home_shots,
            sum(CASE WHEN shooting_team = home_team THEN is_goal ELSE 0 END) as home_goals,
            -- Away team stats
            round(sum(CASE WHEN shooting_team = away_team THEN xg_val ELSE 0 END), 3) as away_xg,
            sum(CASE WHEN shooting_team = away_team THEN 1 ELSE 0 END) as away_shots,
            sum(CASE WHEN shooting_team = away_team THEN is_goal ELSE 0 END) as away_goals
        FROM parsed_shots
        GROUP BY season_code, match_date, home_team, away_team
        ORDER BY match_date ASC;
    """)
    
    match_count = con.execute("SELECT count(*) FROM silver.match_xg;").fetchone()[0]
    print(f"Successfully aggregated {match_count} matches with full xG in silver.match_xg!")
    
    sample = con.execute("""
        SELECT match_date, home_team, away_team, home_goals, away_goals, home_xg, away_xg 
        FROM silver.match_xg 
        WHERE home_xg > 0 
        LIMIT 5;
    """).df()
    print("\n--- Sample Aggregated Matches with xG ---")
    print(sample.to_string(index=False))
    
    con.close()

if __name__ == "__main__":
    download_and_load_shots()

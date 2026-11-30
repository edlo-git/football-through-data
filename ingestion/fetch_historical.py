#!/usr/bin/env python3
"""
Idempotent Ingestion Script: Historical and Current Season Match Feeds
Source: football-data.co.uk (Premier League, Championship, League One, Eredivisie)
Ingests multi-season raw CSVs into local storage and populates bronze.fixtures in DuckDB.
"""

import os
import requests
import duckdb
from pathlib import Path
import sys

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
DB_PATH = BASE_DIR / "data" / "football.duckdb"

RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

# Seasons to ingest (e.g. 2122 = 2021/2022 ... 2627 = 2026/2027)
SEASONS = ["2122", "2223", "2324", "2425", "2526", "2627"]

# League codes on football-data.co.uk:
# E0: English Premier League
# E1: English Championship
# E2: English League One
# N1: Dutch Eredivisie
LEAGUES = {
    "E0": "premier_league",
    "E1": "championship",
    "E2": "league_one",
    "N1": "eredivisie"
}

BASE_URL = "https://www.football-data.co.uk/mmz4281"

def download_data(target_leagues=None, current_season_only=True):
    """
    Idempotently downloads league CSVs from football-data.co.uk.
    Caches historical seasons to avoid redundant network transfers.
    """
    downloaded_files = []
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
    
    for season in SEASONS:
        is_historical = (season != "2627")
        
        for div_code, league_name in LEAGUES.items():
            if target_leagues and league_name not in target_leagues:
                continue
                
            out_file = RAW_DATA_DIR / f"{league_name}_{season}.csv"
            
            # Skip re-downloading static historical seasons if already cached locally
            if is_historical and out_file.exists() and current_season_only:
                continue
                
            url = f"{BASE_URL}/{season}/{div_code}.csv"
            print(f"Fetching {league_name} ({season}) from {url}...")
            try:
                resp = requests.get(url, headers=headers, timeout=10)
                if resp.status_code == 200:
                    with open(out_file, "wb") as f:
                        f.write(resp.content)
                    downloaded_files.append((out_file, league_name, season))
                    print(f" -> Saved to {out_file.name} ({len(resp.content)} bytes)")
                else:
                    print(f" -> Failed to fetch {url} (HTTP {resp.status_code})")
            except Exception as e:
                print(f" -> Network error fetching {url}: {e}")
                
    return downloaded_files

def load_into_duckdb(files=None):
    """
    Loads all cached raw CSV files into bronze.fixtures in DuckDB.
    """
    print(f"\nConnecting to DuckDB at {DB_PATH}...")
    con = duckdb.connect(str(DB_PATH))
    con.execute("CREATE SCHEMA IF NOT EXISTS bronze;")
    con.execute("CREATE SCHEMA IF NOT EXISTS silver;")
    con.execute("CREATE SCHEMA IF NOT EXISTS gold;")
    
    csv_pattern = str(RAW_DATA_DIR / "*.csv")
    print(f"Reading CSVs matching {csv_pattern}...")
    con.execute(f"""
        CREATE OR REPLACE TABLE bronze.fixtures AS
        SELECT 
            *,
            regexp_extract(filename, '([a-z_]+)_([0-9]+)\.csv', 1) AS league_name,
            regexp_extract(filename, '([a-z_]+)_([0-9]+)\.csv', 2) AS season_code
        FROM read_csv_auto('{csv_pattern}', filename=true, union_by_name=true);
    """)
    
    count = con.execute("SELECT count(*) FROM bronze.fixtures;").fetchone()[0]
    print(f"Successfully loaded {count:,} total fixtures into bronze.fixtures!")
    
    # Show summary breakdown
    summary = con.execute("""
        SELECT league_name, season_code, count(*) as matches, 
               min(Date) as earliest_date, max(Date) as latest_date
        FROM bronze.fixtures
        WHERE HomeTeam IS NOT NULL
        GROUP BY 1, 2
        ORDER BY 1, 2;
    """).fetchall()
    
    print("\n--- Summary by League & Season ---")
    for row in summary:
        print(f"  {row[0]:<15} | Season: {row[1]} | Matches: {row[2]:<4} | Dates: {row[3]} to {row[4]}")
        
    con.close()

if __name__ == "__main__":
    downloaded = download_data(current_season_only=False)
    load_into_duckdb(downloaded)

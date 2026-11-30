#!/usr/bin/env python3
"""
Ingests English Championship (E1) and League One (E2) datasets
to establish the English Multi-Tier Pyramid anchor in DuckDB.
"""

import requests
import duckdb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
DB_PATH = BASE_DIR / "data" / "football.duckdb"

SEASONS = ["2122", "2223", "2324", "2425", "2526"]
DIVISIONS = {
    "E1": "championship",
    "E2": "league_one"
}
BASE_URL = "https://www.football-data.co.uk/mmz4281"

def download_pyramid_data():
    headers = {"User-Agent": "Mozilla/5.0"}
    downloaded = []
    
    for season in SEASONS:
        for div_code, div_name in DIVISIONS.items():
            out_file = RAW_DATA_DIR / f"{div_name}_{season}.csv"
            url = f"{BASE_URL}/{season}/{div_code}.csv"
            
            print(f"Fetching {div_name} ({season}) from {url}...")
            resp = requests.get(url, headers=headers)
            if resp.status_code == 200:
                with open(out_file, "wb") as f:
                    f.write(resp.content)
                downloaded.append((out_file, div_name, season))
                print(f" -> Saved {out_file.name} ({len(resp.content)} bytes)")
            else:
                print(f" -> Failed to fetch {url} (HTTP {resp.status_code})")
                
    return downloaded

def reload_bronze_and_silver():
    con = duckdb.connect(str(DB_PATH))
    csv_pattern = str(RAW_DATA_DIR / "*.csv")
    
    print("\nRefreshing bronze.fixtures with all divisions (E0, E1, E2, N1)...")
    con.execute(rf"""
        CREATE OR REPLACE TABLE bronze.fixtures AS
        SELECT 
            *,
            regexp_extract(filename, '([a-z_]+)_([0-9]+)\.csv', 1) AS league_name,
            regexp_extract(filename, '([a-z_]+)_([0-9]+)\.csv', 2) AS season_code
        FROM read_csv_auto('{csv_pattern}', filename=true, union_by_name=true);
    """)
    
    total = con.execute("SELECT count(*) FROM bronze.fixtures;").fetchone()[0]
    print(f"Total fixtures in bronze.fixtures across all tiers: {total}")
    
    # Check division counts
    counts = con.execute("""
        SELECT league_name, count(*) as count, min(Date) as min_date, max(Date) as max_date
        FROM bronze.fixtures
        WHERE HomeTeam IS NOT NULL
        GROUP BY league_name
        ORDER BY count DESC;
    """).df()
    print("\n--- Division Breakdown ---")
    print(counts.to_string(index=False))
    con.close()

if __name__ == "__main__":
    download_pyramid_data()
    reload_bronze_and_silver()

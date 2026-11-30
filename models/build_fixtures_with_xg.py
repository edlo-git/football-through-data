#!/usr/bin/env python3
"""
Conform team names between silver.fixtures and silver.match_xg,
creating a unified table silver.fixtures_with_xg in DuckDB.
"""

import duckdb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

# Mapping from silver.match_xg names to silver.fixtures standard names
XG_TEAM_MAP = {
    'AFC Ajax': 'Ajax',
    'Alkmaar Zaanstreek': 'AZ Alkmaar',
    'Almere City FC': 'Almere City',
    'FC Groningen': 'Groningen',
    'FC Twente': 'Twente',
    'FC Utrecht': 'Utrecht',
    'FC Volendam': 'Volendam',
    'Fortuna Sittard': 'For Sittard',
    'Heracles Almelo': 'Heracles',
    'Nijmegen Eendracht Combinatie': 'Nijmegen',
    'PEC Zwolle': 'Zwolle',
    'RKC Waalwijk': 'Waalwijk',
    'SBV Excelsior': 'Excelsior',
    'SBV Vitesse': 'Vitesse',
    'SC Cambuur Leeuwarden': 'Cambuur',
    'SC Heerenveen': 'Heerenveen',
    # Direct matches
    'FC Emmen': 'FC Emmen',
    'Go Ahead Eagles': 'Go Ahead Eagles',
    'NAC Breda': 'NAC Breda',
    'PSV Eindhoven': 'PSV Eindhoven',
    'Sparta Rotterdam': 'Sparta Rotterdam',
    'Willem II': 'Willem II',
    'Feyenoord Rotterdam': 'Feyenoord'
}

def build_fixtures_with_xg():
    print(f"Connecting to DuckDB at {DB_PATH}...")
    con = duckdb.connect(str(DB_PATH))
    
    # 1. Create mapping seed table
    con.execute("CREATE OR REPLACE TABLE silver.team_mapping (xg_name VARCHAR, canonical_name VARCHAR);")
    map_data = list(XG_TEAM_MAP.items())
    con.executemany("INSERT INTO silver.team_mapping VALUES (?, ?);", map_data)
    
    # 2. Build silver.fixtures_with_xg
    print("Building silver.fixtures_with_xg...")
    con.execute("""
        CREATE OR REPLACE TABLE silver.fixtures_with_xg AS
        WITH normalized_xg AS (
            SELECT 
                x.match_date,
                coalesce(mh.canonical_name, x.home_team) as home_team,
                coalesce(ma.canonical_name, x.away_team) as away_team,
                x.home_xg,
                x.away_xg,
                x.home_shots,
                x.away_shots
            FROM silver.match_xg x
            LEFT JOIN silver.team_mapping mh ON x.home_team = mh.xg_name
            LEFT JOIN silver.team_mapping ma ON x.away_team = ma.xg_name
        )
        SELECT 
            f.fixture_id,
            f.league_name,
            f.season_code,
            f.match_date,
            f.home_team,
            f.away_team,
            f.home_goals,
            f.away_goals,
            f.full_time_result,
            f.market_p_home,
            f.market_p_draw,
            f.market_p_away,
            f.bookmaker_vig,
            f.split_group,
            -- Joined xG data (null if not available, e.g. for games where xG was missing)
            round(nx.home_xg, 3) as home_xg,
            round(nx.away_xg, 3) as away_xg,
            nx.home_shots,
            nx.away_shots
        FROM silver.fixtures f
        LEFT JOIN normalized_xg nx 
          ON f.match_date = nx.match_date 
         AND f.home_team = nx.home_team 
         AND f.away_team = nx.away_team
        WHERE f.league_name = 'eredivisie';
    """)
    
    total = con.execute("SELECT count(*) FROM silver.fixtures_with_xg;").fetchone()[0]
    matched = con.execute("SELECT count(*) FROM silver.fixtures_with_xg WHERE home_xg IS NOT NULL;").fetchone()[0]
    
    print(f"Total Eredivisie fixtures: {total}")
    print(f"Successfully matched with xG: {matched} ({matched/total*100:.1f}%)")
    
    sample = con.execute("""
        SELECT match_date, home_team, away_team, 
               concat(home_goals, '-', away_goals) as score,
               concat(home_xg, ' - ', away_xg) as xg_matchup
        FROM silver.fixtures_with_xg 
        WHERE home_xg IS NOT NULL 
        LIMIT 5;
    """).df()
    print("\n--- Sample Matched Fixtures with Score & xG ---")
    print(sample.to_string(index=False))
    
    con.close()

if __name__ == "__main__":
    build_fixtures_with_xg()

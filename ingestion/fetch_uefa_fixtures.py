#!/usr/bin/env python3
"""
UEFA Fixtures Ingestion Engine (2021/22 - 2024/25)
Ingests all UEFA Champions League, Europa League, Conference League, and Super Cup
fixtures for English Premier League clubs to accurately track midweek congestion
and compute true rest days in the Silver layer.
"""

import re
import requests
import duckdb
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

CLUB_MAP = {
    'Manchester City': 'Man City',
    'Man City': 'Man City',
    'Manchester United': 'Man United',
    'Man United': 'Man United',
    'Arsenal': 'Arsenal',
    'Arsenal FC': 'Arsenal',
    'Liverpool': 'Liverpool',
    'Liverpool FC': 'Liverpool',
    'Chelsea': 'Chelsea',
    'Chelsea FC': 'Chelsea',
    'Tottenham Hotspur': 'Tottenham',
    'Tottenham': 'Tottenham',
    'West Ham United': 'West Ham',
    'West Ham': 'West Ham',
    'Aston Villa': 'Aston Villa',
    'Aston Villa FC': 'Aston Villa',
    'Newcastle United': 'Newcastle',
    'Newcastle': 'Newcastle',
    'Brighton & Hove Albion': 'Brighton',
    'Brighton': 'Brighton',
    'Leicester City': 'Leicester',
    'Leicester': 'Leicester',
    # Dutch clubs (bonus Eredivisie congestion tracking)
    'AFC Ajax': 'Ajax',
    'Ajax': 'Ajax',
    'Feyenoord Rotterdam': 'Feyenoord',
    'Feyenoord': 'Feyenoord',
    'PSV Eindhoven': 'PSV Eindhoven',
    'PSV': 'PSV Eindhoven',
    'Alkmaar Zaanstreek': 'AZ Alkmaar',
    'AZ Alkmaar': 'AZ Alkmaar',
}

MONTHS = {
    'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
    'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
}

# Explicit verified Super Cup & Playoff fixtures
ANCHOR_MATCHES = [
    # Super Cup
    {'season_code': '2122', 'competition': 'SuperCup', 'match_date': '2021-08-11', 'team': 'Chelsea', 'opponent': 'Villarreal', 'is_home': False, 'stage': 'Super Cup'},
    {'season_code': '2324', 'competition': 'SuperCup', 'match_date': '2023-08-16', 'team': 'Man City', 'opponent': 'Sevilla', 'is_home': False, 'stage': 'Super Cup'},
    # UECL Playoff Ties
    {'season_code': '2122', 'competition': 'UECL', 'match_date': '2021-08-19', 'team': 'Tottenham', 'opponent': 'Pacos de Ferreira', 'is_home': False, 'stage': 'Playoff'},
    {'season_code': '2122', 'competition': 'UECL', 'match_date': '2021-08-26', 'team': 'Tottenham', 'opponent': 'Pacos de Ferreira', 'is_home': True, 'stage': 'Playoff'},
    {'season_code': '2223', 'competition': 'UECL', 'match_date': '2022-08-18', 'team': 'West Ham', 'opponent': 'Viborg', 'is_home': True, 'stage': 'Playoff'},
    {'season_code': '2223', 'competition': 'UECL', 'match_date': '2022-08-25', 'team': 'West Ham', 'opponent': 'Viborg', 'is_home': False, 'stage': 'Playoff'},
    {'season_code': '2324', 'competition': 'UECL', 'match_date': '2023-08-23', 'team': 'Aston Villa', 'opponent': 'Hibernian', 'is_home': False, 'stage': 'Playoff'},
    {'season_code': '2324', 'competition': 'UECL', 'match_date': '2023-08-31', 'team': 'Aston Villa', 'opponent': 'Hibernian', 'is_home': True, 'stage': 'Playoff'},
]

def fetch_and_ingest_uefa_fixtures():
    print("==================================================================")
    print("      INGESTING UEFA MATCH DATES (UCL / UEL / UECL 21/22-24/25)    ")
    print("==================================================================")

    all_matches = list(ANCHOR_MATCHES)

    seasons = [('2021-22', '2122'), ('2022-23', '2223'), ('2023-24', '2324'), ('2024-25', '2425')]
    
    for season_name, s_code in seasons:
        start_year = int(season_name.split('-')[0])
        end_year = start_year + 1
        
        comp_files = [('UCL', 'cl.txt'), ('UEL', 'el.txt'), ('UECL', 'conf.txt')]
        if season_name == '2024-25':
            comp_files.extend([('UECL', 'confq.txt')])
            
        for comp, fname in comp_files:
            url = f"https://raw.githubusercontent.com/openfootball/champions-league/master/{season_name}/{fname}"
            try:
                resp = requests.get(url, timeout=10)
                if resp.status_code != 200:
                    continue
                
                cur_date = None
                cur_stage = "Group"
                for line in resp.text.splitlines():
                    line_str = line.strip()
                    
                    # Detect stage headers
                    if line_str.startswith('▪') or line_str.startswith('='):
                        if 'Quarterfinal' in line_str: cur_stage = 'Quarterfinal'
                        elif 'Semifinal' in line_str: cur_stage = 'Semifinal'
                        elif 'Final' in line_str: cur_stage = 'Final'
                        elif 'Round of 16' in line_str or 'Play-off' in line_str: cur_stage = 'Knockout'
                        elif 'League phase' in line_str or 'Group' in line_str: cur_stage = 'Group'
                        continue
                        
                    # Match date line
                    m_date = re.match(r'^(Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+([A-Z][a-z]{2})\s+(\d+)(?:\s+(\d{4}))?', line_str)
                    if m_date:
                        _, m_str, d_str, y_str = m_date.groups()
                        month = MONTHS[m_str]
                        day = int(d_str)
                        year = int(y_str) if y_str else (start_year if month >= 7 else end_year)
                        cur_date = f"{year:04d}-{month:02d}-{day:02d}"
                        continue
                        
                    # Match fixture line
                    if ' v ' in line_str and cur_date:
                        parts = line_str.split(' v ')
                        left = re.sub(r'^\d{1,2}:\d{2}\s+', '', parts[0]).strip()
                        right = parts[1].strip()
                        
                        for club_key, std_name in CLUB_MAP.items():
                            is_h = f"{club_key} (" in left or (left.startswith(club_key) and '(' in left)
                            is_a = f"{club_key} (" in right or (right.startswith(club_key) and '(' in right)
                            
                            if is_h or is_a:
                                opp = right if is_h else left
                                opp_clean = re.sub(r'\s*\([^)]*\)', '', opp).strip()
                                opp_clean = re.sub(r'\s+\d+-\d+.*$', '', opp_clean).strip()
                                
                                all_matches.append({
                                    'season_code': s_code,
                                    'competition': comp,
                                    'match_date': cur_date,
                                    'team': std_name,
                                    'opponent': opp_clean,
                                    'is_home': is_h,
                                    'stage': cur_stage
                                })
            except Exception as e:
                print(f"Error fetching {url}: {e}")

    df = pd.DataFrame(all_matches).drop_duplicates(subset=['season_code', 'competition', 'match_date', 'team'])
    df['match_date'] = pd.to_datetime(df['match_date'], format='%Y-%m-%d')
    df = df.sort_values(['match_date', 'team']).reset_index(drop=True)
    
    print(f"[✓] Extracted {len(df)} verified UEFA fixtures across {len(df['team'].unique())} clubs.")

    # Ingest into DuckDB
    con = duckdb.connect(str(DB_PATH))
    con.execute("CREATE SCHEMA IF NOT EXISTS bronze;")
    con.execute("CREATE SCHEMA IF NOT EXISTS silver;")

    con.execute("""
        CREATE OR REPLACE TABLE bronze.uefa_fixtures AS 
        SELECT 
            season_code,
            competition,
            CAST(match_date AS DATE) as match_date,
            team,
            opponent,
            is_home,
            stage
        FROM df;
    """)

    con.execute("""
        CREATE OR REPLACE TABLE silver.uefa_fixtures AS
        SELECT 
            md5(concat_ws('_', season_code, competition, CAST(match_date AS VARCHAR), team)) as uefa_id,
            season_code,
            competition,
            match_date,
            dayname(match_date) as day_of_week,
            team,
            opponent,
            is_home,
            stage
        FROM bronze.uefa_fixtures;
    """)

    count = con.execute("SELECT count(*) FROM silver.uefa_fixtures;").fetchone()[0]
    print(f"[✓] Successfully populated silver.uefa_fixtures with {count:,} verified UEFA fixtures!")
    
    # Summary of matches by competition and team
    print("\n--- English Clubs UEFA Matches Ingested (2021/22 - 2024/25) ---")
    summary = con.execute("""
        SELECT team,
               count(*) as total_uefa_matches,
               count(CASE WHEN competition = 'UCL' THEN 1 END) as ucl_matches,
               count(CASE WHEN competition = 'UEL' THEN 1 END) as uel_matches,
               count(CASE WHEN competition = 'UECL' THEN 1 END) as uecl_matches,
               count(CASE WHEN competition = 'SuperCup' THEN 1 END) as supercup_matches
        FROM silver.uefa_fixtures
        WHERE team NOT IN ('Ajax', 'Feyenoord', 'PSV Eindhoven', 'AZ Alkmaar')
        GROUP BY team
        ORDER BY total_uefa_matches DESC;
    """).df()
    print(summary.to_string(index=False))
    
    con.close()
    return df

if __name__ == "__main__":
    fetch_and_ingest_uefa_fixtures()

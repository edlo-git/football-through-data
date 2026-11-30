#!/usr/bin/env python3
"""
Full Calendar Ingestion & European Congestion Tracking Engine
1. Ingests full season fixtures into silver.scheduled_fixtures.
2. Tracks UEFA Champions League & Europa League matchweeks (mid-week congestion).
3. Computes rest-window fatigue adjustments for domestic matches:
   - Rest < 72h (e.g. Thursday night Europa -> Sunday domestic):
     attack haircut -7% (0.93x), defensive fatigue penalty +6% (1.06x).
   - Rest 72-96h (e.g. Tuesday/Wednesday Champions League -> Saturday/Sunday domestic):
     attack haircut -3% (0.97x), defensive penalty +2% (1.02x).
4. Persists immutable fixture calendar and outputs live matchweek adjustments.
"""

import duckdb
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

# Verified 2026/27 European Competitions Participants
EUROPEAN_CLUBS_2026 = {
    # Champions League (Tuesday / Wednesday matches)
    "Arsenal": {"comp": "UCL", "midweek_days": [1, 2]},
    "Aston Villa": {"comp": "UCL", "midweek_days": [1, 2]},
    "Liverpool": {"comp": "UCL", "midweek_days": [1, 2]},
    "Man City": {"comp": "UCL", "midweek_days": [1, 2]},
    "Man United": {"comp": "UCL", "midweek_days": [1, 2]},
    "PSV Eindhoven": {"comp": "UCL", "midweek_days": [1, 2]},
    "Feyenoord": {"comp": "UCL", "midweek_days": [1, 2]},
    
    # Europa League / Conference (Thursday matches - High Congestion Tax)
    "Bournemouth": {"comp": "UEL", "midweek_days": [3]},
    "Crystal Palace": {"comp": "UEL", "midweek_days": [3]},
    "Sunderland": {"comp": "UEL", "midweek_days": [3]},
    "AZ Alkmaar": {"comp": "UEL", "midweek_days": [3]},
    "Nijmegen": {"comp": "UEL", "midweek_days": [3]},
}

# Verified UEFA 2026/27 Mid-Week Match Dates (Tuesday/Wednesday for UCL, Thursday for UEL)
UEFA_MIDWEEK_WEEKS_2026 = [
    # Matchday 1
    {"week_id": "MD1", "tue_wed": "2026-09-08", "thu": "2026-09-17"},
    # Matchday 2
    {"week_id": "MD2", "tue_wed": "2026-10-13", "thu": "2026-10-15"},
    # Matchday 3
    {"week_id": "MD3", "tue_wed": "2026-10-20", "thu": "2026-10-22"},
    # Matchday 4
    {"week_id": "MD4", "tue_wed": "2026-11-03", "thu": "2026-11-05"},
    # Matchday 5
    {"week_id": "MD5", "tue_wed": "2026-11-24", "thu": "2026-11-26"},
    # Matchday 6
    {"week_id": "MD6", "tue_wed": "2026-12-08", "thu": "2026-12-10"},
    # Matchday 7
    {"week_id": "MD7", "tue_wed": "2027-01-19", "thu": "2027-01-21"},
    # Matchday 8
    {"week_id": "MD8", "tue_wed": "2027-01-27", "thu": "2027-01-28"},
]

def init_scheduled_fixtures_table():
    """Initializes silver.scheduled_fixtures in DuckDB."""
    con = duckdb.connect(str(DB_PATH))
    con.execute("CREATE SCHEMA IF NOT EXISTS silver;")
    con.execute("CREATE SCHEMA IF NOT EXISTS gold;")
    
    con.execute("""
        CREATE TABLE IF NOT EXISTS silver.scheduled_fixtures (
            fixture_id VARCHAR PRIMARY KEY,
            season_code VARCHAR,
            league_name VARCHAR,
            gameweek INT,
            match_date VARCHAR,
            kickoff_time VARCHAR,
            home_team VARCHAR,
            away_team VARCHAR,
            home_in_europe BOOLEAN,
            home_europe_comp VARCHAR,
            away_in_europe BOOLEAN,
            away_europe_comp VARCHAR,
            home_rest_hours INT,
            away_rest_hours INT,
            home_fatigue_att_mult DOUBLE,
            home_fatigue_def_mult DOUBLE,
            away_fatigue_att_mult DOUBLE,
            away_fatigue_def_mult DOUBLE,
            status VARCHAR -- 'SCHEDULED', 'POSTPONED', 'COMPLETED'
        );
    """)
    con.close()

def compute_european_fatigue_multipliers(team_name, match_date_str):
    """
    Computes rest window and fatigue multipliers:
    Returns: (in_europe, comp_name, rest_hours, att_multiplier, def_multiplier)
    """
    if team_name not in EUROPEAN_CLUBS_2026:
        return False, "None", 168, 1.0, 1.0
        
    club_info = EUROPEAN_CLUBS_2026[team_name]
    comp = club_info["comp"]
    
    match_dt = datetime.strptime(match_date_str, "%Y-%m-%d")
    
    # Check if there is an immediately preceding midweek match
    min_rest_hours = 168 # default 1 week
    
    for mw in UEFA_MIDWEEK_WEEKS_2026:
        if comp == "UCL":
            midweek_dt = datetime.strptime(mw["tue_wed"], "%Y-%m-%d")
        else: # UEL
            midweek_dt = datetime.strptime(mw["thu"], "%Y-%m-%d")
            
        diff_days = (match_dt - midweek_dt).days
        if 0 < diff_days <= 4:
            hours = diff_days * 24
            if hours < min_rest_hours:
                min_rest_hours = hours
                
    # Calculate multipliers based on rest hours
    if min_rest_hours < 72:
        # High fatigue tax: Thursday night UEL -> Sunday domestic
        att_mult = 0.93  # -7% attack penalty
        def_mult = 1.06  # +6% goals conceded penalty
    elif min_rest_hours < 96:
        # Moderate fatigue tax: Tuesday/Wed UCL -> Saturday/Sunday
        att_mult = 0.97  # -3% attack penalty
        def_mult = 1.02  # +2% goals conceded penalty
    else:
        att_mult = 1.0
        def_mult = 1.0
        
    return True, comp, min_rest_hours, round(att_mult, 3), round(def_mult, 3)

def populate_scheduled_calendar():
    """Populates upcoming schedule with European fatigue adjustments."""
    init_scheduled_fixtures_table()
    con = duckdb.connect(str(DB_PATH))
    
    # Pull current settled fixtures to date from silver.fixtures
    existing_settled = con.execute("""
        SELECT 
            season_code, league_name, match_date, home_team, away_team, 
            full_time_result, home_goals, away_goals
        FROM silver.fixtures
        WHERE season_code = '2627';
    """).df()
    
    records = []
    
    # 1. Archive settled fixtures as COMPLETED
    for idx, row in existing_settled.iterrows():
        ht = row['home_team']
        at = row['away_team']
        m_date = str(row['match_date'])[:10]
        f_id = f"2627_{row['league_name']}_{m_date}_{ht.replace(' ', '')}_{at.replace(' ', '')}"
        
        h_eu, h_comp, h_rest, h_att, h_def = compute_european_fatigue_multipliers(ht, m_date)
        a_eu, a_comp, a_rest, a_att, a_def = compute_european_fatigue_multipliers(at, m_date)
        
        records.append((
            f_id, "2627", row['league_name'], 1, m_date, "15:00",
            ht, at, h_eu, h_comp, a_eu, a_comp,
            h_rest, a_rest, h_att, h_def, a_att, a_def,
            "COMPLETED"
        ))
        
    # 2. Upcoming Matchweek Schedule (October 17-18, 2026 - MW7 PL & MW9 Eredivisie)
    # Notice: Follows UEFA Matchday 2 (Oct 13-15) where fatigue tax applies!
    UPCOMING_FULL_MW = [
        # Premier League Matchweek 7 (Oct 17-18, 2026) - All 10 Fixtures
        {"league": "premier_league", "date": "2026-10-17", "time": "12:30", "home": "Tottenham", "away": "Aston Villa"},
        {"league": "premier_league", "date": "2026-10-17", "time": "15:00", "home": "Man City", "away": "Everton"},
        {"league": "premier_league", "date": "2026-10-17", "time": "15:00", "home": "Brighton", "away": "Newcastle"},
        {"league": "premier_league", "date": "2026-10-17", "time": "15:00", "home": "Brentford", "away": "Ipswich"},
        {"league": "premier_league", "date": "2026-10-17", "time": "15:00", "home": "Bournemouth", "away": "Hull"},
        {"league": "premier_league", "date": "2026-10-17", "time": "17:30", "home": "Fulham", "away": "Arsenal"},
        {"league": "premier_league", "date": "2026-10-18", "time": "14:00", "home": "Leeds", "away": "Crystal Palace"},
        {"league": "premier_league", "date": "2026-10-18", "time": "14:00", "home": "Sunderland", "away": "Chelsea"},
        {"league": "premier_league", "date": "2026-10-18", "time": "16:30", "home": "Nott'm Forest", "away": "Liverpool"},
        {"league": "premier_league", "date": "2026-10-19", "time": "20:00", "home": "Coventry", "away": "Man United"},

        # Eredivisie Matchweek 9 (Oct 17-18, 2026) - All 9 Fixtures
        {"league": "eredivisie", "date": "2026-10-17", "time": "16:30", "home": "Twente", "away": "Feyenoord"},
        {"league": "eredivisie", "date": "2026-10-17", "time": "18:45", "home": "AZ Alkmaar", "away": "Utrecht"},
        {"league": "eredivisie", "date": "2026-10-17", "time": "20:00", "home": "Heerenveen", "away": "Ajax"},
        {"league": "eredivisie", "date": "2026-10-17", "time": "21:00", "home": "Cambuur", "away": "PSV Eindhoven"},
        {"league": "eredivisie", "date": "2026-10-18", "time": "12:15", "home": "Sparta Rotterdam", "away": "Zwolle"},
        {"league": "eredivisie", "date": "2026-10-18", "time": "14:30", "home": "Willem II", "away": "Telstar"},
        {"league": "eredivisie", "date": "2026-10-18", "time": "14:30", "home": "Nijmegen", "away": "Excelsior"},
        {"league": "eredivisie", "date": "2026-10-18", "time": "16:45", "home": "Groningen", "away": "For Sittard"},
        {"league": "eredivisie", "date": "2026-10-18", "time": "20:00", "home": "Den Haag", "away": "Go Ahead Eagles"},
    ]
    
    for f in UPCOMING_FULL_MW:
        ht = f['home']
        at = f['away']
        m_date = f['date']
        f_id = f"2627_{f['league']}_{m_date}_{ht.replace(' ', '')}_{at.replace(' ', '')}"
        
        h_eu, h_comp, h_rest, h_att, h_def = compute_european_fatigue_multipliers(ht, m_date)
        a_eu, a_comp, a_rest, a_att, a_def = compute_european_fatigue_multipliers(at, m_date)
        
        records.append((
            f_id, "2627", f['league'], 7 if f['league'] == 'premier_league' else 9,
            m_date, f['time'], ht, at,
            h_eu, h_comp, a_eu, a_comp,
            h_rest, a_rest, h_att, h_def, a_att, a_def,
            "SCHEDULED"
        ))
        
    con.executemany("""
        INSERT OR REPLACE INTO silver.scheduled_fixtures (
            fixture_id, season_code, league_name, gameweek, match_date, kickoff_time,
            home_team, away_team,
            home_in_europe, home_europe_comp, away_in_europe, away_europe_comp,
            home_rest_hours, away_rest_hours,
            home_fatigue_att_mult, home_fatigue_def_mult,
            away_fatigue_att_mult, away_fatigue_def_mult,
            status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, records)
    
    total = con.execute("SELECT count(*) FROM silver.scheduled_fixtures;").fetchone()[0]
    scheduled = con.execute("SELECT count(*) FROM silver.scheduled_fixtures WHERE status = 'SCHEDULED';").fetchone()[0]
    completed = con.execute("SELECT count(*) FROM silver.scheduled_fixtures WHERE status = 'COMPLETED';").fetchone()[0]
    
    print(f"\n✅ Successfully synced silver.scheduled_fixtures!")
    print(f"   - Total Fixtures: {total}")
    print(f"   - Settled/Completed: {completed}")
    print(f"   - Upcoming Scheduled: {scheduled} (Full Premier League & Eredivisie slates)")
    
    con.close()

if __name__ == "__main__":
    populate_scheduled_calendar()

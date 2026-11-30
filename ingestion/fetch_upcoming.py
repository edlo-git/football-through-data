#!/usr/bin/env python3
"""
Ingestion script for official real-world upcoming fixtures & market odds
Source: https://www.football-data.co.uk/fixtures.csv
Syncs incoming match calendar and opening/closing lines into silver.scheduled_fixtures.
"""

import io
import requests
import duckdb
import pandas as pd
from datetime import datetime
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))
DB_PATH = BASE_DIR / "data" / "football.duckdb"

URL = "https://www.football-data.co.uk/fixtures.csv"

DIV_MAPPING = {
    "E0": "premier_league",
    "E1": "championship",
    "E2": "league_one",
    "N1": "eredivisie"
}

def sync_upcoming_fixtures():
    """
    Pulls live upcoming fixture CSV from football-data.co.uk,
    parses match dates, computes rest-hour fatigue multipliers, and upserts into silver.scheduled_fixtures.
    """
    print(f"Fetching live upcoming fixtures from {URL}...")
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(URL, headers=headers, timeout=10)
    resp.raise_for_status()

    # Read CSV
    df = pd.read_csv(io.StringIO(resp.text), encoding="utf-8-sig")
    div_col = df.columns[0]  # handles BOM ï»¿Div
    df = df.rename(columns={div_col: "Div"})

    # Filter to supported leagues
    df = df[df["Div"].isin(DIV_MAPPING.keys())].copy()
    df["league_name"] = df["Div"].map(DIV_MAPPING)

    # Standardize dates from DD/MM/YYYY to YYYY-MM-DD
    def parse_date(d_str):
        try:
            return datetime.strptime(str(d_str).strip(), "%d/%m/%Y").strftime("%Y-%m-%d")
        except:
            return None

    df["match_date"] = df["Date"].apply(parse_date)
    df = df[df["match_date"].notnull()]

    con = duckdb.connect(str(DB_PATH))
    con.execute("CREATE SCHEMA IF NOT EXISTS bronze;")
    con.execute("CREATE SCHEMA IF NOT EXISTS silver;")

    # Save to bronze
    con.execute("CREATE OR REPLACE TABLE bronze.upcoming_fixtures AS SELECT * FROM df")

    # Clean and upsert into silver.scheduled_fixtures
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
            home_in_europe BOOLEAN DEFAULT FALSE,
            home_europe_comp VARCHAR DEFAULT 'None',
            away_in_europe BOOLEAN DEFAULT FALSE,
            away_europe_comp VARCHAR DEFAULT 'None',
            home_rest_hours INT DEFAULT 168,
            away_rest_hours INT DEFAULT 168,
            home_fatigue_att_mult DOUBLE DEFAULT 1.0,
            home_fatigue_def_mult DOUBLE DEFAULT 1.0,
            away_fatigue_att_mult DOUBLE DEFAULT 1.0,
            away_fatigue_def_mult DOUBLE DEFAULT 1.0,
            b365_home_odds DOUBLE,
            b365_draw_odds DOUBLE,
            b365_away_odds DOUBLE,
            status VARCHAR DEFAULT 'SCHEDULED'
        );
    """)

    # Clean out old synthetic scheduled fixtures for Nov 2026
    con.execute("DELETE FROM silver.scheduled_fixtures WHERE status = 'SCHEDULED' AND match_date >= '2026-11-06';")

    from models.fixture_calendar import compute_european_fatigue_multipliers

    records = []
    for _, row in df.iterrows():
        ht = str(row["HomeTeam"]).strip()
        at = str(row["AwayTeam"]).strip()
        m_date = row["match_date"]
        time_str = str(row.get("Time", "15:00")).strip()
        league = row["league_name"]
        f_id = f"2627_{league}_{m_date}_{ht.replace(' ', '')}_{at.replace(' ', '')}"

        h_eu, h_comp, h_rest, h_att, h_def = compute_european_fatigue_multipliers(ht, m_date)
        a_eu, a_comp, a_rest, a_att, a_def = compute_european_fatigue_multipliers(at, m_date)

        b365_h = float(row["B365H"]) if pd.notnull(row.get("B365H")) else None
        b365_d = float(row["B365D"]) if pd.notnull(row.get("B365D")) else None
        b365_a = float(row["B365A"]) if pd.notnull(row.get("B365A")) else None

        records.append((
            f_id, "2627", league, 10 if league == "premier_league" else 12,
            m_date, time_str, ht, at,
            h_eu, h_comp, a_eu, a_comp,
            h_rest, a_rest, h_att, h_def, a_att, a_def,
            b365_h, b365_d, b365_a,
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
            b365_home_odds, b365_draw_odds, b365_away_odds,
            status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, records)

    count = con.execute("SELECT count(*) FROM silver.scheduled_fixtures WHERE status = 'SCHEDULED';").fetchone()[0]
    print(f"✅ Successfully synced {count} live official upcoming fixtures into silver.scheduled_fixtures!")
    con.close()

if __name__ == "__main__":
    sync_upcoming_fixtures()

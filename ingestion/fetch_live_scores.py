#!/usr/bin/env python3
"""
Zero-Lag Same-Day Score Delta Fetcher (ESPN Public Scoreboard API).

Purpose:
  `football-data.co.uk` is our primary historical + Bet365 closing-odds backbone,
  but publishes CSV updates in batches (often 24-72h after matches finish).
  This lightweight fetcher pulls strictly `STATUS_FULL_TIME` matches from ESPN's
  open JSON scoreboard for dates newer than the latest `bronze.fixtures` CSV date
  and writes them into `bronze.live_scores`.

  `models/build_silver_layer.py` unions `bronze.live_scores` into `silver.fixtures`
  with `NOT EXISTS` deduplication against `bronze.fixtures` — so as soon as
  `football-data.co.uk` publishes the official CSV row, it automatically supersedes
  the ESPN delta row with zero duplicates.
"""

import json
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import duckdb

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"
ACTIVE_SEASON = "2627"

ESPN_LEAGUE_SLUGS: Dict[str, str] = {
    "premier_league": "eng.1",
    "eredivisie": "ned.1",
}

# Exact 1-to-1 verified mapping from ESPN displayName -> canonical silver.fixtures team name
ESPN_TEAM_MAP: Dict[str, Dict[str, str]] = {
    "premier_league": {
        "AFC Bournemouth": "Bournemouth",
        "Arsenal": "Arsenal",
        "Aston Villa": "Aston Villa",
        "Brentford": "Brentford",
        "Brighton & Hove Albion": "Brighton",
        "Chelsea": "Chelsea",
        "Coventry City": "Coventry",
        "Crystal Palace": "Crystal Palace",
        "Everton": "Everton",
        "Fulham": "Fulham",
        "Hull City": "Hull",
        "Ipswich Town": "Ipswich",
        "Leeds United": "Leeds",
        "Liverpool": "Liverpool",
        "Manchester City": "Man City",
        "Manchester United": "Man United",
        "Newcastle United": "Newcastle",
        "Nottingham Forest": "Nott'm Forest",
        "Sunderland": "Sunderland",
        "Tottenham Hotspur": "Tottenham",
    },
    "eredivisie": {
        "ADO Den Haag": "Den Haag",
        "AZ Alkmaar": "AZ Alkmaar",
        "Ajax Amsterdam": "Ajax",
        "Excelsior": "Excelsior",
        "FC Groningen": "Groningen",
        "FC Twente": "Twente",
        "FC Utrecht": "Utrecht",
        "Feyenoord Rotterdam": "Feyenoord",
        "Fortuna Sittard": "For Sittard",
        "Go Ahead Eagles": "Go Ahead Eagles",
        "Heerenveen": "Heerenveen",
        "NEC Nijmegen": "Nijmegen",
        "PEC Zwolle": "Zwolle",
        "PSV Eindhoven": "PSV Eindhoven",
        "SC Cambuur": "Cambuur",
        "Sparta Rotterdam": "Sparta Rotterdam",
        "Telstar": "Telstar",
        "Willem II": "Willem II",
    },
}


def fetch_espn_finished_matches(
    league: str,
    start_date: date,
    end_date: Optional[date] = None,
) -> List[Tuple]:
    """
    Fetches strictly STATUS_FULL_TIME matches for `league` between `start_date` and `end_date` (inclusive).
    Returns list of tuples: (event_id, league, season_code, match_date_iso, home_team, away_team, hg, ag, ftr).
    """
    slug = ESPN_LEAGUE_SLUGS.get(league)
    if not slug:
        return []

    if end_date is None:
        end_date = datetime.now(timezone.utc).date()

    if start_date > end_date:
        return []

    team_map = ESPN_TEAM_MAP.get(league, {})
    seen_ids = set()
    records: List[Tuple] = []

    curr = start_date
    while curr <= end_date:
        day_str = curr.strftime("%Y%m%d")
        url = f"https://site.api.espn.com/apis/site/v2/sports/soccer/{slug}/scoreboard?dates={day_str}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            print(f"  [!] ESPN fetch skipped for {league} {curr.isoformat()}: {exc}")
            curr += timedelta(days=1)
            continue

        for ev in data.get("events", []):
            ev_id = str(ev.get("id", ""))
            if not ev_id or ev_id in seen_ids:
                continue

            comp = ev.get("competitions", [{}])[0]
            status_name = comp.get("status", {}).get("type", {}).get("name", "")
            if status_name != "STATUS_FULL_TIME":
                continue

            competitors = comp.get("competitors", [])
            home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
            away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
            if not home_c or not away_c:
                continue

            raw_home = home_c.get("team", {}).get("displayName", "")
            raw_away = away_c.get("team", {}).get("displayName", "")
            home_team = team_map.get(raw_home)
            away_team = team_map.get(raw_away)
            if not home_team or not away_team:
                print(f"  [!] Unmapped ESPN team in {league}: '{raw_home}' vs '{raw_away}' — skipping")
                continue

            try:
                hg = int(home_c["score"])
                ag = int(away_c["score"])
            except (KeyError, ValueError, TypeError):
                continue

            ftr = "H" if hg > ag else ("A" if ag > hg else "D")
            match_date_iso = str(ev.get("date", curr.isoformat()))[:10]
            seen_ids.add(ev_id)
            records.append((ev_id, league, ACTIVE_SEASON, match_date_iso, home_team, away_team, hg, ag, ftr))

        curr += timedelta(days=1)

    return records


def sync_live_scores(
    target_leagues: Optional[List[str]] = None,
    db_path: Path = DB_PATH,
    lookback_days: int = 14,
) -> int:
    """
    Syncs finished matches newer than bronze.fixtures into bronze.live_scores.
    Idempotent: safe to re-run at any time.
    """
    leagues = target_leagues or list(ESPN_LEAGUE_SLUGS.keys())
    leagues = [lg for lg in leagues if lg in ESPN_LEAGUE_SLUGS]
    if not leagues:
        return 0

    con = duckdb.connect(str(db_path))
    con.execute("CREATE SCHEMA IF NOT EXISTS bronze;")
    con.execute("""
        CREATE TABLE IF NOT EXISTS bronze.live_scores (
            espn_event_id VARCHAR PRIMARY KEY,
            league_name VARCHAR NOT NULL,
            season_code VARCHAR NOT NULL,
            match_date DATE NOT NULL,
            home_team VARCHAR NOT NULL,
            away_team VARCHAR NOT NULL,
            home_goals INTEGER NOT NULL,
            away_goals INTEGER NOT NULL,
            full_time_result VARCHAR(1) NOT NULL,
            ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
    """)

    today_utc = datetime.now(timezone.utc).date()
    total_upserted = 0

    for lg in leagues:
        # Determine the latest date already settled in bronze.fixtures for active season
        row = con.execute(
            """
            SELECT MAX(TRY_CAST(Date AS DATE))
            FROM bronze.fixtures
            WHERE league_name = ? AND season_code = ? AND FTHG IS NOT NULL;
            """,
            [lg, ACTIVE_SEASON],
        ).fetchone()
        latest_csv_date = row[0] if row and row[0] is not None else (today_utc - timedelta(days=lookback_days))
        # Start 1 day after the latest CSV date (capped at lookback_days to stay fast)
        start_dt = max(latest_csv_date + timedelta(days=1), today_utc - timedelta(days=lookback_days))

        if start_dt > today_utc:
            print(f"  [*] {lg}: bronze.fixtures already current through {latest_csv_date}.")
            continue

        print(f"  Fetching ESPN full-time scores for {lg} ({start_dt.isoformat()} -> {today_utc.isoformat()})...")
        records = fetch_espn_finished_matches(lg, start_dt, today_utc)
        if records:
            con.executemany(
                """
                INSERT OR REPLACE INTO bronze.live_scores (
                    espn_event_id, league_name, season_code, match_date,
                    home_team, away_team, home_goals, away_goals, full_time_result
                ) VALUES (?, ?, ?, CAST(? AS DATE), ?, ?, ?, ?, ?);
                """,
                records,
            )
            total_upserted += len(records)
            print(f"  [✓] {lg}: upserted {len(records)} full-time ESPN matches into bronze.live_scores")
        else:
            print(f"  [*] {lg}: no new full-time ESPN matches in window.")

    con.close()
    return total_upserted


if __name__ == "__main__":
    n = sync_live_scores()
    print(f"\n[✓] Live scores sync complete ({n} total matches upserted).")

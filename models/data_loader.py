#!/usr/bin/env python3
"""
Dual-Mode DuckDB Data Loader for Football Through Data.

Modes:
  - local    : Connects read-only to local `data/football.duckdb` (default when present).
  - snapshot : Loads lightweight ZSTD Parquet snapshots (~1.4 MB) into an in-memory
               DuckDB instance. Used automatically on Streamlit Community Cloud
               (or locally when FTD_DATA_MODE=snapshot).

Environment Variables:
  - FTD_DATA_MODE    : 'auto' (default), 'local', or 'snapshot'
  - FTD_SNAPSHOT_DIR : Optional local directory of Parquet files for offline dry-runs
  - FTD_SNAPSHOT_URL : Base URL for GitHub Release Parquet assets
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import duckdb
import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parent.parent
LOCAL_DB_PATH = ROOT_DIR / "data" / "football.duckdb"
DEFAULT_SNAPSHOT_URL = (
    "https://github.com/edlo-git/football-through-data/releases/download/latest-snapshot"
)

SNAPSHOT_TABLES: List[Tuple[str, str]] = [
    ("silver", "fixtures"),
    ("silver", "scheduled_fixtures"),
    ("silver", "post_europe_performance"),
    ("silver", "eredivisie_player_season_stats"),
    ("gold", "season_snapshots"),
    ("gold", "team_ratings"),
    ("gold", "prediction_tracker"),
    ("gold", "european_fatigue_audit"),
    ("gold", "eredivisie_scouting_rankings"),
    ("bronze", "shot_events"),
]


def resolve_data_mode() -> str:
    """Determines whether to run against local DuckDB or stateless Parquet snapshots."""
    env_mode = os.environ.get("FTD_DATA_MODE", "auto").strip().lower()
    if env_mode in ("local", "snapshot"):
        return env_mode
    return "local" if LOCAL_DB_PATH.exists() else "snapshot"


def _download_snapshots_to_cache(base_url: str, cache_dir: Path) -> Tuple[Path, Dict[str, Any]]:
    """Downloads manifest.json and all Parquet snapshot files from a public Release URL."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "football-through-data/1.0"}

    manifest_url = f"{base_url.rstrip('/')}/manifest.json"
    resp = requests.get(manifest_url, headers=headers, timeout=20)
    resp.raise_for_status()
    manifest = resp.json()
    (cache_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    tables_to_fetch = manifest.get("tables") or [
        {"schema": s, "table": t, "filename": f"{s}__{t}.parquet"}
        for s, t in SNAPSHOT_TABLES
    ]
    for entry in tables_to_fetch:
        fname = entry["filename"]
        file_url = f"{base_url.rstrip('/')}/{fname}"
        f_resp = requests.get(file_url, headers=headers, timeout=30)
        f_resp.raise_for_status()
        (cache_dir / fname).write_bytes(f_resp.content)

    return cache_dir, manifest


def _load_local_manifest(con: duckdb.DuckDBPyConnection) -> Dict[str, Any]:
    """Builds a lightweight metadata manifest from the local DuckDB warehouse."""
    latest_dates: Dict[str, str] = {}
    try:
        rows = con.execute("""
            SELECT league_name, CAST(MAX(match_date) AS VARCHAR)
            FROM silver.fixtures
            WHERE season_code = '2627' AND league_name IN ('premier_league', 'eredivisie')
            GROUP BY league_name
        """).fetchall()
        latest_dates = {lg: dt for lg, dt in rows}
    except Exception:
        pass

    latest_gws: Dict[str, int] = {}
    try:
        rows = con.execute("""
            SELECT league_name, MAX(gameweek)
            FROM gold.season_snapshots
            WHERE league_name IN ('premier_league', 'eredivisie')
            GROUP BY league_name
        """).fetchall()
        latest_gws = {lg: int(gw) for lg, gw in rows}
    except Exception:
        pass

    return {
        "exported_at_utc": None,
        "latest_match_dates": latest_dates,
        "latest_gameweeks": latest_gws,
        "source": str(LOCAL_DB_PATH),
    }


def create_connection_context() -> Dict[str, Any]:
    """
    Creates a read-only DuckDB connection context for either local or snapshot mode.
    Returns dict with keys: 'con', 'mode', 'manifest'.
    """
    mode = resolve_data_mode()

    if mode == "local":
        if not LOCAL_DB_PATH.exists():
            raise FileNotFoundError(
                f"Local DuckDB not found at {LOCAL_DB_PATH}. "
                "Run `python scripts/bootstrap_db.py` or set FTD_DATA_MODE=snapshot."
            )
        con = duckdb.connect(str(LOCAL_DB_PATH), read_only=True)
        manifest = _load_local_manifest(con)
        return {"con": con, "mode": "local", "manifest": manifest}

    # Snapshot mode: read Parquet bundle from local override dir or GitHub Releases
    local_snap_dir = os.environ.get("FTD_SNAPSHOT_DIR", "").strip()
    if local_snap_dir:
        snap_dir = Path(local_snap_dir).resolve()
        manifest_file = snap_dir / "manifest.json"
        if not manifest_file.exists():
            raise FileNotFoundError(f"Snapshot manifest not found at {manifest_file}")
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        manifest["source"] = str(snap_dir)
    else:
        base_url = os.environ.get("FTD_SNAPSHOT_URL", DEFAULT_SNAPSHOT_URL).strip()
        cache_dir = Path(tempfile.gettempdir()) / "ftd_snapshots"
        snap_dir, manifest = _download_snapshots_to_cache(base_url, cache_dir)
        manifest["source"] = base_url

    con = duckdb.connect(":memory:")
    for schema in ("bronze", "silver", "gold"):
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {schema};")

    tables_list = manifest.get("tables") or [
        {"schema": s, "table": t, "filename": f"{s}__{t}.parquet"}
        for s, t in SNAPSHOT_TABLES
    ]
    for entry in tables_list:
        schema = entry["schema"]
        table = entry["table"]
        parquet_path = (snap_dir / entry["filename"]).as_posix()
        con.execute(
            f"CREATE VIEW {schema}.{table} AS SELECT * FROM read_parquet('{parquet_path}');"
        )

    return {"con": con, "mode": "snapshot", "manifest": manifest}


def query_df(
    con: duckdb.DuckDBPyConnection,
    sql: str,
    params: Optional[List[Any]] = None,
) -> pd.DataFrame:
    """Executes a parameterized SQL query and returns a pandas DataFrame."""
    if params is not None:
        return con.execute(sql, params).df()
    return con.execute(sql).df()

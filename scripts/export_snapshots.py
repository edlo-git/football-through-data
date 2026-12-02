#!/usr/bin/env python3
"""
Export lightweight ZSTD-compressed Parquet snapshots + manifest.json from local DuckDB.

Used by GitHub Actions (and local dry-runs) to publish stateless read-only snapshots
for the $0/month Streamlit Community Cloud deployment.

Usage:
    python scripts/export_snapshots.py
    python scripts/export_snapshots.py --out-dir dist/snapshots
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import duckdb

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"
DEFAULT_OUT_DIR = BASE_DIR / "dist" / "snapshots"

# Exact tables consumed by the 4-tab hosted Streamlit workbench
SNAPSHOT_TABLES = [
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


def export_snapshots(db_path: Path = DB_PATH, out_dir: Path = DEFAULT_OUT_DIR) -> dict:
    if not db_path.exists():
        raise FileNotFoundError(f"DuckDB warehouse not found at {db_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path), read_only=True)

    manifest_tables = []
    total_bytes = 0

    for schema, table in SNAPSHOT_TABLES:
        fqn = f"{schema}.{table}"
        filename = f"{schema}__{table}.parquet"
        out_file = out_dir / filename

        row_count = int(con.execute(f"SELECT count(*) FROM {fqn};").fetchone()[0])
        con.execute(
            f"COPY {fqn} TO '{out_file.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);"
        )
        size_bytes = out_file.stat().st_size
        total_bytes += size_bytes

        manifest_tables.append({
            "schema": schema,
            "table": table,
            "filename": filename,
            "rows": row_count,
            "bytes": size_bytes,
        })
        print(f"  [✓] {fqn:40s} -> {filename:42s} ({row_count:>7,} rows | {size_bytes / 1024:6.1f} KB)")

    # Capture freshness metadata for UI header / footer and daily smart-skip checks
    latest_dates = {}
    season_match_counts = {}
    for lg, cnt, dt in con.execute("""
        SELECT league_name, COUNT(*), CAST(MAX(match_date) AS VARCHAR)
        FROM silver.fixtures
        WHERE season_code = '2627' AND league_name IN ('premier_league', 'eredivisie')
        GROUP BY league_name
    """).fetchall():
        latest_dates[lg] = dt
        season_match_counts[lg] = int(cnt)

    latest_gws = {}
    for lg, gw in con.execute("""
        SELECT league_name, MAX(gameweek)
        FROM gold.season_snapshots
        WHERE league_name IN ('premier_league', 'eredivisie')
        GROUP BY league_name
    """).fetchall():
        latest_gws[lg] = int(gw)

    con.close()

    manifest = {
        "exported_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "latest_match_dates": latest_dates,
        "season_match_counts": season_match_counts,
        "latest_gameweeks": latest_gws,
        "total_bytes": total_bytes,
        "tables": manifest_tables,
    }

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[✓] Exported {len(manifest_tables)} Parquet snapshots + manifest.json to {out_dir} "
        f"({total_bytes / 1024 / 1024:.2f} MB total)"
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export DuckDB tables to ZSTD Parquet snapshots")
    parser.add_argument("--db", type=Path, default=DB_PATH, help="Path to local DuckDB file")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    args = parser.parse_args()
    export_snapshots(db_path=args.db, out_dir=args.out_dir)

#!/usr/bin/env python3
"""
Backward-compatibility proxy for ingestion.fetch_historical
"""
from ingestion.fetch_historical import (
    download_data,
    load_into_duckdb,
    RAW_DATA_DIR,
    DB_PATH,
    SEASONS,
    LEAGUES,
    BASE_URL
)

if __name__ == "__main__":
    downloaded = download_data(current_season_only=False)
    load_into_duckdb(downloaded)

#!/usr/bin/env python3
"""
Backward-compatibility proxy for ingestion.fetch_upcoming
"""
from ingestion.fetch_upcoming import sync_upcoming_fixtures, URL, DIV_MAPPING, DB_PATH

if __name__ == "__main__":
    sync_upcoming_fixtures()

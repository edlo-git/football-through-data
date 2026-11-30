-- ====================================================================
-- Medallion Tier 1: Bronze Schema (Raw Ingestion Layer)
-- ====================================================================
-- Immutable raw fixtures, live upcoming feeds, and raw spatial shot events.
-- Populated directly via ingestion/fetch_historical.py and ingestion/fetch_upcoming.py.

CREATE SCHEMA IF NOT EXISTS bronze;

-- 1. Unified Raw Historical Fixtures
CREATE TABLE IF NOT EXISTS bronze.fixtures (
    league_name VARCHAR NOT NULL,
    season_code VARCHAR NOT NULL,
    raw_date VARCHAR NOT NULL,
    home_team VARCHAR NOT NULL,
    away_team VARCHAR NOT NULL,
    home_goals INT,
    away_goals INT,
    full_time_result VARCHAR(1),
    half_time_home_goals INT,
    half_time_away_goals INT,
    half_time_result VARCHAR(1),
    b365_home_odds DOUBLE,
    b365_draw_odds DOUBLE,
    b365_away_odds DOUBLE
);

-- 2. Raw Live Upcoming Fixtures Feed
CREATE TABLE IF NOT EXISTS bronze.upcoming_fixtures (
    Div VARCHAR,
    Date VARCHAR,
    Time VARCHAR,
    HomeTeam VARCHAR,
    AwayTeam VARCHAR,
    FTHG DOUBLE,
    FTAG DOUBLE,
    FTR VARCHAR,
    HTHG DOUBLE,
    HTAG DOUBLE,
    HTR VARCHAR,
    B365H DOUBLE,
    B365D DOUBLE,
    B365A DOUBLE
);

-- 3. Raw Spatial Shot Events Telemetry
-- Coordinate Standard: Normalized [0, 1] grid (X: 0=own goal, 1=opponent goal; Y: 0=left, 1=right)
CREATE TABLE IF NOT EXISTS bronze.shot_events (
    shot_id VARCHAR PRIMARY KEY,
    fixture_id VARCHAR NOT NULL,
    match_date VARCHAR NOT NULL,
    minute INT,
    second INT,
    team_name VARCHAR NOT NULL,
    player_name VARCHAR NOT NULL,
    shot_type VARCHAR,          -- 'open_play', 'set_piece', 'penalty', 'counter_attack'
    body_part VARCHAR,          -- 'right_foot', 'left_foot', 'header', 'other'
    coord_x DOUBLE,             -- Normalized pitch length [0.0, 1.0]
    coord_y DOUBLE,             -- Normalized pitch width [0.0, 1.0]
    shot_distance_m DOUBLE,
    shot_angle_rad DOUBLE,
    is_goal BOOLEAN DEFAULT FALSE,
    is_on_target BOOLEAN DEFAULT FALSE,
    xg_value DOUBLE
);

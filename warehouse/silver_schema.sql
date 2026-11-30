-- ====================================================================
-- Medallion Tier 2: Silver Schema (Cleaned, Feature-Enriched Layer)
-- ====================================================================
-- Leakage-free features, vig-stripped consensus market odds, and rest/fatigue indices.

CREATE SCHEMA IF NOT EXISTS silver;

-- 1. Cleaned Fixtures & Vig-Free Market Probabilities
CREATE TABLE IF NOT EXISTS silver.fixtures (
    fixture_id VARCHAR PRIMARY KEY,
    league_name VARCHAR NOT NULL,
    season_code VARCHAR NOT NULL,
    match_date VARCHAR NOT NULL,
    home_team VARCHAR NOT NULL,
    away_team VARCHAR NOT NULL,
    home_goals INT NOT NULL,
    away_goals INT NOT NULL,
    full_time_result VARCHAR(1) NOT NULL,
    home_xg DOUBLE,
    away_xg DOUBLE,
    b365_home_odds DOUBLE,
    b365_draw_odds DOUBLE,
    b365_away_odds DOUBLE,
    market_p_home DOUBLE,        -- Vig-free implied probability (Power / Additive normalized)
    market_p_draw DOUBLE,        -- Vig-free implied probability
    market_p_away DOUBLE,        -- Vig-free implied probability
    bookmaker_vig DOUBLE,        -- Overround margin: (1/H + 1/D + 1/A) - 1.0
    split_group VARCHAR DEFAULT 'TRAIN' -- 'TRAIN' (< T) vs 'EVAL' (>= T)
);

-- 2. Verified UEFA Match Fixtures (2021/22 - 2024/25)
CREATE TABLE IF NOT EXISTS silver.uefa_fixtures (
    uefa_id VARCHAR PRIMARY KEY,
    season_code VARCHAR NOT NULL,
    competition VARCHAR NOT NULL,        -- 'UCL', 'UEL', 'UECL', 'SuperCup'
    match_date DATE NOT NULL,
    day_of_week VARCHAR NOT NULL,
    team VARCHAR NOT NULL,
    opponent VARCHAR NOT NULL,
    is_home BOOLEAN NOT NULL,
    stage VARCHAR NOT NULL
);

-- 3. Scheduled Match Calendar & European Congestion Tracking
CREATE TABLE IF NOT EXISTS silver.scheduled_fixtures (
    fixture_id VARCHAR PRIMARY KEY,
    season_code VARCHAR NOT NULL,
    league_name VARCHAR NOT NULL,
    gameweek INT,
    match_date VARCHAR NOT NULL,
    kickoff_time VARCHAR DEFAULT '15:00',
    home_team VARCHAR NOT NULL,
    away_team VARCHAR NOT NULL,
    home_in_europe BOOLEAN DEFAULT FALSE,
    home_europe_comp VARCHAR DEFAULT 'None', -- 'UCL', 'UEL', 'UECL'
    away_in_europe BOOLEAN DEFAULT FALSE,
    away_europe_comp VARCHAR DEFAULT 'None',
    home_rest_hours INT DEFAULT 168,
    away_rest_hours INT DEFAULT 168,
    home_fatigue_att_mult DOUBLE DEFAULT 1.0, -- Attack haircut: e.g. 0.93x (<72h) or 0.97x (72-96h)
    home_fatigue_def_mult DOUBLE DEFAULT 1.0, -- Defense penalty: e.g. 1.06x (<72h) or 1.02x (72-96h)
    away_fatigue_att_mult DOUBLE DEFAULT 1.0,
    away_fatigue_def_mult DOUBLE DEFAULT 1.0,
    b365_home_odds DOUBLE,
    b365_draw_odds DOUBLE,
    b365_away_odds DOUBLE,
    status VARCHAR DEFAULT 'SCHEDULED'        -- 'SCHEDULED' vs 'COMPLETED'
);

-- 4. Post-European Match Performance Audit Ledger (Opponent-Adjusted)
CREATE TABLE IF NOT EXISTS silver.post_europe_performance (
    fixture_id VARCHAR NOT NULL,
    season_code VARCHAR NOT NULL,
    match_date DATE NOT NULL,
    team VARCHAR NOT NULL,
    opponent VARCHAR NOT NULL,
    is_home INT NOT NULL,
    goals_scored INT NOT NULL,
    goals_conceded INT NOT NULL,
    actual_gd INT NOT NULL,
    actual_points INT NOT NULL,
    market_p_win DOUBLE NOT NULL,
    market_p_draw DOUBLE NOT NULL,
    market_p_loss DOUBLE NOT NULL,
    market_xpts DOUBLE NOT NULL,
    market_xgd DOUBLE NOT NULL,
    pts_over_expected DOUBLE NOT NULL,
    gd_over_expected DOUBLE NOT NULL,
    prev_match_date DATE,
    prev_comp VARCHAR,
    true_rest_days INT NOT NULL,
    is_post_europe BOOLEAN NOT NULL,
    is_full_rest BOOLEAN NOT NULL,
    rest_category VARCHAR NOT NULL,
    PRIMARY KEY (fixture_id, team)
);

-- 5. Leakage-Free Match Features View
CREATE VIEW IF NOT EXISTS silver.v_match_features AS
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
    f.home_xg,
    f.away_xg,
    f.market_p_home,
    f.market_p_draw,
    f.market_p_away,
    f.bookmaker_vig,
    (f.home_goals - f.away_goals) AS goal_difference,
    (f.home_goals + f.away_goals) AS total_goals,
    CASE WHEN (f.home_goals + f.away_goals) > 2.5 THEN 1 ELSE 0 END AS is_over_25,
    CASE WHEN f.home_goals > 0 AND f.away_goals > 0 THEN 1 ELSE 0 END AS is_btts
FROM silver.fixtures f;

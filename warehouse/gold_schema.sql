-- ====================================================================
-- Medallion Tier 3: Gold Schema (Business & Decision Engine Layer)
-- ====================================================================
-- Pre-match quantitative pricing, closed-loop reconciliation, immutable
-- season snapshots, European fatigue audit, and cross-league scouting progression tables.

CREATE SCHEMA IF NOT EXISTS gold;

-- 1. Closed-Loop Prediction Tracker & Accuracy Audit Ledger
CREATE TABLE IF NOT EXISTS gold.prediction_tracker (
    tracker_id VARCHAR PRIMARY KEY,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    league_name VARCHAR NOT NULL,
    match_date VARCHAR NOT NULL,
    home_team VARCHAR NOT NULL,
    away_team VARCHAR NOT NULL,
    exp_goals_home DOUBLE NOT NULL,
    exp_goals_away DOUBLE NOT NULL,
    pred_p_home DOUBLE NOT NULL,
    pred_p_draw DOUBLE NOT NULL,
    pred_p_away DOUBLE NOT NULL,
    pred_fair_odds_h DOUBLE NOT NULL,
    pred_fair_odds_d DOUBLE NOT NULL,
    pred_fair_odds_a DOUBLE NOT NULL,
    pred_over25 DOUBLE,
    pred_btts DOUBLE,
    market_odds_h DOUBLE,
    market_odds_d DOUBLE,
    market_odds_a DOUBLE,
    edge_home DOUBLE,
    edge_away DOUBLE,
    actual_home_goals INT,
    actual_away_goals INT,
    actual_result VARCHAR(1),
    brier_score DOUBLE,
    status VARCHAR DEFAULT 'PENDING',  -- 'PENDING' vs 'SETTLED'
    market_bias_flag VARCHAR
);

-- 2. Immutable Gameweek Season Snapshots (5,000-Run Monte Carlo)
CREATE TABLE IF NOT EXISTS gold.season_snapshots (
    snapshot_id VARCHAR PRIMARY KEY,
    snapshot_date VARCHAR NOT NULL,
    league_name VARCHAR NOT NULL,
    season_code VARCHAR NOT NULL,
    gameweek INT NOT NULL,
    team_name VARCHAR NOT NULL,
    banked_pts INT NOT NULL,
    exp_final_pts DOUBLE NOT NULL,
    title_prob DOUBLE NOT NULL,
    cl_prob DOUBLE NOT NULL,           -- Top 4 (EPL) / Top 3 (Eredivisie)
    relegation_prob DOUBLE NOT NULL,
    sim_runs INT DEFAULT 5000
);

-- 3. Rolling Multi-Class Model Accuracy & Calibration Metrics
CREATE TABLE IF NOT EXISTS gold.model_accuracy_metrics (
    metric_id VARCHAR PRIMARY KEY,
    computed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    league_name VARCHAR NOT NULL,
    season_code VARCHAR NOT NULL,
    evaluated_gameweek INT NOT NULL,
    matches_evaluated INT NOT NULL,
    rolling_brier_score DOUBLE NOT NULL,
    benchmark_market_brier DOUBLE NOT NULL,
    brier_skill_score DOUBLE NOT NULL,
    log_loss DOUBLE NOT NULL,
    value_bets_count INT NOT NULL,
    value_bets_roi_pct DOUBLE NOT NULL,
    calibration_status VARCHAR NOT NULL
);

-- 4. Cross-League Eredivisie Scouting Rankings & Progression Matrix
CREATE TABLE IF NOT EXISTS gold.eredivisie_scouting_rankings (
    player_name VARCHAR NOT NULL,
    historical_eredivisie_club VARCHAR NOT NULL,
    current_club_2026 VARCHAR,
    current_league_2026 VARCHAR,
    health_status_2026 VARCHAR,
    transfer_fee_eur VARCHAR,
    market_outcome VARCHAR,
    age INT,
    player_role VARCHAR,
    season VARCHAR,
    shots_taken DOUBLE,
    goals_scored DOUBLE,
    total_xg DOUBLE,
    finishing_delta_xg DOUBLE,
    xg_per_shot DOUBLE,
    chances_created DOUBLE,
    assists_provided DOUBLE,
    xa_created DOUBLE,
    total_npxg_plus_xa DOUBLE,
    epl_translated_npxg_xa DOUBLE,    -- Calibrated 0.72x translation haircut
    age_surplus_production DOUBLE,    -- Relative to empirical age-curve: mu(Age) = b0 + b1*Age + b2*Age^2
    form_status VARCHAR,
    form_finishing_index DOUBLE,
    is_u23_breakout BOOLEAN,
    scouting_grade DOUBLE,
    PRIMARY KEY (player_name, historical_eredivisie_club, season)
);

-- 5. Audited European Fixture Fatigue & Congestion Ledger
CREATE TABLE IF NOT EXISTS gold.european_fatigue_audit (
    club VARCHAR PRIMARY KEY,
    n_post_europe INT NOT NULL,
    n_full_rest INT NOT NULL,
    ppg_post_europe DOUBLE NOT NULL,
    ppg_full_rest DOUBLE NOT NULL,
    ppg_swing DOUBLE NOT NULL,
    gd_post_europe DOUBLE NOT NULL,
    gd_full_rest DOUBLE NOT NULL,
    gd_swing DOUBLE NOT NULL,
    pts_oe_post_europe DOUBLE NOT NULL,
    pts_oe_full_rest DOUBLE NOT NULL,
    pts_oe_swing DOUBLE NOT NULL,
    gd_oe_post_europe DOUBLE NOT NULL,
    gd_oe_full_rest DOUBLE NOT NULL,
    gd_oe_swing DOUBLE NOT NULL
);

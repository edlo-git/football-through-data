-- ====================================================================
-- Good First Query 03: European Congestion & Rest Penalty Audit
-- ====================================================================
-- Inspects how UEFA mid-week fixtures (Champions League / Europa League)
-- create acute rest deficits (<96 hours) that penalize domestic weekend fixtures
-- via attack haircuts (0.93x - 0.97x) and defensive penalties (1.02x - 1.06x).
--
-- How to run in terminal:
--   duckdb data/football.duckdb -f queries/03_european_fatigue.sql
-- Or via Python:
--   import duckdb; duckdb.connect('data/football.duckdb').sql(open('queries/03_european_fatigue.sql').read()).show()

SELECT 
    match_date AS "Match Date",
    league_name AS "League",
    home_team AS "Home Team",
    away_team AS "Away Team",
    CASE 
        WHEN home_in_europe THEN home_europe_comp || ' (' || home_rest_hours || 'h rest)'
        ELSE 'Clean Rest (168h)' 
    END AS "Home Rest Window",
    CASE 
        WHEN away_in_europe THEN away_europe_comp || ' (' || away_rest_hours || 'h rest)'
        ELSE 'Clean Rest (168h)' 
    END AS "Away Rest Window",
    ROUND(home_fatigue_att_mult, 3) AS "Home Att Mult",
    ROUND(away_fatigue_def_mult, 3) AS "Away Def Mult",
    b365_home_odds AS "B365 Home Odds",
    b365_away_odds AS "B365 Away Odds",
    status AS "Status"
FROM silver.scheduled_fixtures
WHERE home_rest_hours < 96 OR away_rest_hours < 96
ORDER BY match_date ASC
LIMIT 15;

-- ====================================================================
-- Good First Query 02: Cross-League Translation & Scouting Haircut
-- ====================================================================
-- Demonstrates the empirical 0.72x non-penalty translation haircut applied
-- to Dutch offensive metrics (npXG + xA) when projecting Premier League output,
-- alongside quadratic age-curve surplus (mu(Age) = b0 + b1*Age + b2*Age^2).
--
-- How to run in terminal:
--   duckdb data/football.duckdb -f queries/02_cross_league_haircut.sql
-- Or via Python:
--   import duckdb; duckdb.connect('data/football.duckdb').sql(open('queries/02_cross_league_haircut.sql').read()).show()

SELECT 
    player_name AS "Player",
    historical_eredivisie_club AS "Dutch Club",
    current_club_2026 AS "Current Club (2026)",
    age AS "Age",
    ROUND(total_npxg_plus_xa, 1) AS "Raw Eredivisie np(xG+xA)",
    ROUND(epl_translated_npxg_xa, 1) AS "0.72x EPL Projection",
    ROUND(age_surplus_production, 2) AS "Age Curve Surplus",
    is_u23_breakout AS "U23 Breakout",
    scouting_grade AS "Scouting Grade (0-100)"
FROM gold.eredivisie_scouting_rankings
WHERE scouting_grade >= 80.0
ORDER BY scouting_grade DESC
LIMIT 15;

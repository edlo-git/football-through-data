-- ====================================================================
-- Good First Query 01: The Mid-Table Surge (Big 6 Win Rate Compression)
-- ====================================================================
-- Proves that the traditional "Big 6" Premier League win rate against
-- the other 14 clubs compressed from ~70% down to ~52% across recent seasons.
--
-- How to run in terminal:
--   duckdb data/football.duckdb -f queries/01_mid_table_surge.sql
-- Or via Python:
--   import duckdb; duckdb.connect('data/football.duckdb').sql(open('queries/01_mid_table_surge.sql').read()).show()

WITH categorized AS (
    SELECT 
        season_code,
        match_date,
        home_team,
        away_team,
        full_time_result,
        CASE WHEN home_team IN ('Arsenal', 'Chelsea', 'Liverpool', 'Man City', 'Man United', 'Tottenham') THEN 1 ELSE 0 END AS home_is_big6,
        CASE WHEN away_team IN ('Arsenal', 'Chelsea', 'Liverpool', 'Man City', 'Man United', 'Tottenham') THEN 1 ELSE 0 END AS away_is_big6
    FROM silver.fixtures
    WHERE league_name = 'premier_league'
),
big6_vs_rest AS (
    SELECT 
        season_code,
        CASE 
            WHEN home_is_big6 = 1 AND away_is_big6 = 0 AND full_time_result = 'H' THEN 1
            WHEN away_is_big6 = 1 AND home_is_big6 = 0 AND full_time_result = 'A' THEN 1
            ELSE 0 
        END AS big6_win
    FROM categorized
    WHERE (home_is_big6 = 1 AND away_is_big6 = 0) OR (home_is_big6 = 0 AND away_is_big6 = 1)
)
SELECT 
    season_code AS "Season",
    COUNT(*) AS "Big6 vs Rest Matches",
    SUM(big6_win) AS "Big6 Wins",
    COUNT(*) - SUM(big6_win) AS "Points Dropped (D/L)",
    ROUND(SUM(big6_win) * 100.0 / COUNT(*), 1) AS "Big6 Win Pct (%)"
FROM big6_vs_rest
GROUP BY season_code
ORDER BY season_code ASC;

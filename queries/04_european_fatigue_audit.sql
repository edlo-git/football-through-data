-- ====================================================================
-- Good First Query 04: European Fixture Fatigue Audit (2021/22 - 2024/25)
-- ====================================================================
-- Evaluates Premier League performance following European midweek fixtures
-- (Champions League, Europa League, Conference League) vs. Full Rest (>4 days).
-- Accounts for Opponent Bias using Market Expected Points (xPts) and Expected Goal Difference (xGD).
--
-- How to run in terminal:
--   duckdb data/football.duckdb -f queries/04_european_fatigue_audit.sql
-- Or via Python:
--   import duckdb; duckdb.connect('data/football.duckdb').sql(open('queries/04_european_fatigue_audit.sql').read()).show()

SELECT 
    club AS "Club",
    n_post_europe AS "N (Post-EU <=4d)",
    n_full_rest AS "N (Full Rest >4d)",
    
    -- Raw Metrics
    ppg_post_europe AS "PPG (Post)",
    ppg_full_rest AS "PPG (Full)",
    ppg_swing AS "PPG Swing",
    gd_post_europe AS "GD/g (Post)",
    gd_full_rest AS "GD/g (Full)",
    gd_swing AS "GD Swing",
    
    -- Opponent-Adjusted Points Over Expected (Pts - xPts)
    pts_oe_post_europe AS "Pts OE (Post)",
    pts_oe_full_rest AS "Pts OE (Full)",
    pts_oe_swing AS "Pts OE Swing",
    
    -- Opponent-Adjusted Goal Difference Over Expected (GD - xGD)
    gd_oe_post_europe AS "GD OE (Post)",
    gd_oe_full_rest AS "GD OE (Full)",
    gd_oe_swing AS "GD OE Swing"
FROM gold.european_fatigue_audit
ORDER BY pts_oe_swing ASC;

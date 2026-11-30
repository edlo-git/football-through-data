#!/usr/bin/env python3
"""
European Fixture Fatigue & Rest Audit Engine
1. Merges Premier League fixtures with verified UEFA fixtures (silver.uefa_fixtures).
2. Computes true rest days since last competitive fixture (including UCL/UEL/UECL).
3. Flags post-Europe matches (rest <= 4 days following UEFA competition).
4. Calculates Opponent-Adjusted Performance:
   - Market Expected Points (xPts) vs. Actual Points (Points Over Expected)
   - Market Expected Goal Difference (xGD) vs. Actual Goal Difference
5. Populates:
   - silver.post_europe_performance (match-level unpivoted ledger)
   - gold.european_fatigue_audit (club-level audited summary table)
"""

import duckdb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

def run_european_fatigue_audit():
    print(f"Connecting to DuckDB at {DB_PATH}...")
    con = duckdb.connect(str(DB_PATH))
    
    con.execute("CREATE SCHEMA IF NOT EXISTS silver;")
    con.execute("CREATE SCHEMA IF NOT EXISTS gold;")
    
    print("Building silver.post_europe_performance match-level ledger...")
    con.execute("""
        CREATE OR REPLACE TABLE silver.post_europe_performance AS
        WITH pl_team_matches AS (
            SELECT 
                fixture_id,
                season_code,
                match_date,
                home_team as team,
                away_team as opponent,
                1 as is_home,
                home_goals as goals_scored,
                away_goals as goals_conceded,
                home_goals - away_goals as actual_gd,
                CASE WHEN full_time_result = 'H' THEN 3 WHEN full_time_result = 'D' THEN 1 ELSE 0 END as actual_points,
                market_p_home as market_p_win,
                market_p_draw as market_p_draw,
                market_p_away as market_p_loss,
                (3.0 * market_p_home) + (1.0 * market_p_draw) as market_xpts,
                (market_p_home - market_p_away) * 1.8 as market_xgd
            FROM silver.fixtures
            WHERE league_name = 'premier_league' AND season_code IN ('2122', '2223', '2324', '2425')
            
            UNION ALL
            
            SELECT 
                fixture_id,
                season_code,
                match_date,
                away_team as team,
                home_team as opponent,
                0 as is_home,
                away_goals as goals_scored,
                home_goals as goals_conceded,
                away_goals - home_goals as actual_gd,
                CASE WHEN full_time_result = 'A' THEN 3 WHEN full_time_result = 'D' THEN 1 ELSE 0 END as actual_points,
                market_p_away as market_p_win,
                market_p_draw as market_p_draw,
                market_p_home as market_p_loss,
                (3.0 * market_p_away) + (1.0 * market_p_draw) as market_xpts,
                (market_p_away - market_p_home) * 1.8 as market_xgd
            FROM silver.fixtures
            WHERE league_name = 'premier_league' AND season_code IN ('2122', '2223', '2324', '2425')
        ),
        all_events AS (
            SELECT match_date, team, 'PL' as comp, 'Domestic' as stage
            FROM pl_team_matches
            UNION ALL
            SELECT match_date, team, competition as comp, stage
            FROM silver.uefa_fixtures
        ),
        pl_with_prev AS (
            SELECT 
                m.*,
                (
                    SELECT e.match_date 
                    FROM all_events e 
                    WHERE e.team = m.team AND e.match_date < m.match_date
                    ORDER BY e.match_date DESC
                    LIMIT 1
                ) as prev_match_date,
                (
                    SELECT e.comp 
                    FROM all_events e 
                    WHERE e.team = m.team AND e.match_date < m.match_date
                    ORDER BY e.match_date DESC
                    LIMIT 1
                ) as prev_comp
            FROM pl_team_matches m
            WHERE 
                (team = 'Man City' AND season_code IN ('2122', '2223', '2324', '2425')) OR
                (team = 'Arsenal' AND season_code IN ('2223', '2324', '2425')) OR
                (team = 'Liverpool' AND season_code IN ('2122', '2223', '2324', '2425')) OR
                (team = 'Chelsea' AND season_code IN ('2122', '2223', '2425')) OR
                (team = 'Man United' AND season_code IN ('2122', '2223', '2324', '2425')) OR
                (team = 'Tottenham' AND season_code IN ('2122', '2223', '2425')) OR
                (team = 'West Ham' AND season_code IN ('2122', '2223', '2324')) OR
                (team = 'Aston Villa' AND season_code IN ('2324', '2425')) OR
                (team = 'Newcastle' AND season_code IN ('2324')) OR
                (team = 'Brighton' AND season_code IN ('2324')) OR
                (team = 'Leicester' AND season_code IN ('2122'))
        )
        SELECT 
            fixture_id,
            season_code,
            match_date,
            team,
            opponent,
            is_home,
            goals_scored,
            goals_conceded,
            actual_gd,
            actual_points,
            market_p_win,
            market_p_draw,
            market_p_loss,
            market_xpts,
            market_xgd,
            actual_points - market_xpts as pts_over_expected,
            actual_gd - market_xgd as gd_over_expected,
            prev_match_date,
            prev_comp,
            datediff('day', prev_match_date, match_date) as true_rest_days,
            CASE 
                WHEN prev_comp IN ('UCL', 'UEL', 'UECL', 'SuperCup') AND datediff('day', prev_match_date, match_date) <= 4 THEN TRUE
                ELSE FALSE
            END as is_post_europe,
            CASE 
                WHEN datediff('day', prev_match_date, match_date) > 4 THEN TRUE
                ELSE FALSE
            END as is_full_rest,
            CASE 
                WHEN prev_comp IN ('UCL', 'UEL', 'UECL', 'SuperCup') AND datediff('day', prev_match_date, match_date) <= 4 THEN 'Post-Europe (<=4d)'
                WHEN datediff('day', prev_match_date, match_date) > 4 THEN 'Full Rest (>4d)'
                ELSE 'Domestic Midweek (<=4d)'
            END as rest_category
        FROM pl_with_prev;
    """)
    
    n_post = con.execute("SELECT count(*) FROM silver.post_europe_performance WHERE is_post_europe = TRUE").fetchone()[0]
    n_full = con.execute("SELECT count(*) FROM silver.post_europe_performance WHERE is_full_rest = TRUE").fetchone()[0]
    print(f"[✓] silver.post_europe_performance populated: {n_post} post-Europe matches, {n_full} full-rest matches.")

    print("\nBuilding gold.european_fatigue_audit club-level summary table...")
    con.execute("""
        CREATE OR REPLACE TABLE gold.european_fatigue_audit AS
        SELECT 
            team as club,
            count(CASE WHEN is_post_europe THEN 1 END) as n_post_europe,
            count(CASE WHEN is_full_rest THEN 1 END) as n_full_rest,
            
            -- Raw Points Per Game
            ROUND(avg(CASE WHEN is_post_europe THEN actual_points END), 2) as ppg_post_europe,
            ROUND(avg(CASE WHEN is_full_rest THEN actual_points END), 2) as ppg_full_rest,
            ROUND(avg(CASE WHEN is_post_europe THEN actual_points END) - 
                  avg(CASE WHEN is_full_rest THEN actual_points END), 2) as ppg_swing,
                  
            -- Raw Goal Difference Per Game
            ROUND(avg(CASE WHEN is_post_europe THEN actual_gd END), 2) as gd_post_europe,
            ROUND(avg(CASE WHEN is_full_rest THEN actual_gd END), 2) as gd_full_rest,
            ROUND(avg(CASE WHEN is_post_europe THEN actual_gd END) - 
                  avg(CASE WHEN is_full_rest THEN actual_gd END), 2) as gd_swing,
                  
            -- Opponent-Adjusted Points Over Expected (Pts - xPts)
            ROUND(avg(CASE WHEN is_post_europe THEN pts_over_expected END), 2) as pts_oe_post_europe,
            ROUND(avg(CASE WHEN is_full_rest THEN pts_over_expected END), 2) as pts_oe_full_rest,
            ROUND(avg(CASE WHEN is_post_europe THEN pts_over_expected END) - 
                  avg(CASE WHEN is_full_rest THEN pts_over_expected END), 2) as pts_oe_swing,

            -- Goal Difference Over Expected (GD - xGD)
            ROUND(avg(CASE WHEN is_post_europe THEN gd_over_expected END), 2) as gd_oe_post_europe,
            ROUND(avg(CASE WHEN is_full_rest THEN gd_over_expected END), 2) as gd_oe_full_rest,
            ROUND(avg(CASE WHEN is_post_europe THEN gd_over_expected END) - 
                  avg(CASE WHEN is_full_rest THEN gd_over_expected END), 2) as gd_oe_swing
        FROM silver.post_europe_performance
        GROUP BY team
        ORDER BY pts_oe_swing ASC;
    """)

    audit_df = con.execute("SELECT * FROM gold.european_fatigue_audit").df()
    print("\n=== GOLD AUDIT TABLE: POST-EUROPE VS FULL REST PERFORMANCE ===")
    print(audit_df.to_string(index=False))

    con.close()
    return audit_df

if __name__ == "__main__":
    run_european_fatigue_audit()

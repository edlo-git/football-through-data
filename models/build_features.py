#!/usr/bin/env python3
"""
Feature Engineering Pipeline for Hybrid Bayesian + XGBoost Modeling.
Strictly prevents data leakage:
- All rolling stats, rest days, and head-to-head metrics use LAG / PRECEDING rows strictly prior to match kickoff.
- Integrates UEFA match dates from silver.uefa_fixtures to compute TRUE rest days and flag post-European congestion.
- Outputs silver.match_features table in DuckDB.
"""

import duckdb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

def build_features():
    print(f"Connecting to DuckDB at {DB_PATH}...")
    con = duckdb.connect(str(DB_PATH))
    
    print("Building leakage-free rolling team match features with UEFA congestion integration...")
    con.execute("""
        CREATE OR REPLACE TABLE silver.match_features AS
        WITH team_matches AS (
            -- Unpivot every domestic match into team perspective
            SELECT 
                fixture_id,
                league_name,
                season_code,
                match_date,
                home_team as team,
                away_team as opponent,
                1 as is_home,
                home_goals as goals_scored,
                away_goals as goals_conceded,
                home_goals - away_goals as goal_diff,
                CASE WHEN full_time_result = 'H' THEN 3 WHEN full_time_result = 'D' THEN 1 ELSE 0 END as points,
                coalesce(home_xg, CAST(home_goals AS DOUBLE)) as xg_scored,
                coalesce(away_xg, CAST(away_goals AS DOUBLE)) as xg_conceded
            FROM silver.fixtures
            WHERE home_goals IS NOT NULL
            
            UNION ALL
            
            SELECT 
                fixture_id,
                league_name,
                season_code,
                match_date,
                away_team as team,
                home_team as opponent,
                0 as is_home,
                away_goals as goals_scored,
                home_goals as goals_conceded,
                away_goals - home_goals as goal_diff,
                CASE WHEN full_time_result = 'A' THEN 3 WHEN full_time_result = 'D' THEN 1 ELSE 0 END as points,
                coalesce(away_xg, CAST(away_goals AS DOUBLE)) as xg_scored,
                coalesce(home_xg, CAST(home_goals AS DOUBLE)) as xg_conceded
            FROM silver.fixtures
            WHERE home_goals IS NOT NULL
        ),
        all_competitive_matches AS (
            SELECT match_date, team, 'DOMESTIC' as comp_type, 'DOMESTIC' as comp_name
            FROM team_matches
            UNION ALL
            SELECT match_date, team, 'UEFA' as comp_type, competition as comp_name
            FROM silver.uefa_fixtures
        ),
        team_matches_with_rest AS (
            SELECT 
                tm.*,
                (
                    SELECT acm.match_date 
                    FROM all_competitive_matches acm 
                    WHERE acm.team = tm.team AND acm.match_date < tm.match_date
                    ORDER BY acm.match_date DESC
                    LIMIT 1
                ) as prev_match_date,
                (
                    SELECT acm.comp_type 
                    FROM all_competitive_matches acm 
                    WHERE acm.team = tm.team AND acm.match_date < tm.match_date
                    ORDER BY acm.match_date DESC
                    LIMIT 1
                ) as prev_comp_type,
                (
                    SELECT acm.comp_name 
                    FROM all_competitive_matches acm 
                    WHERE acm.team = tm.team AND acm.match_date < tm.match_date
                    ORDER BY acm.match_date DESC
                    LIMIT 1
                ) as prev_comp_name
            FROM team_matches tm
        ),
        team_rolling AS (
            -- Compute rolling statistics strictly using PRIOR matches
            SELECT 
                fixture_id,
                team,
                is_home,
                match_date,
                -- True rest days including European midweeks
                coalesce(datediff('day', prev_match_date, match_date), 7) as rest_days,
                CASE 
                    WHEN prev_comp_type = 'UEFA' AND datediff('day', prev_match_date, match_date) <= 4 THEN TRUE 
                    ELSE FALSE 
                END as is_post_europe,
                coalesce(prev_comp_name, 'DOMESTIC') as prev_comp,
                -- Rolling 5-match domestic form strictly prior to kickoff
                avg(points) OVER (PARTITION BY team ORDER BY match_date, fixture_id ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) as roll5_pts_per_game,
                avg(goal_diff) OVER (PARTITION BY team ORDER BY match_date, fixture_id ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) as roll5_goal_diff,
                avg(xg_scored - xg_conceded) OVER (PARTITION BY team ORDER BY match_date, fixture_id ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) as roll5_xg_diff,
                avg(goals_scored - xg_scored) OVER (PARTITION BY team ORDER BY match_date, fixture_id ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) as roll5_finishing_luck,
                avg(xg_conceded - goals_conceded) OVER (PARTITION BY team ORDER BY match_date, fixture_id ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING) as roll5_goalkeeping_luck
            FROM team_matches_with_rest
        ),
        home_side AS (
            SELECT * FROM team_rolling WHERE is_home = 1
        ),
        away_side AS (
            SELECT * FROM team_rolling WHERE is_home = 0
        )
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
            CASE 
                WHEN f.full_time_result = 'H' THEN 0 
                WHEN f.full_time_result = 'D' THEN 1 
                ELSE 2 
            END as target_outcome,
            f.market_p_home,
            f.market_p_draw,
            f.market_p_away,
            f.b365_home_odds,
            f.b365_draw_odds,
            f.b365_away_odds,
            -- Contextual features (Home side)
            coalesce(h.rest_days, 7) as home_rest_days,
            coalesce(h.is_post_europe, FALSE) as home_is_post_europe,
            coalesce(h.prev_comp, 'DOMESTIC') as home_prev_comp,
            coalesce(h.roll5_pts_per_game, 1.3) as home_roll5_pts,
            coalesce(h.roll5_goal_diff, 0.0) as home_roll5_gd,
            coalesce(h.roll5_xg_diff, 0.0) as home_roll5_xgd,
            coalesce(h.roll5_finishing_luck, 0.0) as home_roll5_finishing_luck,
            -- Contextual features (Away side)
            coalesce(a.rest_days, 7) as away_rest_days,
            coalesce(a.is_post_europe, FALSE) as away_is_post_europe,
            coalesce(a.prev_comp, 'DOMESTIC') as away_prev_comp,
            coalesce(a.roll5_pts_per_game, 1.3) as away_roll5_pts,
            coalesce(a.roll5_goal_diff, 0.0) as away_roll5_gd,
            coalesce(a.roll5_xg_diff, 0.0) as away_roll5_xgd,
            coalesce(a.roll5_finishing_luck, 0.0) as away_roll5_finishing_luck,
            -- Differential features
            coalesce(h.rest_days, 7) - coalesce(a.rest_days, 7) as rest_days_delta,
            coalesce(h.roll5_xg_diff, 0.0) - coalesce(a.roll5_xg_diff, 0.0) as xg_diff_delta,
            coalesce(h.roll5_pts_per_game, 1.3) - coalesce(a.roll5_pts_per_game, 1.3) as pts_delta,
            -- Strict chronological partition
            CASE 
                WHEN f.season_code IN ('2122', '2223', '2324') THEN 'train'
                WHEN f.season_code = '2425' THEN 'validation'
                ELSE 'test'
            END as split_group
        FROM silver.fixtures f
        LEFT JOIN home_side h ON f.fixture_id = h.fixture_id
        LEFT JOIN away_side a ON f.fixture_id = a.fixture_id
        WHERE f.home_goals IS NOT NULL;
    """)
    
    count = con.execute("SELECT count(*) FROM silver.match_features;").fetchone()[0]
    n_post_eu_home = con.execute("SELECT count(*) FROM silver.match_features WHERE home_is_post_europe = TRUE;").fetchone()[0]
    n_post_eu_away = con.execute("SELECT count(*) FROM silver.match_features WHERE away_is_post_europe = TRUE;").fetchone()[0]
    print(f"Successfully rebuilt silver.match_features with {count:,} records!")
    print(f"Matches flagged post-Europe: {n_post_eu_home} Home side, {n_post_eu_away} Away side.")
    con.close()

if __name__ == "__main__":
    build_features()

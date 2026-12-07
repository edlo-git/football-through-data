#!/usr/bin/env python3
"""
Silver Layer Transformation:
1. Standardizes dates, team names, and competition codes.
2. Strips bookmaker margin (overround/vig) to compute true consensus implied probabilities.
3. Partitions data into Training and Validation (out-of-sample) windows.
"""

import duckdb
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

def run_silver_transformations():
    print(f"Connecting to DuckDB at {DB_PATH}...")
    con = duckdb.connect(str(DB_PATH))
    
    con.execute("CREATE SCHEMA IF NOT EXISTS silver;")
    
    # Check optional delta tables (absent on brand-new DB bootstrap)
    has_tracker = con.execute("""
        SELECT count(*) FROM information_schema.tables
        WHERE table_schema = 'gold' AND table_name = 'prediction_tracker'
    """).fetchone()[0] > 0

    has_live_scores = con.execute("""
        SELECT count(*) FROM information_schema.tables
        WHERE table_schema = 'bronze' AND table_name = 'live_scores'
    """).fetchone()[0] > 0

    has_scheduled = con.execute("""
        SELECT count(*) FROM information_schema.tables
        WHERE table_schema = 'silver' AND table_name = 'scheduled_fixtures'
    """).fetchone()[0] > 0

    extra_ctes = []
    extra_unions = []

    if has_live_scores:
        sched_join = """
            LEFT JOIN (
                SELECT league_name, home_team, away_team,
                       b365_home_odds, b365_draw_odds, b365_away_odds
                FROM silver.scheduled_fixtures
                WHERE b365_home_odds > 1.0 AND b365_draw_odds > 1.0 AND b365_away_odds > 1.0
                QUALIFY ROW_NUMBER() OVER (PARTITION BY league_name, home_team, away_team ORDER BY match_date DESC) = 1
            ) s
              ON l.league_name = s.league_name
             AND l.home_team = s.home_team
             AND l.away_team = s.away_team
        """ if has_scheduled else ""

        odds_cols = """
            s.b365_home_odds,
            s.b365_draw_odds,
            s.b365_away_odds,
            CASE WHEN s.b365_home_odds > 1.0 THEN round((1.0 / s.b365_home_odds) / (1.0/s.b365_home_odds + 1.0/s.b365_draw_odds + 1.0/s.b365_away_odds), 4) ELSE NULL END as market_p_home,
            CASE WHEN s.b365_draw_odds > 1.0 THEN round((1.0 / s.b365_draw_odds) / (1.0/s.b365_home_odds + 1.0/s.b365_draw_odds + 1.0/s.b365_away_odds), 4) ELSE NULL END as market_p_draw,
            CASE WHEN s.b365_away_odds > 1.0 THEN round((1.0 / s.b365_away_odds) / (1.0/s.b365_home_odds + 1.0/s.b365_draw_odds + 1.0/s.b365_away_odds), 4) ELSE NULL END as market_p_away,
            CASE WHEN s.b365_home_odds > 1.0 THEN round((1.0/s.b365_home_odds + 1.0/s.b365_draw_odds + 1.0/s.b365_away_odds) - 1.0, 4) ELSE NULL END as bookmaker_vig
        """ if has_scheduled else """
            CAST(NULL AS DOUBLE) as b365_home_odds,
            CAST(NULL AS DOUBLE) as b365_draw_odds,
            CAST(NULL AS DOUBLE) as b365_away_odds,
            CAST(NULL AS DOUBLE) as market_p_home,
            CAST(NULL AS DOUBLE) as market_p_draw,
            CAST(NULL AS DOUBLE) as market_p_away,
            CAST(NULL AS DOUBLE) as bookmaker_vig
        """

        extra_ctes.append(f"""
        live_delta AS (
            SELECT
                md5(concat_ws('_', l.league_name, l.season_code, CAST(l.match_date AS VARCHAR), l.home_team, l.away_team)) as fixture_id,
                l.league_name,
                l.season_code,
                l.match_date,
                l.home_team,
                l.away_team,
                l.home_goals,
                l.away_goals,
                l.full_time_result,
                CAST(NULL AS DOUBLE) as home_xg,
                CAST(NULL AS DOUBLE) as away_xg,
                {odds_cols},
                'train' as split_group
            FROM bronze.live_scores l
            {sched_join}
            WHERE NOT EXISTS (
                SELECT 1 FROM from_bronze b
                WHERE b.league_name = l.league_name
                  AND b.season_code = l.season_code
                  AND b.home_team = l.home_team
                  AND b.away_team = l.away_team
            )
        )
        """)
        extra_unions.append("SELECT * FROM live_delta")

    if has_tracker:
        live_exclude = """
              AND NOT EXISTS (
                  SELECT 1 FROM live_delta ld
                  WHERE ld.league_name = t.league_name
                    AND ld.season_code = t.season_code
                    AND ld.home_team = t.home_team
                    AND ld.away_team = t.away_team
              )
        """ if has_live_scores else ""
        extra_ctes.append("""
        tracker_settled AS (
            SELECT 
                tracker_id as fixture_id,
                league_name,
                '2627' as season_code,
                TRY_CAST(match_date AS DATE) as match_date,
                home_team,
                away_team,
                actual_home_goals as home_goals,
                actual_away_goals as away_goals,
                actual_result as full_time_result,
                round(exp_goals_home, 2) as home_xg,
                round(exp_goals_away, 2) as away_xg,
                market_odds_h as b365_home_odds,
                market_odds_d as b365_draw_odds,
                market_odds_a as b365_away_odds,
                round(pred_p_home, 4) as market_p_home,
                round(pred_p_draw, 4) as market_p_draw,
                round(pred_p_away, 4) as market_p_away,
                round(coalesce((1.0/NULLIF(market_odds_h, 0) + 1.0/NULLIF(market_odds_d, 0) + 1.0/NULLIF(market_odds_a, 0)) - 1.0, 0.05), 4) as bookmaker_vig,
                'train' as split_group
            FROM gold.prediction_tracker
            WHERE status = 'SETTLED'
              AND actual_home_goals IS NOT NULL
        )
        """)
        extra_unions.append(f"""
        SELECT t.* FROM tracker_settled t
        WHERE NOT EXISTS (
            SELECT 1 FROM from_bronze b
            WHERE b.league_name = t.league_name
              AND b.match_date = t.match_date
              AND b.home_team = t.home_team
              AND b.away_team = t.away_team
        )
        {live_exclude}
        """)

    cte_block = (",\n" + ",\n".join(extra_ctes)) if extra_ctes else ""
    union_block = "\n        UNION ALL\n        ".join(["SELECT * FROM from_bronze"] + extra_unions)
    tracker_union_sql = f"{cte_block}\n        {union_block};"

    # Silver clean fixtures table
    print("Building silver.fixtures table...")
    con.execute(f"""
        CREATE OR REPLACE TABLE silver.fixtures AS
        WITH raw_parsed AS (
            SELECT 
                md5(concat_ws('_', league_name, season_code, coalesce(Date, ''), HomeTeam, AwayTeam)) as fixture_id,
                league_name,
                season_code,
                -- Standardize date formats (football-data sometimes uses DD/MM/YYYY or YYYY-MM-DD)
                TRY_CAST(Date AS DATE) as match_date,
                trim(HomeTeam) as home_team,
                trim(AwayTeam) as away_team,
                CAST(FTHG AS INTEGER) as home_goals,
                CAST(FTAG AS INTEGER) as away_goals,
                FTR as full_time_result, -- 'H', 'D', 'A'
                TRY_CAST(HxG AS DOUBLE) as home_xg,
                TRY_CAST(AxG AS DOUBLE) as away_xg,
                -- Bookmaker odds (Bet365 standard, fallback to Bet365 closing if available)
                coalesce(TRY_CAST(B365H AS DOUBLE), TRY_CAST(B365CH AS DOUBLE)) as b365_home_odds,
                coalesce(TRY_CAST(B365D AS DOUBLE), TRY_CAST(B365CD AS DOUBLE)) as b365_draw_odds,
                coalesce(TRY_CAST(B365A AS DOUBLE), TRY_CAST(B365CA AS DOUBLE)) as b365_away_odds
            FROM bronze.fixtures
            WHERE HomeTeam IS NOT NULL 
              AND AwayTeam IS NOT NULL
              AND FTHG IS NOT NULL
        ),
        with_vig_removal AS (
            SELECT 
                *,
                -- Raw inverse odds
                1.0 / b365_home_odds as raw_p_home,
                1.0 / b365_draw_odds as raw_p_draw,
                1.0 / b365_away_odds as raw_p_away,
                -- Bookmaker overround (margin)
                (1.0 / b365_home_odds + 1.0 / b365_draw_odds + 1.0 / b365_away_odds) as total_margin
            FROM raw_parsed
            WHERE b365_home_odds > 1.0 
              AND b365_draw_odds > 1.0 
        ),
        from_bronze AS (
            SELECT 
                fixture_id,
                league_name,
                season_code,
                match_date,
                home_team,
                away_team,
                home_goals,
                away_goals,
                full_time_result,
                home_xg,
                away_xg,
                b365_home_odds,
                b365_draw_odds,
                b365_away_odds,
                round(raw_p_home / total_margin, 4) as market_p_home,
                round(raw_p_draw / total_margin, 4) as market_p_draw,
                round(raw_p_away / total_margin, 4) as market_p_away,
                round(total_margin - 1.0, 4) as bookmaker_vig,
                CASE 
                    WHEN season_code = '2425' THEN 'test'
                    ELSE 'train'
                END as split_group
            FROM with_vig_removal
        ){tracker_union_sql}
    """)
    
    count = con.execute("SELECT count(*) FROM silver.fixtures;").fetchone()[0]
    print(f"Successfully created silver.fixtures with {count} clean records.")
    
    # Data quality check: ensure normalized probabilities sum to ~1.0
    sum_check = con.execute("""
        SELECT 
            min(market_p_home + market_p_draw + market_p_away) as min_prob_sum,
            max(market_p_home + market_p_draw + market_p_away) as max_prob_sum,
            avg(bookmaker_vig) * 100 as avg_vig_pct
        FROM silver.fixtures
        WHERE market_p_home IS NOT NULL;
    """).fetchone()
    
    print("\n--- Data Quality & Invariant Verification ---")
    print(f"Probability sum range: {sum_check[0]:.4f} to {sum_check[1]:.4f} (expected: ~1.0000)")
    print(f"Average Bookmaker Vig: {sum_check[2]:.2f}%")
    
    # Breakdown by train/test split
    split_summary = con.execute("""
        SELECT league_name, split_group, count(*) as matches,
               min(match_date) as start_date, max(match_date) as end_date
        FROM silver.fixtures
        GROUP BY 1, 2
        ORDER BY 1, 2;
    """).fetchall()
    
    print("\n--- Split Summary ---")
    for row in split_summary:
        print(f"  {row[0]:<15} | Split: {row[1]:<5} | Matches: {row[2]:<4} | Dates: {row[3]} to {row[4]}")
        
    con.close()

if __name__ == "__main__":
    run_silver_transformations()

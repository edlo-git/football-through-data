#!/usr/bin/env python3
"""
Benchmark comparison script:
1. Compares Bayesian Power Rankings vs. Actual League Table Standings.
2. Compares Bayesian Predicted Match Probabilities vs. Closing Bookmaker Odds.
3. Computes Expected Points (xPts) and Model EV Edge.
"""

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import poisson
from models.bayesian_time_decay import load_all_fixtures, fit_time_decayed_model, extract_current_ratings
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

def simulate_fixture(mu, home_adv, att_h, def_a, att_a, def_h, max_goals=10):
    log_lh = mu + home_adv + att_h + def_a
    log_la = mu + att_a + def_h
    lh = np.exp(log_lh)
    la = np.exp(log_la)
    
    goals = np.arange(max_goals + 1)
    p_h = poisson.pmf(goals, lh)
    p_a = poisson.pmf(goals, la)
    joint = np.outer(p_h, p_a)
    
    prob_h = np.sum(np.tril(joint, -1))
    prob_d = np.sum(np.diag(joint))
    prob_a = np.sum(np.triu(joint, 1))
    tot = prob_h + prob_d + prob_a
    return prob_h / tot, prob_d / tot, prob_a / tot

def compare_model_vs_table_and_odds(league="premier_league", season="2526"):
    con = duckdb.connect(str(DB_PATH))
    
    # 1. Fetch Actual Standings
    actual_table = con.execute(f"""
        WITH match_points AS (
            SELECT 
                home_team as team,
                CASE WHEN full_time_result = 'H' THEN 3 WHEN full_time_result = 'D' THEN 1 ELSE 0 END as pts,
                home_goals as gf, away_goals as ga
            FROM silver.fixtures
            WHERE league_name = '{league}' AND season_code = '{season}' AND home_goals IS NOT NULL
            UNION ALL
            SELECT 
                away_team as team,
                CASE WHEN full_time_result = 'A' THEN 3 WHEN full_time_result = 'D' THEN 1 ELSE 0 END as pts,
                away_goals as gf, home_goals as ga
            FROM silver.fixtures
            WHERE league_name = '{league}' AND season_code = '{season}' AND home_goals IS NOT NULL
        )
        SELECT 
            team,
            count(*) as played,
            sum(pts) as actual_points,
            sum(gf) - sum(ga) as actual_gd
        FROM match_points
        GROUP BY team
        ORDER BY actual_points DESC, actual_gd DESC;
    """).df()
    actual_table["actual_rank"] = np.arange(1, len(actual_table) + 1)
    
    # 2. Fit Time-Decayed Model
    df_all = load_all_fixtures(league)
    trace, teams, team_to_idx = fit_time_decayed_model(df_all, half_life_days=365.0)
    ratings = extract_current_ratings(trace, teams)
    ratings["model_rank"] = np.arange(1, len(ratings) + 1)
    
    # Join Model Rank vs Actual Rank
    comparison = pd.merge(ratings, actual_table, on="team", how="inner")
    comparison["rank_delta"] = comparison["model_rank"] - comparison["actual_rank"]
    
    print(f"\n=========================================================================================")
    print(f"      [{league.upper()}] BAYESIAN MODEL RANKINGS VS ACTUAL TABLE STANDINGS               ")
    print(f"=========================================================================================")
    cols = ["team", "model_rank", "actual_rank", "rank_delta", "net_power", "attack_power", "defense_solidity", "actual_points", "actual_gd"]
    print(comparison[cols].head(12).to_string(index=False))
    print("\n* rank_delta: Negative means model rates them HIGHER than table position (underperforming on points/bad luck).")
    print("              Positive means model rates them LOWER than table position (overperforming on points/good luck).")

    # 3. Compare to Closing Odds for Season 25/26
    mu_val = float(trace.posterior["mu"].mean())
    home_adv_val = float(trace.posterior["home_advantage"].mean())
    att_means = trace.posterior["att"].values.reshape(-1, len(teams)).mean(axis=0)
    def_means = trace.posterior["defense"].values.reshape(-1, len(teams)).mean(axis=0)

    fixtures_2526 = con.execute(f"""
        SELECT 
            match_date, home_team, away_team,
            concat(home_goals, '-', away_goals) as score,
            full_time_result as res,
            b365_home_odds, b365_draw_odds, b365_away_odds,
            market_p_home, market_p_draw, market_p_away
        FROM silver.fixtures
        WHERE league_name = '{league}' AND season_code = '{season}'
          AND home_goals IS NOT NULL
        ORDER BY match_date DESC
        LIMIT 10;
    """).df()
    
    match_evals = []
    for _, row in fixtures_2526.iterrows():
        if row["home_team"] in team_to_idx and row["away_team"] in team_to_idx:
            h_i = team_to_idx[row["home_team"]]
            a_i = team_to_idx[row["away_team"]]
            
            p_h, p_d, p_a = simulate_fixture(
                mu_val, home_adv_val,
                att_means[h_i], def_means[a_i],
                att_means[a_i], def_means[h_i]
            )
            
            edge_h = p_h - row["market_p_home"]
            edge_a = p_a - row["market_p_away"]
            
            match_evals.append({
                "date": str(row["match_date"]),
                "matchup": f"{row['home_team']} vs {row['away_team']}",
                "score": row["score"],
                "model_pH": round(p_h, 3),
                "mkt_pH": row["market_p_home"],
                "edge_H": round(edge_h, 3),
                "model_pA": round(p_a, 3),
                "mkt_pA": row["market_p_away"],
                "edge_A": round(edge_a, 3),
                "b365_H": row["b365_home_odds"],
                "b365_A": row["b365_away_odds"]
            })
            
    df_evals = pd.DataFrame(match_evals)
    print(f"\n=========================================================================================")
    print(f"      [{league.upper()}] RECENT MATCHES: BAYESIAN PROBABILITIES VS CLOSING BET365 ODDS    ")
    print(f"=========================================================================================")
    print(df_evals.to_string(index=False))

    con.close()

if __name__ == "__main__":
    compare_model_vs_table_and_odds("premier_league", "2526")

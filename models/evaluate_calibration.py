#!/usr/bin/env python3
"""
Simulate out-of-sample matches using posterior draws,
compare predicted probabilities with closing market lines,
and compute calibration metrics (Brier Score, Log-loss, EV edge).
"""

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import poisson
from models.bayesian_dixon_coles import fit_bayesian_model, load_data, extract_team_ratings
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

def simulate_match_probabilities(lambda_home_samples, lambda_away_samples, max_goals=10):
    """
    Given MCMC posterior samples of lambda_home and lambda_away,
    simulate scoreline distributions and integrate to find P(Home), P(Draw), P(Away).
    """
    n_samples = len(lambda_home_samples)
    
    # 2D grid of goals (0 to max_goals)
    goals = np.arange(max_goals + 1)
    
    # Probabilities for each sample
    # Shape: (n_samples, max_goals + 1)
    p_h_grid = np.array([poisson.pmf(goals, lh) for lh in lambda_home_samples])
    p_a_grid = np.array([poisson.pmf(goals, la) for la in lambda_away_samples])
    
    # Joint scoreline matrix averaged across all posterior samples
    # P(H=i, A=j)
    joint_scores = np.zeros((max_goals + 1, max_goals + 1))
    for s in range(n_samples):
        joint_scores += np.outer(p_h_grid[s], p_a_grid[s])
    joint_scores /= n_samples
    
    # Sum probabilities
    p_home = np.sum(np.tril(joint_scores, -1))
    p_draw = np.sum(np.diag(joint_scores))
    p_away = np.sum(np.triu(joint_scores, 1))
    
    # Normalize to 1.0
    total = p_home + p_draw + p_away
    return p_home / total, p_draw / total, p_away / total

def evaluate_test_set(trace, teams, team_to_idx, df_test):
    print(f"\nEvaluating Bayesian Model on {len(df_test)} Out-of-Sample Test Matches (Season 24/25)...")
    
    # Posterior parameter arrays
    mu_samples = trace.posterior["mu"].values.flatten()
    home_adv_samples = trace.posterior["home_advantage"].values.flatten()
    att_samples = trace.posterior["att"].values.reshape(-1, len(teams))
    def_samples = trace.posterior["defense"].values.reshape(-1, len(teams))
    
    # Filter test matches to teams we have trained priors for
    valid_mask = df_test["home_team"].isin(teams) & df_test["away_team"].isin(teams)
    df_eval = df_test[valid_mask].copy()
    
    results = []
    
    for _, row in df_eval.iterrows():
        h_idx = team_to_idx[row["home_team"]]
        a_idx = team_to_idx[row["away_team"]]
        
        # Sample lambdas
        log_lh = mu_samples + home_adv_samples + att_samples[:, h_idx] + def_samples[:, a_idx]
        log_la = mu_samples + att_samples[:, a_idx] + def_samples[:, h_idx]
        
        lh = np.exp(log_lh)
        la = np.exp(log_la)
        
        pred_h, pred_d, pred_a = simulate_match_probabilities(lh, la)
        
        actual_h = 1 if row["full_time_result"] == "H" else 0
        actual_d = 1 if row["full_time_result"] == "D" else 0
        actual_a = 1 if row["full_time_result"] == "A" else 0
        
        results.append({
            "fixture_id": row["fixture_id"],
            "date": row["match_date"],
            "home_team": row["home_team"],
            "away_team": row["away_team"],
            "score": f"{row['home_goals']}-{row['away_goals']}",
            "actual_res": row["full_time_result"],
            "model_p_h": round(pred_h, 4),
            "model_p_d": round(pred_d, 4),
            "model_p_a": round(pred_a, 4),
            "mkt_p_h": row["market_p_home"],
            "mkt_p_d": row["market_p_draw"],
            "mkt_p_a": row["market_p_away"],
            "edge_h": round(pred_h - row["market_p_home"], 4),
            "edge_a": round(pred_a - row["market_p_away"], 4),
            # Brier Score components: sum of squared differences
            "model_brier": (pred_h - actual_h)**2 + (pred_d - actual_d)**2 + (pred_a - actual_a)**2,
            "market_brier": (row["market_p_home"] - actual_h)**2 + (row["market_p_draw"] - actual_d)**2 + (row["market_p_away"] - actual_a)**2
        })
        
    df_results = pd.DataFrame(results)
    
    # Store into DuckDB gold layer
    con = duckdb.connect(str(DB_PATH))
    con.execute("CREATE SCHEMA IF NOT EXISTS gold;")
    con.execute("CREATE OR REPLACE TABLE gold.match_predictions AS SELECT * FROM df_results;")
    con.close()
    
    # Benchmark metrics
    model_brier_avg = df_results["model_brier"].mean()
    market_brier_avg = df_results["market_brier"].mean()
    
    print("\n=================================================================")
    print("           MODEL VS CLOSING MARKET CALIBRATION BENCHMARK         ")
    print("=================================================================")
    print(f"Total Matches Evaluated: {len(df_results)}")
    print(f"Bayesian Model Multi-class Brier Score: {model_brier_avg:.4f}")
    print(f"Consensus Market (Bet365) Brier Score: {market_brier_avg:.4f}")
    print(f"(Lower Brier Score indicates superior probabilistic accuracy)")
    
    # Show sample where model had largest divergence from market
    print("\n--- Top Matches Where Model Identified Positive Edge on Home ---")
    top_home_edge = df_results.sort_values("edge_h", ascending=False).head(5)
    cols = ["date", "home_team", "away_team", "score", "model_p_h", "mkt_p_h", "edge_h", "actual_res"]
    print(top_home_edge[cols].to_string(index=False))

if __name__ == "__main__":
    df = load_data("eredivisie")
    df_train = df[df["split_group"] == "train"].copy()
    df_test = df[df["split_group"] == "test"].copy()
    
    trace, teams, team_to_idx = fit_bayesian_model(df_train, league="eredivisie")
    evaluate_test_set(trace, teams, team_to_idx, df_test)

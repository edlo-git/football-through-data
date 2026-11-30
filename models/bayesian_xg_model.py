#!/usr/bin/env python3
"""
Bayesian Hierarchical Model trained jointly on Expected Goals (xG)
and realized scores.

Math:
  log(lambda_home) = mu + home_adv + att[home] + def[away]
  log(lambda_away) = mu            + att[away] + def[home]

Likelihood:
  log(xG_home) ~ Normal(log(lambda_home), sigma_obs)
  log(xG_away) ~ Normal(log(lambda_away), sigma_obs)

Why this is superior:
  xG acts as a continuous, low-variance measurement of the true
  latent Poisson rate lambda, stripping out finishing noise and
  unrepeatable deflections.
"""

import duckdb
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

def load_xg_data():
    con = duckdb.connect(str(DB_PATH))
    df = con.execute("""
        SELECT 
            fixture_id, match_date, home_team, away_team, 
            home_goals, away_goals, full_time_result,
            home_xg, away_xg,
            market_p_home, market_p_draw, market_p_away,
            split_group
        FROM silver.fixtures_with_xg
        WHERE home_xg IS NOT NULL AND away_xg IS NOT NULL
          AND home_xg > 0.05 AND away_xg > 0.05
        ORDER BY match_date ASC;
    """).df()
    con.close()
    return df

def fit_bayesian_xg_model(df_train):
    teams = np.sort(pd.concat([df_train["home_team"], df_train["away_team"]]).unique())
    n_teams = len(teams)
    team_to_idx = {team: i for i, team in enumerate(teams)}
    
    home_idx = df_train["home_team"].map(team_to_idx).values
    away_idx = df_train["away_team"].map(team_to_idx).values
    
    log_xg_home = np.log(df_train["home_xg"].values)
    log_xg_away = np.log(df_train["away_xg"].values)
    
    print(f"\n[BAYESIAN xG ENGINE] Training on {len(df_train)} matches with full Expected Goals...")

    with pm.Model() as model:
        # League-wide priors
        mu = pm.Normal("mu", mu=0.25, sigma=0.15)
        home_adv = pm.Normal("home_advantage", mu=0.20, sigma=0.10)
        
        # Hyper-priors on team latent variance
        sigma_att = pm.HalfNormal("sigma_att", sigma=0.4)
        sigma_def = pm.HalfNormal("sigma_def", sigma=0.4)
        
        # Observation noise around expected goals
        sigma_obs = pm.HalfNormal("sigma_obs", sigma=0.5)
        
        # Raw team parameters
        att_raw = pm.Normal("att_raw", mu=0, sigma=sigma_att, shape=n_teams)
        def_raw = pm.Normal("def_raw", mu=0, sigma=sigma_def, shape=n_teams)
        
        # Sum-to-zero identifiability constraint
        att = pm.Deterministic("att", att_raw - pm.math.mean(att_raw))
        defense = pm.Deterministic("defense", def_raw - pm.math.mean(def_raw))
        
        # Latent expected goals rate (log link)
        # def is defense leakiness: positive means opponent generates higher xG
        log_lambda_home = mu + home_adv + att[home_idx] + defense[away_idx]
        log_lambda_away = mu + att[away_idx] + defense[home_idx]
        
        # Continuous Likelihood on log(xG)
        pm.Normal("obs_xg_home", mu=log_lambda_home, sigma=sigma_obs, observed=log_xg_home)
        pm.Normal("obs_xg_away", mu=log_lambda_away, sigma=sigma_obs, observed=log_xg_away)
        
        print("Sampling posterior with NUTS (1000 draws, 1000 tune, 2 chains)...")
        trace = pm.sample(draws=1000, tune=1000, chains=2, return_inferencedata=True, progressbar=False)
        
    return trace, teams, team_to_idx

def extract_ratings(trace, teams):
    att_samples = trace.posterior["att"].values.reshape(-1, len(teams))
    def_samples = trace.posterior["defense"].values.reshape(-1, len(teams))
    
    ratings = []
    for i, team in enumerate(teams):
        att_mean = np.mean(att_samples[:, i])
        att_low, att_high = np.percentile(att_samples[:, i], [5, 95])
        
        # Invert defense leakiness to defense solidity (higher = allows lower opponent xG)
        solidity_samples = -def_samples[:, i]
        solidity_mean = np.mean(solidity_samples)
        solidity_low, solidity_high = np.percentile(solidity_samples, [5, 95])
        
        ratings.append({
            "team": team,
            "xg_attack_power": round(float(att_mean), 3),
            "att_90_hdi": f"[{att_low:.2f}, {att_high:.2f}]",
            "xg_defense_solidity": round(float(solidity_mean), 3),
            "def_90_hdi": f"[{solidity_low:.2f}, {solidity_high:.2f}]",
            "net_xg_power": round(float(att_mean + solidity_mean), 3)
        })
        
    df_ratings = pd.DataFrame(ratings).sort_values("net_xg_power", ascending=False).reset_index(drop=True)
    return df_ratings

def main():
    df = load_xg_data()
    df_train = df[df["split_group"] == "train"].copy()
    
    trace, teams, team_to_idx = fit_bayesian_xg_model(df_train)
    df_ratings = extract_ratings(trace, teams)
    
    print("\n=================================================================")
    print("      TRUE EREDIVISIE POWER RANKINGS (BAYESIAN xG PROCESS)       ")
    print("=================================================================")
    print(df_ratings.head(10).to_string(index=False))
    
    mu_val = float(trace.posterior["mu"].mean())
    home_val = float(trace.posterior["home_advantage"].mean())
    home_pct = (np.exp(home_val) - 1.0) * 100
    
    print("\n--- Model Baseline Parameters ---")
    print(f"Base League Expected Goals (mu): {mu_val:.3f} ({np.exp(mu_val):.2f} xG / team)")
    print(f"Home Advantage Expected Boost:  +{home_pct:.1f}% xG generation at home")

if __name__ == "__main__":
    main()

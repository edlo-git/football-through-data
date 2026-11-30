#!/usr/bin/env python3
"""
Bayesian Hierarchical Goal Expectation Model (Dixon-Coles style)
using PyMC.

Formulation:
  y_home ~ Poisson(lambda_home)
  y_away ~ Poisson(lambda_away)

  log(lambda_home) = baseline + home_advantage + att[home] - def[away]
  log(lambda_away) = baseline + att[away] - def[home]

Identifiability:
  Centered around zero with sum-to-zero / zero-mean prior.
"""

import duckdb
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

def load_data(league="eredivisie"):
    con = duckdb.connect(str(DB_PATH))
    df = con.execute(f"""
        SELECT 
            fixture_id, match_date, home_team, away_team, 
            home_goals, away_goals, full_time_result,
            market_p_home, market_p_draw, market_p_away,
            split_group
        FROM silver.fixtures
        WHERE league_name = '{league}'
        ORDER BY match_date ASC;
    """).df()
    con.close()
    return df

def fit_bayesian_model(df_train, league="eredivisie"):
    # 1. Unique team index mapping
    teams = np.sort(pd.concat([df_train["home_team"], df_train["away_team"]]).unique())
    n_teams = len(teams)
    team_to_idx = {team: i for i, team in enumerate(teams)}
    
    home_idx = df_train["home_team"].map(team_to_idx).values
    away_idx = df_train["away_team"].map(team_to_idx).values
    
    home_goals = df_train["home_goals"].values
    away_goals = df_train["away_goals"].values
    
    print(f"\n[{league.upper()}] Fitting Bayesian Model for {n_teams} teams across {len(df_train)} training matches...")

    # 2. PyMC Model
    with pm.Model() as model:
        # League-wide priors
        # Baseline log-goals (typical match has ~2.8 goals total -> ~1.4 per side -> log(1.4) ≈ 0.33)
        mu = pm.Normal("mu", mu=0.3, sigma=0.2)
        # Home advantage parameter (~0.25 on log scale corresponds to exp(0.25) ≈ +28% scoring boost)
        home_adv = pm.Normal("home_advantage", mu=0.25, sigma=0.15)
        
        # Hyper-priors for team variance
        sigma_att = pm.HalfNormal("sigma_att", sigma=0.5)
        sigma_def = pm.HalfNormal("sigma_def", sigma=0.5)
        
        # Raw team parameters
        att_raw = pm.Normal("att_raw", mu=0, sigma=sigma_att, shape=n_teams)
        def_raw = pm.Normal("def_raw", mu=0, sigma=sigma_def, shape=n_teams)
        
        # Sum-to-zero identifiability constraint
        att = pm.Deterministic("att", att_raw - pm.math.mean(att_raw))
        defense = pm.Deterministic("defense", def_raw - pm.math.mean(def_raw))
        
        # Expected goals rates (log-link)
        # When defense is high, the opponent scores more goals (def is defense frailty / leakiness)
        log_lambda_home = mu + home_adv + att[home_idx] + defense[away_idx]
        log_lambda_away = mu + att[away_idx] + defense[home_idx]
        
        lambda_home = pm.math.exp(log_lambda_home)
        lambda_away = pm.math.exp(log_lambda_away)
        
        # Poisson Likelihood for observed scores
        pm.Poisson("home_goals_obs", mu=lambda_home, observed=home_goals)
        pm.Poisson("away_goals_obs", mu=lambda_away, observed=away_goals)
        
        # MCMC Sampling with NUTS
        print("Starting MCMC NUTS sampling (1000 draws, 1000 tune, 2 chains)...")
        trace = pm.sample(draws=1000, tune=1000, chains=2, return_inferencedata=True, progressbar=False)
        
    return trace, teams, team_to_idx

def extract_team_ratings(trace, teams):
    # Extract posterior means and 90% HDI
    att_samples = trace.posterior["att"].values.reshape(-1, len(teams))
    def_samples = trace.posterior["defense"].values.reshape(-1, len(teams))
    
    ratings = []
    for i, team in enumerate(teams):
        att_mean = np.mean(att_samples[:, i])
        att_low, att_high = np.percentile(att_samples[:, i], [5, 95])
        
        # def_samples represents defense leakiness (higher = concedes more).
        # We invert it (-def_samples) so higher defense_solidity = tighter defense.
        solidity_samples = -def_samples[:, i]
        solidity_mean = np.mean(solidity_samples)
        solidity_low, solidity_high = np.percentile(solidity_samples, [5, 95])
        
        ratings.append({
            "team": team,
            "attack_rating": round(float(att_mean), 3),
            "attack_hdi_low": round(float(att_low), 3),
            "attack_hdi_high": round(float(att_high), 3),
            "defense_solidity": round(float(solidity_mean), 3),
            "defense_hdi_low": round(float(solidity_low), 3),
            "defense_hdi_high": round(float(solidity_high), 3),
            "net_power": round(float(att_mean + solidity_mean), 3)
        })
        
    df_ratings = pd.DataFrame(ratings).sort_values("net_power", ascending=False).reset_index(drop=True)
    return df_ratings

def main():
    league = "eredivisie"
    df = load_data(league)
    df_train = df[df["split_group"] == "train"].copy()
    
    trace, teams, team_to_idx = fit_bayesian_model(df_train, league=league)
    df_ratings = extract_team_ratings(trace, teams)
    
    print("\n=================================================================")
    print(f"       TOP 10 EREDIVISIE TEAMS BY BAYESIAN NET POWER RATING      ")
    print("=================================================================")
    print(df_ratings.head(10).to_string(index=False))
    
    # Check baseline parameters
    mu_mean = float(trace.posterior["mu"].mean())
    home_adv_mean = float(trace.posterior["home_advantage"].mean())
    home_boost_pct = (np.exp(home_adv_mean) - 1.0) * 100
    
    print("\n--- Model Baseline Parameters ---")
    print(f"Global Base Scoring Rate (mu): {mu_mean:.3f} (approx {np.exp(mu_mean):.2f} base goals/team)")
    print(f"Home Field Advantage:          {home_adv_mean:.3f} (+{home_boost_pct:.1f}% expected goal multiplier for home side)")

if __name__ == "__main__":
    main()

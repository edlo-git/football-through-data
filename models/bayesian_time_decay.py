#!/usr/bin/env python3
"""
Time-Decayed Bayesian Hierarchical Model (Dixon-Coles Formulation)
Math:
  Weight for match k at time t_k relative to current date T:
    w_k = exp(-xi * (T - t_k) / 365.25)
  
  Where xi is the half-life decay parameter.
  A half-life of 1.5 years means matches from 18 months ago have 50% weight,
  and matches from 3 years ago have only 25% weight.
"""

import duckdb
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

def load_all_fixtures(league="premier_league"):
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute(f"""
        SELECT 
            fixture_id, match_date, home_team, away_team, 
            home_goals, away_goals, full_time_result,
            market_p_home, market_p_draw, market_p_away,
            season_code
        FROM silver.fixtures
        WHERE league_name = '{league}'
          AND home_goals IS NOT NULL
        ORDER BY match_date ASC;
    """).df()
    con.close()
    return df

def fit_time_decayed_model(df, half_life_days=365.0):
    # 1. Compute time weights
    max_date = df["match_date"].max()
    df["days_ago"] = (max_date - df["match_date"]).dt.days
    
    # Exponential decay constant: xi = ln(2) / half_life
    xi = np.log(2.0) / half_life_days
    df["weight"] = np.exp(-xi * df["days_ago"])
    
    teams = np.sort(pd.concat([df["home_team"], df["away_team"]]).unique())
    n_teams = len(teams)
    team_to_idx = {team: i for i, team in enumerate(teams)}
    
    home_idx = df["home_team"].map(team_to_idx).values
    away_idx = df["away_team"].map(team_to_idx).values
    
    home_goals = df["home_goals"].values
    away_goals = df["away_goals"].values
    weights = df["weight"].values
    
    print(f"\nFitting Time-Decayed Bayesian Model ({len(df)} matches, half-life={half_life_days:.0f} days)...")
    print(f"Oldest match weight: {weights.min():.3f} | Most recent match weight: {weights.max():.3f}")

    with pm.Model() as model:
        # Priors
        mu = pm.Normal("mu", mu=0.25, sigma=0.15)
        home_adv = pm.Normal("home_advantage", mu=0.22, sigma=0.10)
        
        sigma_att = pm.HalfNormal("sigma_att", sigma=0.4)
        sigma_def = pm.HalfNormal("sigma_def", sigma=0.4)
        
        att_raw = pm.Normal("att_raw", mu=0, sigma=sigma_att, shape=n_teams)
        def_raw = pm.Normal("def_raw", mu=0, sigma=sigma_def, shape=n_teams)
        
        # Sum-to-zero identifiability
        att = pm.Deterministic("att", att_raw - pm.math.mean(att_raw))
        defense = pm.Deterministic("defense", def_raw - pm.math.mean(def_raw))
        
        log_lambda_home = mu + home_adv + att[home_idx] + defense[away_idx]
        log_lambda_away = mu + att[away_idx] + defense[home_idx]
        
        lambda_h = pm.math.exp(log_lambda_home)
        lambda_a = pm.math.exp(log_lambda_away)
        
        # Weighted log-likelihood formulation
        # log L_w = w * log(Poisson(y | lambda))
        # In PyMC: Potential(weights * logp)
        home_logp = pm.logp(pm.Poisson.dist(mu=lambda_h), home_goals)
        away_logp = pm.logp(pm.Poisson.dist(mu=lambda_a), away_goals)
        
        pm.Potential("weighted_home_logp", weights * home_logp)
        pm.Potential("weighted_away_logp", weights * away_logp)
        
        print("Sampling posterior with NUTS (1000 draws, 1000 tune, 2 chains)...")
        trace = pm.sample(draws=1000, tune=1000, chains=2, return_inferencedata=True, progressbar=False)
        
    return trace, teams, team_to_idx

def extract_current_ratings(trace, teams):
    att_samples = trace.posterior["att"].values.reshape(-1, len(teams))
    def_samples = trace.posterior["defense"].values.reshape(-1, len(teams))
    
    ratings = []
    for i, team in enumerate(teams):
        att_mean = np.mean(att_samples[:, i])
        att_low, att_high = np.percentile(att_samples[:, i], [5, 95])
        
        solidity_samples = -def_samples[:, i]
        solidity_mean = np.mean(solidity_samples)
        solidity_low, solidity_high = np.percentile(solidity_samples, [5, 95])
        
        ratings.append({
            "team": team,
            "attack_power": round(float(att_mean), 3),
            "defense_solidity": round(float(solidity_mean), 3),
            "net_power": round(float(att_mean + solidity_mean), 3),
            "att_hdi": f"[{att_low:.2f}, {att_high:.2f}]",
            "def_hdi": f"[{solidity_low:.2f}, {solidity_high:.2f}]"
        })
        
    return pd.DataFrame(ratings).sort_values("net_power", ascending=False).reset_index(drop=True)


def save_team_ratings(league_name, trace, teams, db_path=DB_PATH):
    """Persists posterior mean team ratings and league intercepts to gold.team_ratings."""
    mu = float(np.mean(trace.posterior["mu"].values))
    home_adv = float(np.mean(trace.posterior["home_advantage"].values))
    att_samples = trace.posterior["att"].values.reshape(-1, len(teams))
    def_samples = trace.posterior["defense"].values.reshape(-1, len(teams))

    records = []
    for i, team in enumerate(teams):
        att_mean = float(np.mean(att_samples[:, i]))
        def_mean = float(np.mean(def_samples[:, i]))
        att_low, att_high = np.percentile(att_samples[:, i], [5, 95])
        sol_low, sol_high = np.percentile(-def_samples[:, i], [5, 95])
        records.append((
            league_name,
            str(team),
            mu,
            home_adv,
            round(att_mean, 4),
            round(def_mean, 4),
            round(-def_mean, 4),
            round(att_mean - def_mean, 4),
            f"[{att_low:.2f}, {att_high:.2f}]",
            f"[{sol_low:.2f}, {sol_high:.2f}]",
        ))

    con = duckdb.connect(str(db_path))
    con.execute("CREATE SCHEMA IF NOT EXISTS gold;")
    con.execute("""
        CREATE TABLE IF NOT EXISTS gold.team_ratings (
            league_name VARCHAR,
            team VARCHAR,
            mu DOUBLE,
            home_adv DOUBLE,
            attack_power DOUBLE,
            defense_frailty DOUBLE,
            defense_solidity DOUBLE,
            net_power DOUBLE,
            att_hdi VARCHAR,
            def_hdi VARCHAR,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (league_name, team)
        );
    """)
    con.execute("DELETE FROM gold.team_ratings WHERE league_name = ?;", [league_name])
    con.executemany("""
        INSERT INTO gold.team_ratings (
            league_name, team, mu, home_adv,
            attack_power, defense_frailty, defense_solidity, net_power,
            att_hdi, def_hdi
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
    """, records)
    con.close()
    print(f"[✓] Saved {len(records)} pre-computed team ratings for {league_name} to gold.team_ratings")


def fit_and_save_team_ratings(league_name="premier_league", half_life_days=365.0):
    """Fits time-decayed model and persists ratings to gold.team_ratings."""
    df = load_all_fixtures(league_name)
    trace, teams, _ = fit_time_decayed_model(df, half_life_days=half_life_days)
    save_team_ratings(league_name, trace, teams)
    return extract_current_ratings(trace, teams)

if __name__ == "__main__":
    for league in ["premier_league", "eredivisie"]:
        df = load_all_fixtures(league)
        trace, teams, team_to_idx = fit_time_decayed_model(df, half_life_days=365.0)
        df_ratings = extract_current_ratings(trace, teams)
        
        print(f"\n=================================================================")
        print(f"   TIME-DECAYED POWER RANKINGS: {league.upper()} (LIVE CURRENT FORM)   ")
        print(f"=================================================================")
        print(df_ratings.head(10).to_string(index=False))

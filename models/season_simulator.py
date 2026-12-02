#!/usr/bin/env python3
"""
Monte Carlo Season Simulator (Champions League & Title Race Predictor).

How it works:
1. Loads the actual table standings and points banked so far in season 26/27.
2. Identifies all remaining unplayed fixtures (e.g. 330 games in EPL, 243 in Eredivisie).
3. Uses our time-decayed Bayesian posterior distributions (Attack, Defense, Home Advantage).
4. Simulates the rest of the season 5,000 times:
   - For every simulation, draws goals for each remaining match.
   - Computes the final table, final points, and final standings.
5. Calculates the exact empirical probabilities:
   - Champion % (Rank 1)
   - Champions League Qualification % (Top 4 for EPL, Top 3 for Eredivisie)
   - Relegation % (Bottom 3)
"""

import duckdb
import itertools
import numpy as np
import pandas as pd
from models.bayesian_time_decay import load_all_fixtures, fit_time_decayed_model, save_team_ratings
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

def simulate_rest_of_season(league="premier_league", n_simulations=5000, points_deductions=None, save_ratings=False):
    if points_deductions is None:
        points_deductions = {}
        
    con = duckdb.connect(str(DB_PATH), read_only=True)
    
    # 1. Banked Points and Goals from Completed Matches (Season 26/27)
    played_df = con.execute(f"""
        SELECT 
            home_team, away_team, 
            home_goals, away_goals, 
            full_time_result
        FROM silver.fixtures
        WHERE league_name = '{league}' AND season_code = '2627' AND home_goals IS NOT NULL;
    """).df()
    con.close()
    con.close()
    
    # 2. Extract current table stats
    teams = sorted(set(played_df['home_team']).union(set(played_df['away_team'])))
    n_teams = len(teams)
    team_to_idx = {t: i for i, t in enumerate(teams)}
    
    banked_pts = np.zeros(n_teams, dtype=int)
    banked_gd = np.zeros(n_teams, dtype=int)
    
    for _, row in played_df.iterrows():
        h = team_to_idx[row['home_team']]
        a = team_to_idx[row['away_team']]
        hg = int(row['home_goals'])
        ag = int(row['away_goals'])
        
        if row['full_time_result'] == 'H':
            banked_pts[h] += 3
        elif row['full_time_result'] == 'A':
            banked_pts[a] += 3
        else:
            banked_pts[h] += 1
            banked_pts[a] += 1
            
        banked_gd[h] += (hg - ag)
        banked_gd[a] += (ag - hg)
        
    # 3. Identify all remaining unplayed fixtures
    all_fixtures = set(itertools.permutations(teams, 2))
    played_set = set(zip(played_df['home_team'], played_df['away_team']))
    remaining_fixtures = list(all_fixtures - played_set)
    n_remaining = len(remaining_fixtures)
    
    print(f"\n=========================================================================")
    print(f"   MONTE CARLO CHAMPIONS LEAGUE SIMULATOR: {league.upper()} (26/27)   ")
    print(f"=========================================================================")
    print(f"Teams: {n_teams} | Matches Played: {len(played_df)} | Matches Remaining: {n_remaining}")
    print(f"Running {n_simulations:,} full season simulations...\n")

    # 4. Fit Time-Decayed Bayesian Model to get current team ratings
    df_all = load_all_fixtures(league)
    trace, model_teams, m_to_idx = fit_time_decayed_model(df_all, half_life_days=365.0)
    if save_ratings:
        save_team_ratings(league, trace, model_teams)
    
    mu = float(trace.posterior["mu"].mean())
    home_adv = float(trace.posterior["home_advantage"].mean())
    att_means = trace.posterior["att"].values.reshape(-1, len(model_teams)).mean(axis=0)
    def_means = trace.posterior["defense"].values.reshape(-1, len(model_teams)).mean(axis=0)
    
    # Pre-calculate expected Poisson lambda for each remaining match
    rem_h_indices = []
    rem_a_indices = []
    lambdas_h = []
    lambdas_a = []
    
    for h_name, a_name in remaining_fixtures:
        h_idx_global = m_to_idx.get(h_name, None)
        a_idx_global = m_to_idx.get(a_name, None)
        
        # If team has prior, use it; otherwise fallback to league baseline
        att_h = att_means[h_idx_global] if h_idx_global is not None else 0.0
        def_a = def_means[a_idx_global] if a_idx_global is not None else 0.0
        att_a = att_means[a_idx_global] if a_idx_global is not None else 0.0
        def_h = def_means[h_idx_global] if h_idx_global is not None else 0.0
        
        lh = np.exp(mu + home_adv + att_h + def_a)
        la = np.exp(mu + att_a + def_h)
        
        rem_h_indices.append(team_to_idx[h_name])
        rem_a_indices.append(team_to_idx[a_name])
        lambdas_h.append(lh)
        lambdas_a.append(la)
        
    rem_h_arr = np.array(rem_h_indices)
    rem_a_arr = np.array(rem_a_indices)
    lambdas_h_arr = np.array(lambdas_h)
    lambdas_a_arr = np.array(lambdas_a)
    
    # 5. Vectorized Monte Carlo Simulation
    # Generate random goals for all remaining matches across all simulations: (n_sim, n_remaining)
    sim_h_goals = np.random.poisson(lambdas_h_arr, size=(n_simulations, n_remaining))
    sim_a_goals = np.random.poisson(lambdas_a_arr, size=(n_simulations, n_remaining))
    
    # Compute match points
    h_win = (sim_h_goals > sim_a_goals)
    draw  = (sim_h_goals == sim_a_goals)
    a_win = (sim_h_goals < sim_a_goals)
    
    # Tracking counts across simulations
    title_wins = np.zeros(n_teams, dtype=int)
    cl_qualifications = np.zeros(n_teams, dtype=int) # Top 4 EPL, Top 3 Eredivisie, Top 2 Automatic Championship & L1
    playoff_qualifications = np.zeros(n_teams, dtype=int) # 3rd-6th for Championship & L1
    relegations = np.zeros(n_teams, dtype=int)       # Bottom 3 (EPL, Eredivisie, Championship) or Bottom 4 (League One)
    final_points_sum = np.zeros(n_teams, dtype=float)
    
    if league == "premier_league":
        cl_cutoff = 4
        relegation_cutoff = 3
    elif league == "eredivisie":
        cl_cutoff = 3
        relegation_cutoff = 3
    elif league == "championship":
        cl_cutoff = 2 # Top 2 Automatic Promotion to EPL
        relegation_cutoff = 3
    elif league == "league_one":
        cl_cutoff = 2 # Top 2 Automatic Promotion to Championship
        relegation_cutoff = 4 # Bottom 4 relegated in League One
    else:
        cl_cutoff = 3
        relegation_cutoff = 3
    
    # Pre-apply regulatory penalties once before Monte Carlo loop
    base_pts = banked_pts.copy()
    for penalized_team, penalty_pts in points_deductions.items():
        if penalized_team in team_to_idx:
            base_pts[team_to_idx[penalized_team]] -= penalty_pts

    for s in range(n_simulations):
        pts = base_pts.copy()
        gd  = banked_gd.copy()
        
        # Add points from simulated matches
        np.add.at(pts, rem_h_arr, h_win[s] * 3 + draw[s] * 1)
        np.add.at(pts, rem_a_arr, a_win[s] * 3 + draw[s] * 1)
        
        # Goal difference
        np.add.at(gd, rem_h_arr, sim_h_goals[s] - sim_a_goals[s])
        np.add.at(gd, rem_a_arr, sim_a_goals[s] - sim_h_goals[s])
        
        final_points_sum += pts
        
        # Rank teams: primary sort by Points, secondary by Goal Difference
        order = np.lexsort((gd, pts))[::-1] # descending order: index 0 is 1st place
        
        # Champion
        title_wins[order[0]] += 1
        
        # Top tier qualification (UCL or Auto Promotion)
        for r in range(cl_cutoff):
            cl_qualifications[order[r]] += 1
            
        # Relegation
        for r in range(n_teams - relegation_cutoff, n_teams):
            relegations[order[r]] += 1
            
    # Compile Summary Table
    results = []
    for i, t in enumerate(teams):
        results.append({
            "team": t,
            "banked_pts": banked_pts[i],
            "exp_final_pts": round(final_points_sum[i] / n_simulations, 1),
            "title_prob": round((title_wins[i] / n_simulations) * 100, 1),
            "cl_prob": round((cl_qualifications[i] / n_simulations) * 100, 1),
            "relegation_prob": round((relegations[i] / n_simulations) * 100, 1)
        })
        
    df_res = pd.DataFrame(results).sort_values("exp_final_pts", ascending=False).reset_index(drop=True)
    
    print(f"=== PROJECTED FINAL STANDINGS & QUALIFICATION ODDS ({league.upper()}) ===")
    cols = ["team", "banked_pts", "exp_final_pts", "title_prob", "cl_prob", "relegation_prob"]
    col_names = {
        "team": "Team",
        "banked_pts": "Current Pts",
        "exp_final_pts": "Proj Final Pts",
        "title_prob": "Title %",
        "cl_prob": "UCL Top 4 %" if league == "premier_league" else "UCL Top 3 %",
        "relegation_prob": "Relegation %"
    }
    print(df_res[cols].rename(columns=col_names).to_string(index=False))
    
    return df_res

if __name__ == "__main__":
    simulate_rest_of_season("premier_league", n_simulations=5000)
    simulate_rest_of_season("eredivisie", n_simulations=5000)

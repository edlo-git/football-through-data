#!/usr/bin/env python3
"""
Derivative Markets Engine:
Simulates upcoming matches to output fair bookmaker odds for:
- Over / Under 2.5 Goals
- Both Teams to Score (BTTS Yes / No)
- Clean Sheet Probabilities (Home & Away)
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson
import duckdb
from models.bayesian_time_decay import load_all_fixtures, fit_time_decayed_model
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

FEATURED_WEEKEND_MATCHES = [
    {"league": "premier_league", "home": "Arsenal", "away": "Leeds", "kickoff": "Sat 12:30"},
    {"league": "premier_league", "home": "Man United", "away": "Tottenham", "kickoff": "Sat 17:30"},
    {"league": "premier_league", "home": "Liverpool", "away": "Man City", "kickoff": "Sun 16:30"},
    {"league": "eredivisie", "home": "PSV Eindhoven", "away": "Heerenveen", "kickoff": "Sat 16:30"},
    {"league": "eredivisie", "home": "Feyenoord", "away": "AZ Alkmaar", "kickoff": "Sat 18:45"},
    {"league": "eredivisie", "home": "Ajax", "away": "Nijmegen", "kickoff": "Sat 21:00"},
]

def calculate_derivatives(lh, la, max_goals=10):
    goals = np.arange(max_goals + 1)
    ph = poisson.pmf(goals, lh)
    pa = poisson.pmf(goals, la)
    joint = np.outer(ph, pa) # joint[i, j] is P(Home=i, Away=j)
    
    # 1. Over / Under 2.5
    total_goals_grid = np.add.outer(goals, goals)
    p_over_25 = float(np.sum(joint[total_goals_grid > 2.5]))
    p_under_25 = 1.0 - p_over_25
    
    # 2. Both Teams to Score (BTTS)
    # BTTS Yes: Home >= 1 and Away >= 1
    p_btts_yes = float(np.sum(joint[1:, 1:]))
    p_btts_no = 1.0 - p_btts_yes
    
    # 3. Clean Sheets
    p_home_cs = float(np.sum(joint[:, 0])) # Away scores 0
    p_away_cs = float(np.sum(joint[0, :])) # Home scores 0
    
    return {
        "exp_home_goals": round(float(lh), 2),
        "exp_away_goals": round(float(la), 2),
        "p_over_25": p_over_25,
        "odds_over_25": round(1.0 / p_over_25, 2),
        "odds_under_25": round(1.0 / p_under_25, 2),
        "p_btts_yes": p_btts_yes,
        "odds_btts_yes": round(1.0 / p_btts_yes, 2),
        "odds_btts_no": round(1.0 / p_btts_no, 2),
        "p_home_cs": p_home_cs,
        "odds_home_cs": round(1.0 / p_home_cs, 2),
        "p_away_cs": p_away_cs,
        "odds_away_cs": round(1.0 / p_away_cs, 2)
    }

def run_derivative_engine():
    print("=========================================================================================")
    print("      DERIVATIVE MARKETS CALCULATOR: OVER/UNDER, BTTS & CLEAN SHEETS                     ")
    print("=========================================================================================\n")
    
    models = {}
    for lg in ["premier_league", "eredivisie"]:
        df_all = load_all_fixtures(lg)
        trace, teams, t2i = fit_time_decayed_model(df_all, half_life_days=365.0)
        models[lg] = {
            "mu": float(trace.posterior["mu"].mean()),
            "home_adv": float(trace.posterior["home_advantage"].mean()),
            "att": trace.posterior["att"].values.reshape(-1, len(teams)).mean(axis=0),
            "def": trace.posterior["defense"].values.reshape(-1, len(teams)).mean(axis=0),
            "t2i": t2i
        }
        
    records = []
    for m in FEATURED_WEEKEND_MATCHES:
        lg = m["league"]
        mod = models[lg]
        ht, at = m["home"], m["away"]
        
        hi = mod["t2i"][ht]
        ai = mod["t2i"][at]
        
        lh = np.exp(mod["mu"] + mod["home_adv"] + mod["att"][hi] + mod["def"][ai])
        la = np.exp(mod["mu"] + mod["att"][ai] + mod["def"][hi])
        
        derivs = calculate_derivatives(lh, la)
        records.append({
            "Matchup": f"{ht} vs {at}",
            "Exp Goals": f"{derivs['exp_home_goals']} - {derivs['exp_away_goals']}",
            "Over 2.5 (Prob / Odds)": f"{derivs['p_over_25']*100:.1f}% ({derivs['odds_over_25']})",
            "Under 2.5 (Prob / Odds)": f"{(1-derivs['p_over_25'])*100:.1f}% ({derivs['odds_under_25']})",
            "BTTS Yes (Prob / Odds)": f"{derivs['p_btts_yes']*100:.1f}% ({derivs['odds_btts_yes']})",
            "Home Clean Sheet": f"{derivs['p_home_cs']*100:.1f}% ({derivs['odds_home_cs']})",
            "Away Clean Sheet": f"{derivs['p_away_cs']*100:.1f}% ({derivs['odds_away_cs']})"
        })
        
    df_out = pd.DataFrame(records)
    print(df_out.to_string(index=False))

if __name__ == "__main__":
    run_derivative_engine()

#!/usr/bin/env python3
"""
Pre-match prediction engine for this weekend's upcoming fixtures (October 10-11, 2026).
Simulates joint scoreline distributions from our time-decayed Bayesian posterior distributions.
"""

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import poisson
from models.bayesian_time_decay import load_all_fixtures, fit_time_decayed_model
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

# Official Upcoming Matchdays (October 10-11, 2026)
UPCOMING_PREMIER_LEAGUE = [
    {"home": "Arsenal", "away": "Leeds", "kickoff": "Sat 12:30"},
    {"home": "Aston Villa", "away": "Brentford", "kickoff": "Sat 15:00"},
    {"home": "Chelsea", "away": "Bournemouth", "kickoff": "Sat 15:00"},
    {"home": "Ipswich", "away": "Fulham", "kickoff": "Sat 15:00"},
    {"home": "Sunderland", "away": "Brighton", "kickoff": "Sat 15:00"},
    {"home": "Man United", "away": "Tottenham", "kickoff": "Sat 17:30"},
    {"home": "Liverpool", "away": "Man City", "kickoff": "Sun 16:30"},
]

UPCOMING_EREDIVISIE = [
    {"home": "PSV Eindhoven", "away": "Heerenveen", "kickoff": "Sat 16:30"},
    {"home": "Go Ahead Eagles", "away": "Sparta Rotterdam", "kickoff": "Sat 16:30"},
    {"home": "Feyenoord", "away": "AZ Alkmaar", "kickoff": "Sat 18:45 (Blockbuster)"},
    {"home": "Ajax", "away": "Nijmegen", "kickoff": "Sat 21:00"},
    {"home": "For Sittard", "away": "Twente", "kickoff": "Sat 21:00"},
    {"home": "Utrecht", "away": "Willem II", "kickoff": "Sun 12:15"},
    {"home": "Excelsior", "away": "Groningen", "kickoff": "Sun 16:45"},
]

def simulate_fixture_scores(mu, home_adv, att_h, def_a, att_a, def_h, max_goals=7):
    log_lh = mu + home_adv + att_h + def_a
    log_la = mu + att_a + def_h
    lh = np.exp(log_lh)
    la = np.exp(log_la)
    
    goals = np.arange(max_goals + 1)
    p_h = poisson.pmf(goals, lh)
    p_a = poisson.pmf(goals, la)
    joint = np.outer(p_h, p_a)
    
    p_win_h = float(np.sum(np.tril(joint, -1)))
    p_draw = float(np.sum(np.diag(joint)))
    p_win_a = float(np.sum(np.triu(joint, 1)))
    tot = p_win_h + p_draw + p_win_a
    
    # Top 3 most likely scorelines
    top_scores = []
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            top_scores.append((f"{i}-{j}", joint[i, j]))
    top_scores.sort(key=lambda x: x[1], reverse=True)
    
    return {
        "exp_home_goals": round(float(lh), 2),
        "exp_away_goals": round(float(la), 2),
        "p_home": round(p_win_h / tot, 3),
        "p_draw": round(p_draw / tot, 3),
        "p_away": round(p_win_a / tot, 3),
        "fair_odds_h": round(1.0 / (p_win_h / tot), 2),
        "fair_odds_d": round(1.0 / (p_draw / tot), 2),
        "fair_odds_a": round(1.0 / (p_win_a / tot), 2),
        "top_scoreline": f"{top_scores[0][0]} ({top_scores[0][1]*100:.1f}%)"
    }

def run_weekend_predictions(league="premier_league", fixtures=UPCOMING_PREMIER_LEAGUE):
    df_all = load_all_fixtures(league)
    trace, teams, team_to_idx = fit_time_decayed_model(df_all, half_life_days=365.0)
    
    mu_val = float(trace.posterior["mu"].mean())
    home_adv_val = float(trace.posterior["home_advantage"].mean())
    att_means = trace.posterior["att"].values.reshape(-1, len(teams)).mean(axis=0)
    def_means = trace.posterior["defense"].values.reshape(-1, len(teams)).mean(axis=0)
    
    predictions = []
    for f in fixtures:
        h, a = f["home"], f["away"]
        if h in team_to_idx and a in team_to_idx:
            h_i = team_to_idx[h]
            a_i = team_to_idx[a]
            sim = simulate_fixture_scores(
                mu_val, home_adv_val,
                att_means[h_i], def_means[a_i],
                att_means[a_i], def_means[h_i]
            )
            predictions.append({
                "Kickoff": f["kickoff"],
                "Matchup": f"{h} vs {a}",
                "Exp Goals": f"{sim['exp_home_goals']} - {sim['exp_away_goals']}",
                "P(Home)": f"{sim['p_home']*100:.1f}%",
                "P(Draw)": f"{sim['p_draw']*100:.1f}%",
                "P(Away)": f"{sim['p_away']*100:.1f}%",
                "Fair Odds (H/D/A)": f"{sim['fair_odds_h']} / {sim['fair_odds_d']} / {sim['fair_odds_a']}",
                "Most Likely Score": sim["top_scoreline"]
            })
            
    df_preds = pd.DataFrame(predictions)
    print(f"\n=========================================================================================================")
    print(f"      [{league.upper()}] THIS WEEKEND'S PREDICTIONS (OCTOBER 10-11, 2026)                                ")
    print(f"=========================================================================================================")
    print(df_preds.to_string(index=False))

if __name__ == "__main__":
    run_weekend_predictions("premier_league", UPCOMING_PREMIER_LEAGUE)
    run_weekend_predictions("eredivisie", UPCOMING_EREDIVISIE)

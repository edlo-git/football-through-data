#!/usr/bin/env python3
"""
Modular 5,000-Iteration Monte Carlo Season Simulation Engine
Simulates the remaining fixtures across leagues (Premier League, Eredivisie, Championship)
using time-decayed Bayesian Poisson posterior expectations and Dixon-Coles copula.
Computes empirical distributions for Title %, UCL qualification %, and Relegation %.
"""

import duckdb
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

from models.season_simulator import simulate_rest_of_season

class MonteCarloSimulator:
    """
    Object-oriented harness for running multi-league season simulations
    and extracting quantile confidence intervals.
    """
    
    def __init__(self, league: str = "premier_league", n_simulations: int = 5000, db_path: Optional[Path] = None):
        self.league = league
        self.n_simulations = n_simulations
        self.db_path = db_path or DB_PATH
        
    def run(self, points_deductions: Optional[Dict[str, int]] = None) -> pd.DataFrame:
        """
        Executes N Monte Carlo simulations of the remaining season schedule.
        """
        return simulate_rest_of_season(
            league=self.league,
            n_simulations=self.n_simulations,
            points_deductions=points_deductions
        )
        
    def evaluate_regulatory_sanction(self, target_team: str, deduction_points: int) -> pd.DataFrame:
        """
        Runs sensitivity analysis assessing the impact of point deductions
        (e.g., PSR / regulatory sanctions on title and European qualification odds).
        """
        print(f"[*] Simulating regulatory stress-test: {target_team} -{deduction_points} points ({self.n_simulations:,} runs)...")
        deductions = {target_team: deduction_points}
        return self.run(points_deductions=deductions)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Monte Carlo Season Simulator")
    parser.add_argument("--league", type=str, default="premier_league", help="Target league")
    parser.add_argument("--sims", type=int, default=1000, help="Number of simulations")
    args = parser.parse_args()
    
    sim = MonteCarloSimulator(league=args.league, n_simulations=args.sims)
    results = sim.run()
    print(results.to_string())

#!/usr/bin/env python3
"""
Cross-League Scouting & Translation Engine
Implements the calibrated 0.72x Eredivisie-to-Premier League haircut and
empirical quadratic age-curve modeling: mu(Age) = b0 + b1*Age + b2*Age^2 (peak age ~ 26.5).
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from pathlib import Path
import duckdb

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

# Empirical translation haircut: Eredivisie np(xG + xA) -> Premier League expectation
EREDIVISIE_EPL_TRANSLATION_HAIRCUT = 0.72

# Calibrated age curve baseline parameters for non-penalty offensive contribution per 90
# mu(Age) = b0 + b1*Age + b2*Age^2 (Apex at ~26.5 years)
AGE_CURVE_PARAMS = {
    "beta_0": -1.25,
    "beta_1": 0.142,
    "beta_2": -0.00268
}

def translate_eredivisie_to_epl(
    npxg_plus_xa: float, 
    haircut: float = EREDIVISIE_EPL_TRANSLATION_HAIRCUT
) -> float:
    """
    Applies the calibrated 0.72x haircut to convert Dutch offensive volume
    into Premier League translation expectation.
    """
    return round(float(npxg_plus_xa) * haircut, 3)

def compute_age_curve_baseline(age: float) -> float:
    """
    Computes expected non-penalty offensive output at a given chronological age:
    mu(Age) = beta_0 + beta_1 * Age + beta_2 * Age^2
    """
    b0 = AGE_CURVE_PARAMS["beta_0"]
    b1 = AGE_CURVE_PARAMS["beta_1"]
    b2 = AGE_CURVE_PARAMS["beta_2"]
    expected_output = b0 + (b1 * age) + (b2 * (age ** 2))
    return max(0.10, float(expected_output))

def compute_age_surplus(actual_output: float, age: float) -> float:
    """
    Computes surplus production above or below the positional age expectation.
    Positive surplus indicates positive talent alpha / elite development trajectory.
    """
    expected = compute_age_curve_baseline(age)
    return round(float(actual_output) - expected, 3)

def compute_scouting_grade(
    epl_translated: float, 
    age_surplus: float, 
    finishing_delta: float, 
    age: int
) -> float:
    """
    Computes unified composite scouting grade (0 - 100):
    - 50% Premier League Translated Volume
    - 30% Age Surplus Alpha (heavy premium on U23 talent)
    - 20% Sustainable Finishing Quality (finishing skill vs variance)
    """
    norm_volume = min(100.0, max(0.0, (epl_translated / 20.0) * 100.0))
    norm_surplus = min(100.0, max(0.0, 50.0 + (age_surplus * 5.0)))
    norm_finishing = min(100.0, max(0.0, 50.0 + (finishing_delta * 4.0)))
    
    grade = (0.50 * norm_volume) + (0.30 * norm_surplus) + (0.20 * norm_finishing)
    
    # U23 Breakout Bonus (+5.0 points)
    if age <= 23:
        grade = min(100.0, grade + 5.0)
        
    return round(grade, 1)

def get_scouting_dossier(player_name: Optional[str] = None, min_grade: float = 75.0) -> pd.DataFrame:
    """
    Queries gold.eredivisie_scouting_rankings from DuckDB.
    """
    if not Path(DB_PATH).exists():
        return pd.DataFrame()
        
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        if player_name:
            query = """
                SELECT * FROM gold.eredivisie_scouting_rankings
                WHERE player_name ILIKE ?
                ORDER BY scouting_grade DESC;
            """
            df = con.execute(query, [f"%{player_name}%"]).df()
        else:
            query = """
                SELECT 
                    player_name, historical_eredivisie_club, current_club_2026, age, 
                    total_npxg_plus_xa, epl_translated_npxg_xa, age_surplus_production, 
                    is_u23_breakout, scouting_grade
                FROM gold.eredivisie_scouting_rankings
                WHERE scouting_grade >= ?
                ORDER BY scouting_grade DESC;
            """
            df = con.execute(query, [min_grade]).df()
    except Exception as e:
        print(f"Error querying scouting rankings: {e}")
        df = pd.DataFrame()
    finally:
        con.close()
        
    return df

if __name__ == "__main__":
    print("=== Cross-League Scouting Engine Demo ===")
    print("Translating 18.5 Eredivisie np(xG + xA) at age 22...")
    translated = translate_eredivisie_to_epl(18.5)
    surplus = compute_age_surplus(18.5, 22)
    grade = compute_scouting_grade(translated, surplus, 1.8, 22)
    print(f"EPL Translated: {translated} | Age Surplus: +{surplus} | Grade: {grade}/100")

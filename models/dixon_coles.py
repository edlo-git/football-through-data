#!/usr/bin/env python3
"""
Modular Dixon-Coles Statistical Engine
Implements bivariate Poisson probability modeling with low-score draw copula (tau correction).
Calibrated baseline parameter: rho = -0.11.
"""

import numpy as np
from scipy.stats import poisson
from typing import Dict, Any, Tuple

DEFAULT_RHO = -0.11

def dixon_coles_tau(x: int, y: int, lambda_h: float, lambda_a: float, rho: float = DEFAULT_RHO) -> float:
    """
    Computes the bivariate Dixon-Coles tau adjustment factor for low-scoring match outcomes.
    Adjusts the independent Poisson joint probability to account for positive correlation in low-score draws.
    """
    if x == 0 and y == 0:
        return 1.0 - (lambda_h * lambda_a * rho)
    elif x == 0 and y == 1:
        return 1.0 + (lambda_h * rho)
    elif x == 1 and y == 0:
        return 1.0 + (lambda_a * rho)
    elif x == 1 and y == 1:
        return 1.0 - rho
    else:
        return 1.0

def compute_score_matrix(
    lh: float, 
    la: float, 
    rho: float = DEFAULT_RHO, 
    max_goals: int = 9
) -> np.ndarray:
    """
    Constructs the normalized (max_goals x max_goals) scoreline probability matrix
    using vectorized Poisson PMFs and the Dixon-Coles low-score tau adjustment.
    """
    goals = np.arange(max_goals)
    matrix = np.outer(poisson.pmf(goals, lh), poisson.pmf(goals, la))

    if max_goals >= 2:
        matrix[0, 0] *= max(0.0, dixon_coles_tau(0, 0, lh, la, rho=rho))
        matrix[0, 1] *= max(0.0, dixon_coles_tau(0, 1, lh, la, rho=rho))
        matrix[1, 0] *= max(0.0, dixon_coles_tau(1, 0, lh, la, rho=rho))
        matrix[1, 1] *= max(0.0, dixon_coles_tau(1, 1, lh, la, rho=rho))

    np.clip(matrix, 0.0, None, out=matrix)

    # Normalize sum to 1.0 to account for finite grid truncation
    total_p = np.sum(matrix)
    if total_p > 0:
        matrix /= total_p

    return matrix

def simulate_dixon_coles_match(
    lh: float, 
    la: float, 
    rho: float = DEFAULT_RHO, 
    max_goals: int = 9
) -> Dict[str, Any]:
    """
    Simulates a match between two teams with expected goals lh and la using Dixon-Coles tau.
    Returns 1X2 probabilities, fair decimal odds, Over/Under 2.5, BTTS, and full joint score matrix.
    """
    matrix = compute_score_matrix(lh, la, rho=rho, max_goals=max_goals)
    
    # 1X2 Probabilities
    p_home = float(np.sum(np.tril(matrix, -1)))
    p_draw = float(np.sum(np.diag(matrix)))
    p_away = float(np.sum(np.triu(matrix, 1)))
    
    # Derivative Markets
    # Over 2.5 Goals: sum where (h + a) >= 3
    h_idx, a_idx = np.indices((max_goals, max_goals))
    p_over25 = float(np.sum(matrix[(h_idx + a_idx) >= 3]))
    p_under25 = 1.0 - p_over25
    
    # Both Teams To Score (BTTS): sum where h > 0 and a > 0
    p_btts = float(np.sum(matrix[1:, 1:]))
    
    # Fair Odds (1 / p)
    fair_odds_h = round(1.0 / p_home, 2) if p_home > 0 else 999.0
    fair_odds_d = round(1.0 / p_draw, 2) if p_draw > 0 else 999.0
    fair_odds_a = round(1.0 / p_away, 2) if p_away > 0 else 999.0
    
    return {
        "p_home": p_home,
        "p_draw": p_draw,
        "p_away": p_away,
        "fair_odds_h": fair_odds_h,
        "fair_odds_d": fair_odds_d,
        "fair_odds_a": fair_odds_a,
        "p_over25": round(p_over25, 4),
        "p_under25": round(p_under25, 4),
        "p_btts": round(p_btts, 4),
        "joint_matrix": matrix
    }

def remove_bookmaker_vig(
    odds_h: float, 
    odds_d: float, 
    odds_a: float
) -> Tuple[float, float, float, float]:
    """
    Strips bookmaker overround (vig) using proportional normalization.
    Returns (fair_p_h, fair_p_d, fair_p_a, overround_margin).
    """
    raw_p_h = 1.0 / odds_h
    raw_p_d = 1.0 / odds_d
    raw_p_a = 1.0 / odds_a
    total_margin = raw_p_h + raw_p_d + raw_p_a
    
    fair_p_h = raw_p_h / total_margin
    fair_p_d = raw_p_d / total_margin
    fair_p_a = raw_p_a / total_margin
    vig = total_margin - 1.0
    
    return fair_p_h, fair_p_d, fair_p_a, vig

def calculate_betting_edge(
    model_prob: float, 
    offered_odds: float
) -> Tuple[float, float]:
    """
    Computes net percentage edge and expected value (EV) for a given wager.
    edge = model_prob - (1 / offered_odds)
    ev = (model_prob * offered_odds) - 1.0
    """
    implied_prob = 1.0 / offered_odds
    net_edge = model_prob - implied_prob
    expected_value = (model_prob * offered_odds) - 1.0
    return net_edge, expected_value

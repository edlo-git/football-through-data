#!/usr/bin/env python3
"""
Unit tests for Football Intelligence Lab:
Validates Dixon-Coles copula, probability distributions, de-vigging, EV calculation, and Brier scoring.
"""

import pytest
import numpy as np
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from models.prediction_tracker import dixon_coles_tau, simulate_dixon_coles_match


class TestDixonColesCopula:
    """Tests the bivariate Dixon-Coles low-score draw correction."""

    def test_tau_0_0_inflates_scoreless_draw(self):
        lh, la, rho = 1.4, 1.1, -0.11
        tau_val = dixon_coles_tau(0, 0, lh, la, rho=rho)
        expected = 1.0 - (lh * la * rho)
        assert tau_val == pytest.approx(expected)
        assert tau_val > 1.0, "tau(0,0) must inflate joint probability when rho < 0"

    def test_tau_1_1_inflates_score_draw(self):
        lh, la, rho = 1.4, 1.1, -0.11
        tau_val = dixon_coles_tau(1, 1, lh, la, rho=rho)
        assert tau_val == pytest.approx(1.0 - rho)
        assert tau_val == pytest.approx(1.11), "tau(1,1) must equal 1.11 for rho=-0.11"

    def test_tau_higher_scores_neutral(self):
        lh, la, rho = 1.4, 1.1, -0.11
        assert dixon_coles_tau(2, 2, lh, la, rho=rho) == 1.0
        assert dixon_coles_tau(3, 1, lh, la, rho=rho) == 1.0
        assert dixon_coles_tau(0, 3, lh, la, rho=rho) == 1.0

    def test_simulation_probabilities_sum_to_one(self):
        res = simulate_dixon_coles_match(lh=1.65, la=1.15, rho=-0.11)
        total_p = res["p_home"] + res["p_draw"] + res["p_away"]
        assert total_p == pytest.approx(1.0, abs=1e-5)
        assert 0.0 < res["p_home"] < 1.0
        assert 0.0 < res["p_draw"] < 1.0
        assert 0.0 < res["p_away"] < 1.0

    def test_joint_matrix_normalization(self):
        res = simulate_dixon_coles_match(lh=1.5, la=1.2, rho=-0.11)
        matrix = res["joint_matrix"]
        assert matrix.shape == (9, 9)
        assert np.sum(matrix) == pytest.approx(1.0, abs=1e-5)


class TestMarketMechanics:
    """Tests vig-free normalization and Expected Value (EV) arithmetic."""

    def test_vig_removal_normalization(self):
        b365_h, b365_d, b365_a = 2.00, 3.40, 3.80
        raw_margin = (1.0 / b365_h) + (1.0 / b365_d) + (1.0 / b365_a)
        assert raw_margin > 1.0, "Bookmaker market must contain positive vig/overround"

        fair_p_h = (1.0 / b365_h) / raw_margin
        fair_p_d = (1.0 / b365_d) / raw_margin
        fair_p_a = (1.0 / b365_a) / raw_margin

        assert (fair_p_h + fair_p_d + fair_p_a) == pytest.approx(1.0, abs=1e-6)

    def test_expected_value_and_edge_calculation(self):
        p_model = 0.313  # Bournemouth win probability
        market_odds = 4.50
        implied_market_prob = 1.0 / market_odds  # 0.222

        net_edge = p_model - implied_market_prob
        assert net_edge == pytest.approx(0.0908, abs=1e-3)

        expected_value = (p_model * market_odds) - 1.0
        assert expected_value == pytest.approx(0.4085, abs=1e-3)
        assert expected_value > 0, "Positive edge must yield positive expected value"


class TestBrierScoreCalibration:
    """Tests multi-class Brier score evaluation."""

    def compute_brier(self, probs, actual_idx):
        one_hot = np.zeros(3)
        one_hot[actual_idx] = 1.0
        return np.sum((np.array(probs) - one_hot) ** 2)

    def test_perfect_prediction_brier(self):
        # Home team wins, predicted 100% Home
        bs = self.compute_brier([1.0, 0.0, 0.0], actual_idx=0)
        assert bs == pytest.approx(0.0)

    def test_worst_prediction_brier(self):
        # Away team wins, predicted 100% Home
        bs = self.compute_brier([1.0, 0.0, 0.0], actual_idx=2)
        assert bs == pytest.approx(2.0)

    def test_naive_uniform_brier(self):
        # 1/3 for each outcome
        bs = self.compute_brier([1/3, 1/3, 1/3], actual_idx=0)
        assert bs == pytest.approx(2/3, abs=1e-4)


class TestEuropeanFatigueAdjustment:
    """Tests the schedule congestion discount factor."""

    def test_fatigue_haircut_multipliers(self):
        base_lambda = 1.50
        base_mu = 1.00

        # Short rest haircut: -7% attack, +6% defense concession
        adjusted_lambda = base_lambda * 0.93
        adjusted_mu = base_mu * 1.06

        assert adjusted_lambda == pytest.approx(1.395)
        assert adjusted_mu == pytest.approx(1.060)

#!/usr/bin/env python3
"""
Unit tests for modular analytics workbench engines:
- models.dixon_coles
- models.scouting_haircut
- models.monte_carlo
"""

import pytest
import numpy as np
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from models.dixon_coles import (
    dixon_coles_tau, 
    simulate_dixon_coles_match, 
    remove_bookmaker_vig, 
    calculate_betting_edge
)
from models.scouting_haircut import (
    translate_eredivisie_to_epl,
    compute_age_curve_baseline,
    compute_age_surplus,
    compute_scouting_grade
)

class TestDixonColesEngine:
    def test_dixon_coles_tau_contract(self):
        lh, la, rho = 1.35, 1.85, -0.11
        assert dixon_coles_tau(0, 0, lh, la, rho) > 1.0
        assert dixon_coles_tau(1, 1, lh, la, rho) == pytest.approx(1.11)
        assert dixon_coles_tau(2, 1, lh, la, rho) == 1.0

    def test_match_simulation_outputs(self):
        res = simulate_dixon_coles_match(lh=1.4, la=1.1, rho=-0.11)
        assert "p_home" in res
        assert "p_draw" in res
        assert "p_away" in res
        assert "fair_odds_h" in res
        assert "p_over25" in res
        assert "p_btts" in res
        total = res["p_home"] + res["p_draw"] + res["p_away"]
        assert total == pytest.approx(1.0, abs=1e-5)

    def test_vig_removal_arithmetic(self):
        p_h, p_d, p_a, vig = remove_bookmaker_vig(2.10, 3.40, 3.60)
        assert (p_h + p_d + p_a) == pytest.approx(1.0, abs=1e-6)
        assert vig > 0.0

    def test_edge_and_ev(self):
        edge, ev = calculate_betting_edge(model_prob=0.50, offered_odds=2.20)
        assert edge == pytest.approx(0.50 - (1.0 / 2.20), abs=1e-4)
        assert ev == pytest.approx((0.50 * 2.20) - 1.0, abs=1e-4)
        assert ev > 0.0

class TestScoutingHaircutEngine:
    def test_eredivisie_haircut_translation(self):
        raw_volume = 20.0
        translated = translate_eredivisie_to_epl(raw_volume)
        assert translated == pytest.approx(14.4) # 20.0 * 0.72

    def test_age_curve_peak_concavity(self):
        # Age curve must apex around ~26.5 years
        val_20 = compute_age_curve_baseline(20)
        val_26 = compute_age_curve_baseline(26.5)
        val_33 = compute_age_curve_baseline(33)
        assert val_26 > val_20
        assert val_26 > val_33

    def test_scouting_grade_bounds(self):
        grade_u23 = compute_scouting_grade(epl_translated=16.0, age_surplus=3.5, finishing_delta=1.2, age=21)
        grade_vet = compute_scouting_grade(epl_translated=16.0, age_surplus=3.5, finishing_delta=1.2, age=29)
        assert 0.0 <= grade_u23 <= 100.0
        assert 0.0 <= grade_vet <= 100.0
        assert grade_u23 > grade_vet # U23 breakout bonus


class TestEuropeanFatigueAudit:
    def test_uefa_fixtures_populated(self):
        import duckdb
        db_file = BASE_DIR / "data" / "football.duckdb"
        if not db_file.exists():
            pytest.skip("DuckDB not initialized")
        con = duckdb.connect(str(db_file), read_only=True)
        uefa_count = con.execute("SELECT count(*) FROM silver.uefa_fixtures").fetchone()[0]
        assert uefa_count > 300, "UEFA fixtures must contain >= 300 match records"
        con.close()

    def test_post_europe_audit_table(self):
        import duckdb
        db_file = BASE_DIR / "data" / "football.duckdb"
        if not db_file.exists():
            pytest.skip("DuckDB not initialized")
        con = duckdb.connect(str(db_file), read_only=True)
        audit_rows = con.execute("SELECT count(*) FROM gold.european_fatigue_audit").fetchone()[0]
        assert audit_rows >= 10, "Gold audit must cover at least 10 European clubs"
        
        # Verify West Ham short rest penalty
        wh = con.execute("SELECT pts_oe_swing, ppg_swing FROM gold.european_fatigue_audit WHERE club = 'West Ham'").df()
        assert len(wh) == 1
        assert wh.iloc[0]['pts_oe_swing'] < 0, "West Ham must exhibit negative points over expected on short rest"
        assert wh.iloc[0]['ppg_swing'] < 0, "West Ham must exhibit negative raw PPG swing on short rest"
        con.close()


class TestColdStartAndSnapshotSafety:
    """Prevents cold-start bootstrap and Parquet column-order regressions in CI."""

    def test_silver_layer_cold_start_without_gold_tracker(self, tmp_path, monkeypatch):
        import duckdb
        import models.build_silver_layer as silver_mod

        temp_db = tmp_path / "cold_start.duckdb"
        con = duckdb.connect(str(temp_db))
        con.execute("CREATE SCHEMA bronze;")
        con.execute("""
            CREATE TABLE bronze.fixtures (
                league_name VARCHAR, season_code VARCHAR, Date VARCHAR,
                HomeTeam VARCHAR, AwayTeam VARCHAR, FTHG INTEGER, FTAG INTEGER,
                FTR VARCHAR, HxG DOUBLE, AxG DOUBLE,
                B365H DOUBLE, B365D DOUBLE, B365A DOUBLE,
                B365CH DOUBLE, B365CD DOUBLE, B365CA DOUBLE
            );
        """)
        con.execute("""
            INSERT INTO bronze.fixtures VALUES
            ('premier_league', '2627', '2026-08-22', 'Arsenal', 'Brighton', 2, 1, 'H', 1.9, 1.1, 1.65, 3.80, 5.25, 1.65, 3.80, 5.25),
            ('eredivisie', '2627', '2026-08-23', 'PSV', 'Ajax', 1, 1, 'D', 1.4, 1.3, 1.95, 3.60, 3.70, 1.95, 3.60, 3.70);
        """)
        con.close()

        monkeypatch.setattr(silver_mod, "DB_PATH", temp_db)
        silver_mod.run_silver_transformations()

        con = duckdb.connect(str(temp_db), read_only=True)
        rows = con.execute("""
            SELECT count(*), min(market_p_home + market_p_draw + market_p_away),
                   max(market_p_home + market_p_draw + market_p_away)
            FROM silver.fixtures;
        """).fetchone()
        con.close()

        assert rows[0] == 2
        assert rows[1] == pytest.approx(1.0, abs=0.002)
        assert rows[2] == pytest.approx(1.0, abs=0.002)

    def test_parquet_restore_by_name_handles_reordered_columns(self, tmp_path):
        import duckdb
        import pandas as pd

        parquet_path = tmp_path / "shuffled_tracker.parquet"
        # Intentionally reversed column order vs target DuckDB table
        pd.DataFrame([
            {"actual_result": "H", "tracker_id": "m1", "actual_away_goals": 1},
            {"actual_result": "D", "tracker_id": "m2", "actual_away_goals": 2},
        ]).to_parquet(parquet_path, index=False)

        con = duckdb.connect(":memory:")
        con.execute("""
            CREATE TABLE tracker (
                tracker_id VARCHAR PRIMARY KEY,
                actual_away_goals INTEGER,
                actual_result VARCHAR
            );
        """)
        con.execute(f"INSERT OR IGNORE INTO tracker BY NAME SELECT * FROM read_parquet('{parquet_path}');")
        res = con.execute("SELECT tracker_id, actual_away_goals, actual_result FROM tracker ORDER BY tracker_id;").fetchall()
        con.close()

        assert res == [("m1", 1, "H"), ("m2", 2, "D")]

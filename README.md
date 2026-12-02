# ⚽ Football Through Data

[![Live App](https://img.shields.io/badge/Live%20App-football--through--data.streamlit.app-047857)](https://football-through-data.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![DuckDB](https://img.shields.io/badge/Database-DuckDB%201.1+-FFF000?logo=duckdb&logoColor=black)](https://duckdb.org/)
[![PyMC](https://img.shields.io/badge/Bayesian-PyMC%205+-E65239)](https://www.pymc.io/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit%201.38+-1D4ED8?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Zero Paid APIs](https://img.shields.io/badge/Data%20Feed-100%25%20Open-success)](#)

> **Football Through Data**: A local-first DuckDB analytics warehouse and Dixon-Coles Poisson engine by [Ed Lo](https://www.linkedin.com/in/edlo1/).  
> **Live Interactive Workbench:** [football-through-data.streamlit.app](https://football-through-data.streamlit.app/) *(auto-updated from open feeds via stateless Parquet snapshots)*

An institutional-grade, open-source sports analytics workbench and predictive intelligence desk focused on European football (**English Premier League**, **Dutch Eredivisie**, and English Football League).

The system models structural market inefficiencies by comparing time-decayed Bayesian Poisson ratings and bivariate Dixon-Coles copulas against vig-free closing lines from commercial sportsbooks. Local-first, reproducible in 60 seconds, and completely free of paid subscriptions or proprietary APIs.

---

## ⚡ The 60-Second Quickstart

Visitors can test and query the entire workbench in under a minute without API keys or cloud credentials:

```bash
git clone https://github.com/edlo-git/football-through-data.git
cd football-through-data

# 1. Create and activate virtual environment
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# 2. Ingest multi-season feeds & build local DuckDB warehouse (~10-20s)
python scripts/bootstrap_db.py

# 3. Launch interactive Streamlit workbench
streamlit run app/app.py
```

---

## 🏛️ Medallion Architecture & Data Pipeline

The warehouse implements a local DuckDB **Medallion Architecture** that enforces strict temporal boundaries ($T_{\text{eval}} \ge T_{\text{train}}$) to prevent data leakage:

```mermaid
flowchart TD
    subgraph Ingestion ["1. Open Ingestion Layer (Zero Paid APIs)"]
        F1["football-data.co.uk (Multi-Season CSVs)"] --> B1[("bronze.fixtures")]
        F2["Live Upcoming Lines (/fixtures.csv)"] --> B2[("bronze.upcoming_fixtures")]
        F3["Open Spatial Feeds"] --> B3[("bronze.shot_events")]
    end

    subgraph Warehouse ["2. Silver Medallion (Feature Store)"]
        B1 & B2 --> S1[("silver.fixtures")]
        B2 --> S2[("silver.scheduled_fixtures")]
        S1 -.->|Vig-Stripping & Normalization| S1
        S2 -.->|Turnaround Hours & Fatigue Multipliers| S2
    end

    subgraph Engines ["3. Pure Modular Statistical Engines (models/)"]
        S1 --> M1["models/dixon_coles.py<br/>(Bivariate Poisson + Tau Copula ρ=-0.11)"]
        S1 --> M2["models/scouting_haircut.py<br/>(0.72x Cross-League Haircut & Age Curve)"]
        S1 & S2 --> M3["models/monte_carlo.py<br/>(5,000 Season Simulations)"]
    end

    subgraph Gold ["4. Gold Medallion (Decision Ledger & Audit)"]
        M1 --> G1[("gold.prediction_tracker<br/>(Pre-Match Fair Odds vs Market)")]
        M3 --> G2[("gold.season_snapshots<br/>(Immutable Gameweek Snapshots)")]
        G1 --> G3[("gold.model_accuracy_metrics<br/>(Rolling Brier Calibration)")]
        M2 --> G4[("gold.eredivisie_scouting_rankings<br/>(Talent Arbitrage Matrix)")]
    end

    subgraph Workbench ["5. Interactive Analytics Desk (app/)"]
        G1 & G2 & G4 --> APP["Streamlit Analytics Desk (app/app.py)"]
    end
```

---

## 🔍 Good First Queries

You don't need to write Python to explore the data. Once bootstrapped, query the local database directly using the **DuckDB CLI** or a Python one-liner:

### Query 1: The Mid-Table Surge (Big 6 Win Rates Drop to ~52%)
Inspect how the Premier League traditional "Big 6" win rate against the other 14 clubs dropped from ~70% to ~52% across recent seasons:

```bash
# Terminal (DuckDB CLI)
duckdb data/football.duckdb -f queries/01_mid_table_surge.sql
```
```python
# Python One-Liner
import duckdb; duckdb.connect('data/football.duckdb').sql(open('queries/01_mid_table_surge.sql').read()).show()
```

### Query 2: Eredivisie 0.72x Recruitment Haircut & Age Curve
Pull the top Dutch talent rankings normalized to Premier League physical baselines using our empirical $0.72\times$ non-penalty $xG + xA$ haircut and age curve surplus ($\mu(\text{Age}) = \beta_0 + \beta_1 \text{Age} + \beta_2 \text{Age}^2$):

```bash
# Terminal (DuckDB CLI)
duckdb data/football.duckdb -f queries/02_cross_league_haircut.sql
```
```python
# Python One-Liner
import duckdb; duckdb.connect('data/football.duckdb').sql(open('queries/02_cross_league_haircut.sql').read()).show()
```

### Query 3: European Congestion & Rest Deficit Audit
Inspect upcoming fixtures where clubs return on short turnaround ($<96\text{h}$) from UEFA Champions League or Europa League midweeks, triggering calibrated attack discounts ($0.93\times - 0.97\times$) and defensive penalties ($1.02\times - 1.06\times$):

```bash
# Terminal (DuckDB CLI)
duckdb data/football.duckdb -f queries/03_european_fatigue.sql
```
```python
# Python One-Liner
import duckdb; duckdb.connect('data/football.duckdb').sql(open('queries/03_european_fatigue.sql').read()).show()
```

---

## 🔬 Core Quantitative Engines

### 1. Dixon-Coles Low-Score Copula (`models/dixon_coles.py`)
Independent Poisson models systematically undercount low-scoring draws ($0–0, 1–1$). We apply the Dixon-Coles bivariate tau correction parameter ($\rho = -0.11$):

$$\tau(x, y) = \begin{cases}
1 - \lambda \mu \rho & \text{if } x = 0, y = 0 \\
1 + \lambda \rho & \text{if } x = 0, y = 1 \\
1 + \mu \rho & \text{if } x = 1, y = 0 \\
1 - \rho & \text{if } x = 1, y = 1 \\
1.0 & \text{otherwise}
\end{cases}$$

### 2. Cross-League Translation Haircut (`models/scouting_haircut.py`)
Direct goal/assist tallies in the Eredivisie fail to translate linearly to top-5 leagues. We apply:
- **Calibrated Translation Haircut:** $0.72\times$ applied to non-penalty $xG + xA$.
- **Quadratic Positional Age Curve:** Baseline expectation $\mu(\text{Age}) = \beta_0 + \beta_1 \text{Age} + \beta_2 \text{Age}^2$ with peak output at $26.5\text{ years}$.
- **U23 Alpha Premium:** Outperformance relative to chronological age benchmarks identifies recruitment arbitrage.

### 3. 5,000-Run Monte Carlo Season Engine (`models/monte_carlo.py`)
Simulates remaining fixtures across 5,000 full-season iterations using time-decayed Bayesian Poisson goal expectations to generate immutable gameweek-by-gameweek probabilities for:
- Title Champion %
- UEFA Champions League Qualification % (Top 4 EPL / Top 3 Eredivisie)
- Relegation %
- Regulatory points deduction stress-testing (e.g. PSR sanctions)

---

## 📂 Repository Layout

```text
football-through-data/
├── README.md                  # Institutional overview, architecture diagram, 1-minute quickstart
├── LICENSE                    # MIT License (Copyright 2026 Ed Lo)
├── pyproject.toml             # Lean package dependencies & PEP 621 configuration
├── requirements.txt           # Pip-installable pinned requirements
├── data/
│   ├── README.md              # Open data dictionary & DuckDB medallion specifications
│   ├── raw/                   # Idempotently cached multi-season CSV feeds (gitignored)
│   └── football.duckdb        # Local embedded analytical database (gitignored)
├── ingestion/                 # Idempotent raw data fetchers (zero paid APIs)
│   ├── fetch_historical.py    # Multi-season historical CSV ingestion into bronze.fixtures
│   └── fetch_upcoming.py      # Live schedule & market odds sync from football-data.co.uk
├── warehouse/                 # DuckDB Medallion DDL & views
│   ├── bronze_schema.sql      # Raw match fixtures & shot events DDL
│   ├── silver_schema.sql      # Vig-free fair odds, rest-day calculations, match features DDL
│   └── gold_schema.sql        # Prediction tracker, season snapshots, scouting rankings DDL
├── models/                    # Pure, modular statistical engines
│   ├── dixon_coles.py         # Time-decayed Poisson + tau draw copula (rho = -0.11)
│   ├── scouting_haircut.py    # 0.72x cross-league normalization & age-curve engine
│   └── monte_carlo.py         # 5,000 season simulation engine
├── app/                       # Clean Streamlit UI
│   └── app.py                 # Interactive 7-tab sports intelligence desk
├── queries/                   # "Good First Queries" (copy-paste SQL for visitors to explore)
│   ├── 01_mid_table_surge.sql
│   ├── 02_cross_league_haircut.sql
│   └── 03_european_fatigue.sql
├── scripts/                   # Operations & automation
│   ├── bootstrap_db.py        # 1-command warehouse bootstrap (builds DB in 10-20s)
│   ├── refresh_weekly.py      # Closed-loop weekly pipeline refresh
│   └── settle_match.py        # Realized score settlement and Brier calibration runner
└── tests/                     # Test suite
    ├── test_quant_models.py   # Statistical invariant & copula tests
    └── test_workbench_engines.py # Modular engine unit tests
```

---

## 🧪 Testing & Validation

Run the full unit test suite:
```bash
pytest tests/ -v
```

All 20 quantitative and pipeline unit tests run in $< 2$ seconds.

---

## ⚖️ License & Disclaimers

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.
Copyright (c) 2026 Ed Lo.

*Disclaimer: This repository is built strictly for quantitative research, statistical modeling, and open-source sports analytics. It does not provide commercial financial advice or gambling services.*

# Project Progress & Architecture Changelog

**Project**: Football Through Data  
**Database**: `data/football.duckdb`  
**Last Updated**: November 2026  

---

## 1. What We Have Built & Added

### Warehouse & Ingestion Layer
* **`football.duckdb` (Local Warehouse)**: Zero cloud costs, embedded high-performance SQL engine.
* **`ingestion/fetch_football_data.py`**:
  * Ingests 6 full seasons (`2122` through `2627`) across 4 divisions:
    * 🏴󠁧󠁢󠁥󠁮󠁧󠁿 **Premier League (`E0`)**
    * 🏴󠁧󠁢󠁥󠁮󠁧󠁿 **EFL Championship (`E1`)**
    * 🏴󠁧󠁢󠁥󠁮󠁧󠁿 **EFL League One (`E2`)**
    * 🇳🇱 **Eredivisie (`N1`)**
  * Total database volume: **9,248 completed matches**.
  * Contains official match scores, closing bookmaker consensus odds (Bet365), and native match **`HxG` / `AxG`** for the ongoing `2627` season.
* **`ingestion/fetch_eredivisie_xg.py`**:
  * Ingested **29,261 individual shot events** for the Eredivisie with exact $(x, y)$ coordinates, distance, shooter ID, assist ID, and shot $xG$.

### Silver Transformation Layer (Conformed Data)
* **`models/build_silver_layer.py`**:
  * Normalizes team naming, dates, and schema types across all 4 competitions.
  * Strips bookmaker overround/vig using proportional normalization to produce **consensus fair-market implied probabilities** (`market_p_home`, `market_p_draw`, `market_p_away`).
  * Pass-through for official continuous Expected Goals (`home_xg`, `away_xg`).
* **`models/build_fixtures_with_xg.py`**:
  * Entity-resolved cross-source join linking historical granular shot events to fixture lines.

### Gold Layer & Accuracy Tracking
* **`gold.prediction_tracker`**:
  * Pre-match predictions with Dixon-Coles $\tau$ low-score draw correction ($\rho = -0.11$).
  * Records model fair odds vs bookmaker lines, edge ($\text{EV}$), and status (`PENDING` $\rightarrow$ `SETTLED`).
  * Auto-reconciliation engine evaluates final scores and calculates match-level Brier scores.
* **`gold.season_snapshots`**:
  * Immutable gameweek-by-gameweek snapshots of projected final points, title odds, and Champions League / Promotion odds from 3,000-run Monte Carlo simulations.
* **`gold.model_accuracy_metrics`**:
  * Tracks multi-class Brier score, Log-Loss, and empirical edge realization over time.

### Modeling & Statistical Engines
* **`models/bayesian_dixon_coles.py`**:
  * Hierarchical Poisson goal expectation model in PyMC with sum-to-zero identifiability constraints.
  * Estimates latent team attack ratings ($\text{att}_i$), defense solidity ($\text{sol}_i$), baseline scoring rate ($\mu$), and home advantage ($\gamma$) with 90% HDI credible intervals.
* **`models/bayesian_time_decay.py`**:
  * Implements Dixon-Coles exponential half-life decay ($\phi^{\Delta t}$ with 365-day half-life). Weights recent form exponentially higher than older seasons to prevent stale priors.
* **`models/season_simulator.py`**:
  * Monte Carlo simulator adapted for all 4 leagues with specific promotion/relegation cutoffs (Top 4 UCL for EPL, Top 3 UCL for Eredivisie, Top 2 Auto Promotion for Championship and League One, Bottom 4 relegation for League One).
* **`models/managerial_xg_timeline.py`**:
  * Multi-season rolling $xG$, $xGA$, and $xGD$ engine (2021–2026).
  * Maps 5-season tactical shifts against verified managerial inflections (e.g. Xabi Alonso at Chelsea, Roberto De Zerbi at Spurs, Michael Carrick at Man United).
* **`scripts/refresh_weekly.py`**:
  * 1-command closed-loop refresh: ingests scores $\rightarrow$ reconciles tracker $\rightarrow$ computes Brier score $\rightarrow$ archives season snapshot $\rightarrow$ simulates rest of season.

### Web Dashboard
* **`app.py` (Streamlit)**:
  * **Tab 1: 🏆 League Standings & Projected Finish**: Live tables and projected points sorted descending down with exact numerical labels.
  * **Tab 2: 📊 Prediction Tracker**: Pre-match predictions, bookmaker odds, and rolling Brier accuracy gauge.
  * **Tab 3: 🎯 Match Simulator & Odds**: Bivariate scoreline heatmap, Over/Under 2.5, BTTS, and clear differentiation between pure Dutching arbitrage vs $+EV$ model value.
  * **Tab 4: 🧬 Tactical DNA Matrix**: 2D scatter quadrant mapping attack power vs defensive solidity.
  * **Tab 5: 📉 Managerial Turmoil & xG Timelines**: Rolling $xG$ vs $xGA$ curves with verified managerial transition lines.

---

## 2. Mathematical Foundation

1. **Poisson Likelihood**: $P(Y=k) = \frac{\lambda^k e^{-\lambda}}{k!}$ modeling rare, discrete goal events.
2. **Log-Linear Latent Skill**: $\lambda_{\text{home}} = \exp(\mu + \text{HA} + \theta^{\text{att}}_{\text{home}} + \theta^{\text{def}}_{\text{away}})$.
3. **Bayesian Shrinkage (PyMC NUTS)**: Regularizing small-sample form dips toward the league prior ($\text{Normal}(0, 1)$).
4. **Dixon-Coles $\tau$ Adjustment**: Adjusting low-scoreline independence ($0\text{-}0, 1\text{-}1$) with correlation parameter $\rho = -0.11$.

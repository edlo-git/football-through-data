# Data Warehouse & Ingestion Architecture

The **Football Through Data** analytics workbench operates on an entirely open, zero-subscription data infrastructure powered by local **DuckDB** and public-domain football telemetry.

---

## 1. Zero Paid APIs / Open Feeds Policy

The entire warehouse is bootstrapped from open, high-frequency public feeds:
- **Primary Match Fixtures & Consensus Odds**: [football-data.co.uk](https://www.football-data.co.uk/) (Curated match CSVs across Premier League, Championship, League One, and Eredivisie from 2021 to 2027).
- **Upcoming Fixture Feed & Opening Lines**: `https://www.football-data.co.uk/fixtures.csv` (Weekly rolling schedule synced directly into `silver.scheduled_fixtures`).
- **Open Event Telemetry**: Open coordinate shot distributions (normalized `[0, 1]` or yards) cross-referenced to `bronze.shot_events`.

No API tokens, rapid-api keys, or subscription credentials are required to build or query the warehouse.

---

## 2. Storage & Directory Hierarchy

```text
data/
├── README.md               # Data dictionary & storage contract (this document)
├── football.duckdb         # Embedded local DuckDB database file (gitignored)
└── raw/                    # Cached raw CSV downloads (gitignored)
    ├── premier_league_*.csv
    ├── championship_*.csv
    ├── league_one_*.csv
    └── eredivisie_*.csv
```

---

## 3. Medallion Schema Architecture

The database `football.duckdb` organizes match telemetry into three immutable medallion tiers:

### Bronze (`bronze`)
- **`bronze.fixtures`**: Direct raw ingestion from football-data feeds with raw column headers (`Div`, `Date`, `HomeTeam`, `AwayTeam`, `FTHG`, `FTAG`, `FTR`, `B365H`, `B365D`, `B365A`, etc.).
- **`bronze.upcoming_fixtures`**: Real-time incoming fixture feed with rolling bookmaker odds.
- **`bronze.shot_events`**: Shot-level spatial coordinates, body parts, and game states.

### Silver (`silver`)
- **`silver.fixtures`**: Cleaned, leakage-free historical records with standardized ISO dates (`YYYY-MM-DD`), unified club nomenclature, and de-vigged bookmaker consensus odds ($P_{\text{home}}, P_{\text{draw}}, P_{\text{away}}$).
- **`silver.scheduled_fixtures`**: Forward-looking match calendar enriched with European midweek competition tags, rest hours ($\Delta t$), and fatigue multipliers.
- **`silver.match_features`**: Rolling goal expectancy, rest windows, and home-advantage baselines.

### Gold (`gold`)
- **`gold.prediction_tracker`**: Closed-loop evaluation ledger tracking pre-match Poisson expectations, Dixon-Coles tau correction ($\rho = -0.11$), fair odds vs. market consensus, value edge flags, and settled multi-class Brier scores.
- **`gold.season_snapshots`**: Immutable gameweek-by-gameweek snapshots of 5,000-run Monte Carlo simulations (projected points, Title %, UCL qualification %, and Relegation %).
- **`gold.model_accuracy_metrics`**: Rolling performance ledger tracking Brier score calibration, log loss, and cumulative betting edge realization.
- **`gold.eredivisie_scouting_rankings`**: Player-level talent progression and age-curve baseline with the empirical $0.72\times$ Premier League non-penalty translation haircut.

---

## 4. Reproducing the Warehouse
To bootstrap the entire database from raw open feeds in under 10 seconds:
```bash
python scripts/bootstrap_db.py
```

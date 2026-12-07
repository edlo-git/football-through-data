#!/usr/bin/env python3
"""
Football Through Data — Editorial Sports Analytics Workbench
Powered by Streamlit, DuckDB (Local or Stateless Parquet Snapshots),
Time-Decayed Bayesian Ratings & Dixon-Coles Bivariate Poisson.
"""

import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Add project root to Python path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.data_loader import create_connection_context, query_df
from models.dixon_coles import remove_bookmaker_vig, simulate_dixon_coles_match

# ----------------- PAGE CONFIG & FIELD & INK DESIGN SYSTEM -----------------
st.set_page_config(
    page_title="Football Through Data",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PALETTE = {
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "border": "#E2E8F0",
    "rule": "#CBD5E1",
    "ink": "#0F172A",
    "slate": "#334155",
    "muted": "#64748B",
    "light_slate": "#94A3B8",
    "bar_muted": "#94A3B8",
    "pl_primary": "#1D4ED8",
    "pl_mid": "#3B82F6",
    "pl_soft": "#DBEAFE",
    "pl_dark": "#1E3A8A",
    "ered_primary": "#047857",
    "ered_mid": "#10B981",
    "ered_soft": "#D1FAE5",
    "ered_dark": "#064E3B",
}

PLOT_CONFIG = {"displayModeBar": False}


# ----------------- CACHED CONNECTION & QUERY HELPERS -----------------
@st.cache_resource(ttl=3600)
def get_context():
    return create_connection_context()


try:
    ctx = get_context()
except Exception as exc:
    st.error(f"Could not initialize data warehouse: {exc}")
    st.info(
        "To run locally, initialize DuckDB with:\n\n```bash\npython scripts/bootstrap_db.py\n```\n\n"
        "Or set `FTD_DATA_MODE=snapshot` to read the public Parquet snapshot bundle."
    )
    st.stop()

con = ctx["con"]
data_mode = ctx["mode"]
manifest = ctx["manifest"]


@st.cache_data(ttl=600)
def load_standings(league_name: str) -> pd.DataFrame:
    df = query_df(
        con,
        """
        SELECT
            team,
            COUNT(*) AS MP,
            CAST(SUM(w) AS INT) AS W,
            CAST(SUM(d) AS INT) AS D,
            CAST(SUM(l) AS INT) AS L,
            CAST(SUM(gf) AS INT) AS GF,
            CAST(SUM(ga) AS INT) AS GA,
            CAST(SUM(gd) AS INT) AS GD,
            CAST(SUM(pts) AS INT) AS Pts
        FROM (
            SELECT
                home_team AS team,
                CASE WHEN full_time_result = 'H' THEN 1 ELSE 0 END AS w,
                CASE WHEN full_time_result = 'D' THEN 1 ELSE 0 END AS d,
                CASE WHEN full_time_result = 'A' THEN 1 ELSE 0 END AS l,
                home_goals AS gf, away_goals AS ga, home_goals - away_goals AS gd,
                CASE WHEN full_time_result = 'H' THEN 3 WHEN full_time_result = 'D' THEN 1 ELSE 0 END AS pts
            FROM silver.fixtures
            WHERE league_name = ? AND season_code = '2627' AND home_goals IS NOT NULL
            UNION ALL
            SELECT
                away_team AS team,
                CASE WHEN full_time_result = 'A' THEN 1 ELSE 0 END AS w,
                CASE WHEN full_time_result = 'D' THEN 1 ELSE 0 END AS d,
                CASE WHEN full_time_result = 'H' THEN 1 ELSE 0 END AS l,
                away_goals AS gf, home_goals AS ga, away_goals - home_goals AS gd,
                CASE WHEN full_time_result = 'A' THEN 3 WHEN full_time_result = 'D' THEN 1 ELSE 0 END AS pts
            FROM silver.fixtures
            WHERE league_name = ? AND season_code = '2627' AND home_goals IS NOT NULL
        )
        GROUP BY team
        ORDER BY Pts DESC, GD DESC, GF DESC;
        """,
        [league_name, league_name],
    )
    df.insert(0, "Pos", range(1, len(df) + 1))
    return df


@st.cache_data(ttl=600)
def load_latest_snapshot(league_name: str) -> pd.DataFrame:
    return query_df(
        con,
        """
        WITH latest AS (
            SELECT MAX(gameweek) AS max_gw
            FROM gold.season_snapshots
            WHERE league_name = ?
        ),
        latest_dt AS (
            SELECT MAX(snapshot_date) AS max_dt
            FROM gold.season_snapshots s
            JOIN latest l ON s.gameweek = l.max_gw
            WHERE s.league_name = ?
        )
        SELECT
            s.team, s.gameweek, s.snapshot_date,
            s.banked_pts, s.exp_final_pts, s.title_prob, s.cl_prob, s.relegation_prob
        FROM gold.season_snapshots s
        JOIN latest l ON s.gameweek = l.max_gw
        JOIN latest_dt d ON s.snapshot_date = d.max_dt
        WHERE s.league_name = ?
        ORDER BY s.exp_final_pts DESC;
        """,
        [league_name, league_name, league_name],
    )


@st.cache_data(ttl=600)
def load_snapshot_history(league_name: str) -> pd.DataFrame:
    return query_df(
        con,
        """
        SELECT gameweek, team, exp_final_pts, cl_prob, title_prob
        FROM gold.season_snapshots
        WHERE league_name = ?
        QUALIFY ROW_NUMBER() OVER (PARTITION BY gameweek, team ORDER BY snapshot_date DESC) = 1
        ORDER BY gameweek ASC, exp_final_pts DESC;
        """,
        [league_name],
    )


@st.cache_data(ttl=600)
def load_team_ratings(league_name: str) -> pd.DataFrame:
    return query_df(
        con,
        """
        SELECT
            team, mu, home_adv,
            attack_power, defense_frailty, defense_solidity, net_power,
            att_hdi, def_hdi
        FROM gold.team_ratings
        WHERE league_name = ?
        ORDER BY net_power DESC;
        """,
        [league_name],
    )


@st.cache_data(ttl=600)
def load_scheduled_fixtures(league_name: str) -> pd.DataFrame:
    return query_df(
        con,
        """
        SELECT
            match_date, kickoff_time, home_team, away_team,
            b365_home_odds, b365_draw_odds, b365_away_odds
        FROM silver.scheduled_fixtures
        WHERE league_name = ?
          AND b365_home_odds IS NOT NULL
        ORDER BY match_date DESC, kickoff_time ASC, home_team ASC
        LIMIT 30;
        """,
        [league_name],
    )


@st.cache_data(ttl=600)
def load_calibration_scorecard(league_name: str) -> pd.DataFrame:
    try:
        return query_df(
            con,
            """
        WITH base AS (
            SELECT
                match_date, home_team, away_team,
                pred_p_home, pred_p_draw, pred_p_away,
                market_odds_h, market_odds_d, market_odds_a,
                actual_home_goals, actual_away_goals, actual_result,
                brier_score AS model_brier,
                CASE
                    WHEN market_odds_h > 1.0 AND market_odds_d > 1.0 AND market_odds_a > 1.0
                    THEN (1.0 / market_odds_h) + (1.0 / market_odds_d) + (1.0 / market_odds_a)
                    ELSE NULL
                END AS mkt_margin
            FROM gold.prediction_tracker
            WHERE league_name = ? AND status = 'SETTLED' AND actual_result IS NOT NULL
        )
        SELECT
            match_date, home_team, away_team,
            actual_home_goals, actual_away_goals, actual_result,
            pred_p_home, pred_p_draw, pred_p_away,
            CASE WHEN mkt_margin IS NOT NULL THEN (1.0 / market_odds_h) / mkt_margin ELSE NULL END AS mkt_p_home,
            CASE WHEN mkt_margin IS NOT NULL THEN (1.0 / market_odds_d) / mkt_margin ELSE NULL END AS mkt_p_draw,
            CASE WHEN mkt_margin IS NOT NULL THEN (1.0 / market_odds_a) / mkt_margin ELSE NULL END AS mkt_p_away,
            model_brier,
            CASE
                WHEN mkt_margin IS NOT NULL THEN
                    POWER(((1.0 / market_odds_h) / mkt_margin) - CASE WHEN actual_result = 'H' THEN 1 ELSE 0 END, 2) +
                    POWER(((1.0 / market_odds_d) / mkt_margin) - CASE WHEN actual_result = 'D' THEN 1 ELSE 0 END, 2) +
                    POWER(((1.0 / market_odds_a) / mkt_margin) - CASE WHEN actual_result = 'A' THEN 1 ELSE 0 END, 2)
                ELSE NULL
            END AS market_brier
        FROM base
        ORDER BY match_date DESC, home_team ASC;
        """,
            [league_name],
        )
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=600)
def load_fatigue_audit() -> pd.DataFrame:
    return query_df(
        con,
        """
        SELECT *
        FROM gold.european_fatigue_audit
        ORDER BY pts_oe_swing DESC;
        """,
    )


@st.cache_data(ttl=600)
def load_post_europe_matches(club: str) -> pd.DataFrame:
    return query_df(
        con,
        """
        SELECT
            match_date, season_code, opponent,
            CASE WHEN is_home = 1 THEN 'Home' ELSE 'Away' END AS venue,
            goals_scored, goals_conceded, actual_points,
            ROUND(market_xpts, 2) AS market_xpts,
            ROUND(pts_over_expected, 2) AS pts_over_expected,
            prev_comp, true_rest_days, rest_category
        FROM silver.post_europe_performance
        WHERE team = ?
        ORDER BY match_date DESC;
        """,
        [club],
    )


@st.cache_data(ttl=600)
def load_scouting_board() -> pd.DataFrame:
    return query_df(con, "SELECT * FROM gold.eredivisie_scouting_rankings;")


@st.cache_data(ttl=600)
def load_player_deep_dive(player_name: str):
    shots = query_df(
        con,
        """
        SELECT x, y, xG, isGoal, distance, angle, Bodypart, Type_of_play, season_code, Date
        FROM bronze.shot_events
        WHERE PlayerId = ?
        ORDER BY Date ASC;
        """,
        [player_name],
    )
    history = query_df(
        con,
        """
        SELECT
            season_code AS season, team_name, shots_taken, goals_scored,
            total_xg, finishing_delta_xg, chances_created, xa_created,
            epl_translated_npxg_xa, scouting_grade, form_status
        FROM silver.eredivisie_player_season_stats
        WHERE player_name = ?
        ORDER BY season ASC;
        """,
        [player_name],
    )
    return shots, history


# ----------------- EDITORIAL HTML COMPONENT HELPERS -----------------
def render_kpi_strip(items: List[Tuple[str, str, str]]) -> None:
    """Renders a clean newspaper-style 4-column hairline-divided stat strip."""
    cols_html = []
    for idx, (label, value, sub) in enumerate(items):
        border_left = f"border-left: 1px solid {PALETTE['border']};" if idx > 0 else ""
        cols_html.append(
            f'<div style="text-align:center;padding:0.45rem 0.75rem;{border_left}">'
            f'<div style="font-family:Inter,sans-serif;font-size:0.70rem;font-weight:600;'
            f'letter-spacing:0.08em;text-transform:uppercase;color:{PALETTE["muted"]};'
            f'margin-bottom:0.25rem;">{label}</div>'
            f'<div style="font-family:\'Source Serif 4\',Georgia,serif;font-size:1.65rem;'
            f'font-weight:700;color:{PALETTE["ink"]};line-height:1.15;'
            f'font-variant-numeric:tabular-nums;">{value}</div>'
            f'<div style="font-family:Inter,sans-serif;font-size:0.80rem;'
            f'color:{PALETTE["slate"]};margin-top:0.2rem;'
            f'font-variant-numeric:tabular-nums;">{sub}</div>'
            f'</div>'
        )
    grid_cols = f"repeat({len(items)}, minmax(0, 1fr))"
    html = (
        f'<div style="display:grid;grid-template-columns:{grid_cols};'
        f'border-top:1px solid {PALETTE["rule"]};border-bottom:1px solid {PALETTE["rule"]};'
        f'padding:0.7rem 0;margin:0.4rem 0 1.35rem 0;background-color:transparent;">'
        f'{"".join(cols_html)}'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def compute_non_overlapping_textpositions(xs: np.ndarray, ys: np.ndarray) -> List[str]:
    """
    Deterministically assigns per-point Plotly textposition anchors to minimize
    label overlap on dense scatter plots (e.g., Tactical DNA).
    """
    n = len(xs)
    if n == 0:
        return []
    x_span = float(np.ptp(xs)) or 1.0
    y_span = float(np.ptp(ys)) or 1.0
    nx = (xs - float(np.min(xs))) / x_span
    ny = (ys - float(np.min(ys))) / y_span

    candidates = [
        ("top center", 0.0, 0.055),
        ("bottom center", 0.0, -0.055),
        ("middle right", 0.085, 0.0),
        ("middle left", -0.085, 0.0),
        ("top right", 0.075, 0.048),
        ("top left", -0.075, 0.048),
        ("bottom right", 0.075, -0.048),
        ("bottom left", -0.075, -0.048),
    ]

    placed_labels: List[Tuple[float, float]] = []
    positions: List[str] = []

    for i in range(n):
        px_i, py_i = float(nx[i]), float(ny[i])
        best_pos = "top center"
        best_score = -1e9

        for pos_name, dx, dy in candidates:
            lx, ly = px_i + dx, py_i + dy
            # Keep labels inside plot bounds
            edge_pen = 0.0
            if lx < 0.04 or lx > 0.96:
                edge_pen += 0.35
            if ly < 0.02 or ly > 0.98:
                edge_pen += 0.35

            # Distance to all other scatter dots (aspect-adjusted: labels are wider than tall)
            min_dot_d = min(
                (np.hypot((lx - float(nx[j])) * 0.75, (ly - float(ny[j])) * 1.4) for j in range(n) if j != i),
                default=1.0,
            )
            # Distance to already-placed labels (stronger vertical separation weight)
            min_lbl_d = min(
                (np.hypot((lx - ox) * 0.65, (ly - oy) * 1.6) for ox, oy in placed_labels),
                default=1.0,
            )
            score = min(min_dot_d, min_lbl_d) - edge_pen
            if score > best_score:
                best_score = score
                best_pos = pos_name
                best_xy = (lx, ly)

        positions.append(best_pos)
        placed_labels.append(best_xy)

    return positions


def render_section_header(title: str, subtitle: str) -> None:
    html = (
        f'<div style="margin-bottom:0.65rem;">'
        f'<div style="font-family:\'Source Serif 4\',Georgia,serif;font-size:1.28rem;'
        f'font-weight:700;color:{PALETTE["ink"]};line-height:1.25;">{title}</div>'
        f'<div style="font-family:Inter,sans-serif;font-size:0.84rem;'
        f'color:{PALETTE["muted"]};margin-top:0.15rem;">{subtitle}</div>'
        f'</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


# ----------------- TOP EDITORIAL MASTHEAD & LEAGUE TOGGLE -----------------
head_left, head_right = st.columns([3.0, 1.2], vertical_alignment="center")

with head_right:
    league_choice = st.segmented_control(
        "League",
        options=["Premier League", "Eredivisie"],
        default="Premier League",
        label_visibility="collapsed",
    )
    if league_choice is None:
        league_choice = "Premier League"

selected_league = "premier_league" if league_choice == "Premier League" else "eredivisie"
is_pl = selected_league == "premier_league"
accent_primary = PALETTE["pl_primary"] if is_pl else PALETTE["ered_primary"]
accent_mid = PALETTE["pl_mid"] if is_pl else PALETTE["ered_mid"]
accent_dark = PALETTE["pl_dark"] if is_pl else PALETTE["ered_dark"]
accent_cmap = "Blues" if is_pl else "Greens"
league_title = "Premier League" if is_pl else "Eredivisie"

latest_dt = manifest.get("latest_match_dates", {}).get(selected_league, "—")
latest_gw = manifest.get("latest_gameweeks", {}).get(selected_league, "—")
mode_tag = "Local DuckDB" if data_mode == "local" else "Parquet Snapshot"

# Inject broadsheet CSS (dynamic accent color per active league)
st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,600;8..60,700;8..60,800&display=swap');

        /* Hide default Streamlit chrome & sidebar */
        header[data-testid="stHeader"],
        #MainMenu,
        footer,
        section[data-testid="stSidebar"],
        div[data-testid="collapsedControl"] {{
            display: none !important;
        }}

        .stApp {{
            background-color: {PALETTE["bg"]};
            color: {PALETTE["ink"]};
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            font-variant-numeric: tabular-nums;
        }}

        .block-container {{
            max-width: 1180px !important;
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
        }}

        /* Editorial underline tabs */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 2rem;
            border-bottom: 1px solid {PALETTE["rule"]};
            padding-bottom: 0;
            margin-bottom: 1.1rem;
            background: transparent;
        }}
        .stTabs [data-baseweb="tab"] {{
            font-family: 'Inter', sans-serif;
            font-size: 0.95rem;
            font-weight: 500;
            color: {PALETTE["muted"]};
            padding: 0.55rem 0.1rem;
            border-bottom: 2.5px solid transparent;
            background: transparent !important;
        }}
        .stTabs [aria-selected="true"] {{
            color: {PALETTE["ink"]} !important;
            font-weight: 700 !important;
            border-bottom: 2.5px solid {accent_primary} !important;
        }}
        .stTabs [data-baseweb="tab-highlight"] {{
            background-color: {accent_primary} !important;
            height: 2.5px !important;
        }}

        /* Clean white editorial containers for bordered blocks */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]} !important;
            border-radius: 8px !important;
            padding: 1rem 1.15rem !important;
        }}

        /* Active segmented control pill matches league accent */
        button[kind="segmented_controlActive"] {{
            background-color: {accent_primary} !important;
            border-color: {accent_primary} !important;
            color: #FFFFFF !important;
        }}

        /* Footer */
        .ftd-footer {{
            margin-top: 2.25rem;
            padding-top: 1rem;
            border-top: 1px solid {PALETTE["rule"]};
            color: {PALETTE["muted"]};
            font-size: 0.80rem;
            line-height: 1.55;
            text-align: center;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

with head_left:
    st.markdown(
        f'<div style="font-family:\'Source Serif 4\',Georgia,serif;font-size:2.05rem;'
        f'font-weight:800;letter-spacing:-0.015em;color:{PALETTE["ink"]};line-height:1.1;">'
        f'FOOTBALL THROUGH DATA</div>'
        f'<div style="font-family:Inter,sans-serif;font-size:0.88rem;color:{PALETTE["slate"]};margin-top:0.25rem;">'
        f'By <a href="https://www.linkedin.com/in/edlo1/" target="_blank" '
        f'style="color:{PALETTE["ink"]};font-weight:600;text-decoration:underline;text-underline-offset:2px;">Ed Lo</a>'
        f' &nbsp;·&nbsp; Local-first Bayesian football analytics &nbsp;·&nbsp; '
        f'Updated <strong>{latest_dt}</strong> &nbsp;·&nbsp; GW {latest_gw} &nbsp;·&nbsp; '
        f'<span style="color:{PALETTE["muted"]};">{mode_tag}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

# ----------------- MAIN 4-TAB NAVIGATION (ZERO EMOJIS) -----------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["Standings", "Match Simulator", "European Fatigue", "Talent Lab"]
)


# ================= TAB 1: STANDINGS & PROJECTIONS =================
with tab1:
    standings_df = load_standings(selected_league)
    sim_df = load_latest_snapshot(selected_league)
    ratings_df = load_team_ratings(selected_league)

    if standings_df.empty or sim_df.empty:
        st.warning(
            f"No 2026/27 standings or snapshots found for {league_title}. "
            "Run `python scripts/refresh_weekly.py` locally to populate snapshots."
        )
    else:
        merged = standings_df.merge(
            sim_df[["team", "exp_final_pts", "title_prob", "cl_prob", "relegation_prob"]],
            on="team",
            how="left",
        )

        ucl_cutoff = 4 if is_pl else 3
        target_name = f"UCL Top {ucl_cutoff}"
        target_col = "UCL %"
        total_fixtures = 38 if is_pl else 34

        leader = standings_df.iloc[0]
        top_fav = sim_df.sort_values("title_prob", ascending=False).iloc[0]

        render_kpi_strip(
            [
                ("Table Leader", str(leader["team"]), f"{int(leader['Pts'])} pts"),
                ("Model Title Favorite", str(top_fav["team"]), f"{float(top_fav['title_prob']):.1f}% title prob"),
                ("Qualification Target", target_name, "5,000 Monte Carlo sims"),
                ("Season Progress", f"{int(leader['MP'])} / {total_fixtures}", "matches played"),
            ]
        )

        # Primary 60 / 40 Broadsheet Row
        col_tbl, col_chart = st.columns([1.35, 1.0], gap="medium")

        with col_tbl:
            with st.container(border=True):
                render_section_header(
                    f"{league_title} Standings & Monte Carlo Projections",
                    "Live 2026/27 table paired with time-decayed Bayesian end-of-season simulations.",
                )
                display_tbl = merged[
                    [
                        "Pos", "team", "MP", "GD", "Pts",
                        "exp_final_pts", "title_prob", "cl_prob", "relegation_prob",
                    ]
                ].rename(
                    columns={
                        "team": "Club",
                        "exp_final_pts": "Proj Pts",
                        "title_prob": "Title %",
                        "cl_prob": target_col,
                        "relegation_prob": "Rel %",
                    }
                )
                if is_pl:
                    display_tbl["Club"] = display_tbl["Club"].replace({"Man City": "Man City*"})
                st.dataframe(
                    display_tbl.style.format(
                        {
                            "GD": "{:+d}",
                            "Proj Pts": "{:.1f}",
                            "Title %": "{:.1f}%",
                            target_col: "{:.1f}%",
                            "Rel %": "{:.1f}%",
                        }
                    )
                    .background_gradient(subset=["Title %"], cmap=accent_cmap, vmin=0, vmax=100)
                    .background_gradient(subset=[target_col], cmap=accent_cmap, vmin=0, vmax=100)
                    .background_gradient(subset=["Rel %"], cmap="Greys", vmin=0, vmax=100),
                    width="stretch",
                    hide_index=True,
                    height=520,
                )
                if is_pl:
                    st.markdown(
                        f'<div style="font-size:0.78rem;color:{PALETTE["muted"]};margin-top:0.4rem;">'
                        f'* Projections assume zero points deduction; pending Premier League disciplinary proceedings.'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        with col_chart:
            with st.container(border=True):
                render_section_header(
                    "Champions League Qualification (%)",
                    f"Top-{ucl_cutoff} finish probability · 5,000 simulations",
                )
                sorted_ucl = merged.sort_values("cl_prob", ascending=False).head(12).reset_index(drop=True)
                if is_pl:
                    sorted_ucl["team"] = sorted_ucl["team"].replace({"Man City": "Man City*"})
                bar_colors = [
                    accent_primary if i < ucl_cutoff else PALETTE["bar_muted"]
                    for i in range(len(sorted_ucl))
                ]
                fig_cl = go.Figure(
                    go.Bar(
                        y=sorted_ucl["team"],
                        x=sorted_ucl["cl_prob"],
                        orientation="h",
                        marker_color=bar_colors,
                        text=[f"{v:.1f}%" for v in sorted_ucl["cl_prob"]],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                # Dashed Top-4 / Top-3 qualification cutoff line
                fig_cl.add_hline(
                    y=ucl_cutoff - 0.5,
                    line_dash="dot",
                    line_color=PALETTE["slate"],
                    line_width=1.2,
                )
                fig_cl.update_layout(
                    height=520,
                    plot_bgcolor=PALETTE["card"],
                    paper_bgcolor=PALETTE["card"],
                    font=dict(family="Inter, sans-serif", size=12, color=PALETTE["ink"]),
                    margin=dict(l=8, r=56, t=8, b=24),
                    yaxis=dict(autorange="reversed", title=None, showgrid=False),
                    xaxis=dict(
                        range=[0, 114],
                        title=None,
                        showgrid=True,
                        gridcolor=PALETTE["border"],
                        ticksuffix="%",
                    ),
                )
                st.plotly_chart(fig_cl, width="stretch", config=PLOT_CONFIG)

        # Secondary Broadsheet Row: Tactical DNA + Weekly Qualification Trajectory
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        col_dna, col_traj = st.columns([1.15, 1.0], gap="medium")

        with col_dna:
            if not ratings_df.empty:
                with st.container(border=True):
                    render_section_header(
                        f"Tactical DNA: Attack vs. Defense ({league_title})",
                        "Time-decayed Bayesian Poisson ratings centered around 0.0 (top-right = strongest).",
                    )
                    active_teams = set(standings_df["team"].tolist())
                    active_ratings = ratings_df[ratings_df["team"].isin(active_teams)].copy().reset_index(drop=True)
                    text_positions = compute_non_overlapping_textpositions(
                        active_ratings["defense_solidity"].to_numpy(dtype=float),
                        active_ratings["attack_power"].to_numpy(dtype=float),
                    )
                    fig_dna = px.scatter(
                        active_ratings,
                        x="defense_solidity",
                        y="attack_power",
                        text="team",
                        color="net_power",
                        color_continuous_scale=accent_cmap,
                        hover_data={"att_hdi": True, "def_hdi": True, "net_power": ":.3f"},
                        labels={
                            "defense_solidity": "Defensive Solidity",
                            "attack_power": "Attack Strength",
                            "net_power": "Net Power",
                        },
                    )
                    fig_dna.add_hline(y=0, line_dash="dash", line_color=PALETTE["rule"], line_width=1)
                    fig_dna.add_vline(x=0, line_dash="dash", line_color=PALETTE["rule"], line_width=1)
                    fig_dna.update_traces(
                        marker=dict(size=10, line=dict(width=1, color=PALETTE["ink"])),
                        textposition=text_positions,
                        textfont=dict(size=10, color=PALETTE["ink"]),
                        cliponaxis=False,
                    )
                    x_min, x_max = float(active_ratings["defense_solidity"].min()), float(active_ratings["defense_solidity"].max())
                    y_min, y_max = float(active_ratings["attack_power"].min()), float(active_ratings["attack_power"].max())
                    x_pad = max((x_max - x_min) * 0.16, 0.06)
                    y_pad = max((y_max - y_min) * 0.16, 0.06)
                    fig_dna.update_layout(
                        height=440,
                        plot_bgcolor=PALETTE["card"],
                        paper_bgcolor=PALETTE["card"],
                        font=dict(family="Inter, sans-serif", size=11, color=PALETTE["ink"]),
                        coloraxis_showscale=False,
                        margin=dict(l=16, r=24, t=16, b=24),
                        xaxis=dict(range=[x_min - x_pad, x_max + x_pad], gridcolor=PALETTE["border"], zeroline=False),
                        yaxis=dict(range=[y_min - y_pad, y_max + y_pad], gridcolor=PALETTE["border"], zeroline=False),
                    )
                    st.plotly_chart(fig_dna, width="stretch", config=PLOT_CONFIG)

        with col_traj:
            snaps_hist = load_snapshot_history(selected_league)
            if not snaps_hist.empty and snaps_hist["gameweek"].nunique() > 1:
                with st.container(border=True):
                    render_section_header(
                        "Qualification Trajectory Across Gameweeks",
                        f"Top 6 {target_name} contenders tracked via immutable weekly snapshots.",
                    )
                    top6 = sim_df.head(6)["team"].tolist()
                    snaps_top6 = snaps_hist[snaps_hist["team"].isin(top6)]
                    fig_hist = px.line(
                        snaps_top6,
                        x="gameweek",
                        y="cl_prob",
                        color="team",
                        markers=True,
                        color_discrete_sequence=[
                            PALETTE["pl_primary"],
                            PALETTE["ered_primary"],
                            PALETTE["pl_mid"],
                            PALETTE["ered_mid"],
                            PALETTE["slate"],
                            PALETTE["light_slate"],
                        ],
                        labels={"gameweek": "Gameweek", "cl_prob": f"{target_name} (%)", "team": ""},
                    )
                    fig_hist.update_layout(
                        height=410,
                        plot_bgcolor=PALETTE["card"],
                        paper_bgcolor=PALETTE["card"],
                        font=dict(family="Inter, sans-serif", size=11, color=PALETTE["ink"]),
                        margin=dict(l=16, r=16, t=12, b=24),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                        xaxis=dict(dtick=1, gridcolor=PALETTE["border"]),
                        yaxis=dict(range=[0, 106], gridcolor=PALETTE["border"], ticksuffix="%"),
                    )
                    st.plotly_chart(fig_hist, width="stretch", config=PLOT_CONFIG)


# ================= TAB 2: MATCH SIMULATOR =================
with tab2:
    ratings_df = load_team_ratings(selected_league)
    standings_df = load_standings(selected_league)
    sched_df = load_scheduled_fixtures(selected_league)

    if ratings_df.empty:
        st.warning("Pre-computed team ratings are not available yet. Run `scripts/refresh_weekly.py`.")
    else:
        current_teams = set(standings_df["team"].tolist()) if not standings_df.empty else set(ratings_df["team"].tolist())
        rated_current = sorted([t for t in ratings_df["team"].tolist() if t in current_teams])
        teams_list = rated_current if len(rated_current) >= 2 else sorted(ratings_df["team"].tolist())

        default_h = "Arsenal" if "Arsenal" in teams_list else ("Feyenoord" if "Feyenoord" in teams_list else teams_list[0])
        default_a = "Man City" if "Man City" in teams_list else ("Ajax" if "Ajax" in teams_list else teams_list[1])

        # Compact inline matchup controls
        selected_sched_row = None
        ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.6, 1.0, 1.0, 1.0])
        with ctrl1:
            valid_sched = (
                sched_df[sched_df["home_team"].isin(teams_list) & sched_df["away_team"].isin(teams_list)].copy()
                if not sched_df.empty
                else pd.DataFrame()
            )
            labels = [
                f"{r['match_date']} · {r['home_team']} vs {r['away_team']}"
                for _, r in valid_sched.iterrows()
            ] if not valid_sched.empty else []
            chosen_label = st.selectbox(
                "Official Fixture (Optional)",
                ["Custom Matchup"] + labels,
                index=0,
            )
            if chosen_label != "Custom Matchup" and labels:
                selected_sched_row = valid_sched.iloc[labels.index(chosen_label)]
                default_h = selected_sched_row["home_team"]
                default_a = selected_sched_row["away_team"]

        with ctrl2:
            home_team = st.selectbox("Home Team", teams_list, index=teams_list.index(default_h))
        with ctrl3:
            avail_away = [t for t in teams_list if t != home_team]
            a_idx = avail_away.index(default_a) if default_a in avail_away else 0
            away_team = st.selectbox("Away Team", avail_away, index=a_idx)
        with ctrl4:
            rho_param = st.slider(
                "Draw Copula (ρ)",
                min_value=-0.25,
                max_value=0.0,
                value=-0.11,
                step=0.01,
                help="Dixon-Coles low-score correlation adjustment (baseline: -0.11).",
            )

        r_home = ratings_df[ratings_df["team"] == home_team].iloc[0]
        r_away = ratings_df[ratings_df["team"] == away_team].iloc[0]

        mu = float(r_home["mu"])
        home_adv = float(r_home["home_adv"])
        lh = float(np.exp(mu + home_adv + float(r_home["attack_power"]) + float(r_away["defense_frailty"])))
        la = float(np.exp(mu + float(r_away["attack_power"]) + float(r_home["defense_frailty"])))

        match_sim = simulate_dixon_coles_match(lh, la, rho=rho_param, max_goals=8)

        # Parameterized lookup for Bet365 reference odds
        book_h = book_d = book_a = 0.0
        if (
            selected_sched_row is not None
            and selected_sched_row["home_team"] == home_team
            and selected_sched_row["away_team"] == away_team
        ):
            book_h = float(selected_sched_row["b365_home_odds"])
            book_d = float(selected_sched_row["b365_draw_odds"])
            book_a = float(selected_sched_row["b365_away_odds"])
        else:
            mkt_df = query_df(
                con,
                """
                SELECT b365_home_odds, b365_draw_odds, b365_away_odds
                FROM silver.scheduled_fixtures
                WHERE league_name = ? AND home_team = ? AND away_team = ?
                  AND b365_home_odds IS NOT NULL
                ORDER BY match_date DESC
                LIMIT 1;
                """,
                [selected_league, home_team, away_team],
            )
            if not mkt_df.empty:
                book_h = float(mkt_df["b365_home_odds"].iloc[0])
                book_d = float(mkt_df["b365_draw_odds"].iloc[0])
                book_a = float(mkt_df["b365_away_odds"].iloc[0])

        has_mkt = book_h > 1.0 and book_d > 1.0 and book_a > 1.0
        if has_mkt:
            mkt_ph, mkt_pd, mkt_pa, mkt_vig = remove_bookmaker_vig(book_h, book_d, book_a)
            diff_h = match_sim["p_home"] - mkt_ph
            diff_d = match_sim["p_draw"] - mkt_pd
            diff_a = match_sim["p_away"] - mkt_pa
        else:
            mkt_ph = mkt_pd = mkt_pa = mkt_vig = 0.0
            diff_h = diff_d = diff_a = 0.0

        # Editorial Matchup Summary Strip + Stacked 1X2 Bar
        p_h_pct = match_sim["p_home"] * 100
        p_d_pct = match_sim["p_draw"] * 100
        p_a_pct = match_sim["p_away"] * 100
        mkt_note = (
            f" · Bet365 ref: {book_h:.2f} / {book_d:.2f} / {book_a:.2f} (overround {mkt_vig:.1%})"
            if has_mkt
            else ""
        )

        st.markdown(
            f"""
            <div style="background: {PALETTE['card']}; border: 1px solid {PALETTE['border']};
                        border-radius: 8px; padding: 1.15rem 1.35rem; margin: 0.65rem 0 1rem 0;">
                <div style="font-family: 'Source Serif 4', Georgia, serif; font-size: 1.45rem;
                            font-weight: 700; color: {PALETTE['ink']};">
                    {home_team} vs. {away_team}
                </div>
                <div style="display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem;
                            font-family: 'Inter', sans-serif; font-size: 0.90rem; color: {PALETTE['ink']};
                            margin: 0.55rem 0 0.45rem 0;">
                    <span><strong>{home_team}</strong> {p_h_pct:.1f}% <span style="color:{PALETTE['muted']};">(Fair {match_sim['fair_odds_h']:.2f})</span></span>
                    <span><strong>Draw</strong> {p_d_pct:.1f}% <span style="color:{PALETTE['muted']};">(Fair {match_sim['fair_odds_d']:.2f})</span></span>
                    <span><strong>{away_team}</strong> {p_a_pct:.1f}% <span style="color:{PALETTE['muted']};">(Fair {match_sim['fair_odds_a']:.2f})</span></span>
                </div>
                <div style="display: flex; width: 100%; height: 14px; border-radius: 4px; overflow: hidden;">
                    <div style="width: {p_h_pct:.2f}%; background: {accent_primary};"></div>
                    <div style="width: {p_d_pct:.2f}%; background: {PALETTE['rule']};"></div>
                    <div style="width: {p_a_pct:.2f}%; background: {PALETTE['slate']};"></div>
                </div>
                <div style="text-align: center; font-size: 0.84rem; color: {PALETTE['slate']}; margin-top: 0.45rem;">
                    <strong>{lh:.2f} xG</strong> vs. <strong>{la:.2f} xG</strong>
                    <span style="color: {PALETTE['muted']};">&nbsp;·&nbsp; Dixon-Coles ρ = {rho_param:.2f}{mkt_note}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Two-column Matrix + Derivative Markets
        c_mat, c_der = st.columns([1.05, 1.0], gap="medium")

        with c_mat:
            with st.container(border=True):
                render_section_header(
                    "Dixon-Coles Scoreline Probability Matrix",
                    f"Exact bivariate scoreline probabilities (%) · {home_team} (rows) vs. {away_team} (columns)",
                )
                score_matrix = match_sim["joint_matrix"][:6, :6] * 100
                fig_heat = px.imshow(
                    score_matrix,
                    labels=dict(x=f"{away_team} Goals", y=f"{home_team} Goals", color="Prob (%)"),
                    x=[str(i) for i in range(6)],
                    y=[str(i) for i in range(6)],
                    color_continuous_scale=accent_cmap,
                    text_auto=".1f",
                    aspect="auto",
                )
                fig_heat.update_traces(xgap=2, ygap=2, texttemplate="%{z:.1f}%")
                fig_heat.update_layout(
                    height=380,
                    plot_bgcolor=PALETTE["card"],
                    paper_bgcolor=PALETTE["card"],
                    font=dict(family="Inter, sans-serif", size=12, color=PALETTE["ink"]),
                    coloraxis_showscale=False,
                    margin=dict(l=16, r=16, t=10, b=20),
                )
                st.plotly_chart(fig_heat, width="stretch", config=PLOT_CONFIG)

        with c_der:
            with st.container(border=True):
                render_section_header(
                    "Outcome & Derivative Markets",
                    "Model fair probabilities and implied decimal odds (no bookmaker margin).",
                )
                prob_df = pd.DataFrame(
                    {
                        "Market": [
                            f"{home_team} Win",
                            "Draw",
                            f"{away_team} Win",
                            "Over 2.5 Goals",
                            "Under 2.5 Goals",
                            "Both Teams Score",
                        ],
                        "Model %": [
                            p_h_pct,
                            p_d_pct,
                            p_a_pct,
                            match_sim["p_over25"] * 100,
                            match_sim["p_under25"] * 100,
                            match_sim["p_btts"] * 100,
                        ],
                        "Fair Odds": [
                            match_sim["fair_odds_h"],
                            match_sim["fair_odds_d"],
                            match_sim["fair_odds_a"],
                            round(1.0 / match_sim["p_over25"], 2) if match_sim["p_over25"] > 0 else 0.0,
                            round(1.0 / match_sim["p_under25"], 2) if match_sim["p_under25"] > 0 else 0.0,
                            round(1.0 / match_sim["p_btts"], 2) if match_sim["p_btts"] > 0 else 0.0,
                        ],
                        "Vig-Free Mkt": [
                            f"{mkt_ph*100:.1f}%" if has_mkt else "—",
                            f"{mkt_pd*100:.1f}%" if has_mkt else "—",
                            f"{mkt_pa*100:.1f}%" if has_mkt else "—",
                            "—",
                            "—",
                            "—",
                        ],
                        "Model vs Mkt": [
                            f"{diff_h:+.1%}" if has_mkt else "—",
                            f"{diff_d:+.1%}" if has_mkt else "—",
                            f"{diff_a:+.1%}" if has_mkt else "—",
                            "—",
                            "—",
                            "—",
                        ],
                    }
                )
                fig_bar = go.Figure(
                    go.Bar(
                        x=prob_df["Market"],
                        y=prob_df["Model %"],
                        marker_color=accent_primary,
                        text=[f"{v:.1f}%" for v in prob_df["Model %"]],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                fig_bar.update_layout(
                    height=225,
                    plot_bgcolor=PALETTE["card"],
                    paper_bgcolor=PALETTE["card"],
                    font=dict(family="Inter, sans-serif", size=11, color=PALETTE["ink"]),
                    margin=dict(l=12, r=12, t=26, b=16),
                    yaxis=dict(range=[0, 114], gridcolor=PALETTE["border"], ticksuffix="%", title=None),
                    xaxis=dict(title=None),
                )
                st.plotly_chart(fig_bar, width="stretch", config=PLOT_CONFIG)

                st.dataframe(
                    prob_df.style.format({"Model %": "{:.1f}%", "Fair Odds": "{:.2f}"}),
                    width="stretch",
                    hide_index=True,
                    height=248,
                )

        # Compact Model Calibration Scorecard (Model vs. Vig-Free Market Brier)
        cal_df = load_calibration_scorecard(selected_league)
        if not cal_df.empty:
            st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
            with st.container(border=True):
                render_section_header(
                    f"Model Calibration Scorecard ({league_title})",
                    "Out-of-sample pre-match predictions graded automatically against settled results (lower Brier = better; 0.667 = uniform guess).",
                )
                n_settled = len(cal_df)
                model_brier_avg = float(cal_df["model_brier"].mean())
                valid_mkt = cal_df["market_brier"].dropna()
                mkt_brier_avg = float(valid_mkt.mean()) if not valid_mkt.empty else None
                brier_gap = (model_brier_avg - mkt_brier_avg) if mkt_brier_avg is not None else None
                mkt_str = f"{mkt_brier_avg:.3f}" if mkt_brier_avg is not None else "—"
                gap_str = f"{brier_gap:+.3f} vs market" if brier_gap is not None else "benchmark"

                render_kpi_strip(
                    [
                        ("Settled Predictions", f"{n_settled}", "locked pre-match"),
                        ("Model Brier Score", f"{model_brier_avg:.3f}", gap_str),
                        ("Market Consensus Brier", mkt_str, "vig-free Bet365"),
                        ("Uniform Baseline", "0.667", "33% / 33% / 33%"),
                    ]
                )

                with st.expander(f"Inspect Recent Settled Predictions ({n_settled} matches)"):
                    recent = cal_df.head(25).copy()
                    recent["Score"] = (
                        recent["actual_home_goals"].fillna(0).astype(int).astype(str)
                        + "–"
                        + recent["actual_away_goals"].fillna(0).astype(int).astype(str)
                    )
                    recent["Match"] = recent["home_team"] + " vs. " + recent["away_team"]
                    recent["Model (H/D/A)"] = (
                        (recent["pred_p_home"] * 100).round(0).astype(int).astype(str)
                        + "% / "
                        + (recent["pred_p_draw"] * 100).round(0).astype(int).astype(str)
                        + "% / "
                        + (recent["pred_p_away"] * 100).round(0).astype(int).astype(str)
                        + "%"
                    )
                    st.dataframe(
                        recent[["match_date", "Match", "Score", "actual_result", "Model (H/D/A)", "model_brier", "market_brier"]]
                        .rename(
                            columns={
                                "match_date": "Date",
                                "actual_result": "Res",
                                "model_brier": "Model Brier",
                                "market_brier": "Market Brier",
                            }
                        )
                        .style.format({"Model Brier": "{:.3f}", "Market Brier": "{:.3f}"}, na_rep="—"),
                        width="stretch",
                        hide_index=True,
                        height=300,
                    )


# ================= TAB 3: EUROPEAN FATIGUE AUDIT =================
with tab3:
    audit_df = load_fatigue_audit()
    if audit_df.empty:
        st.warning("European fatigue audit table is empty. Run `python models/build_post_europe_audit.py`.")
    else:
        total_post_eu = int(audit_df["n_post_europe"].sum())
        total_full = int(audit_df["n_full_rest"].sum())
        weighted_swing = float(np.average(audit_df["pts_oe_swing"], weights=audit_df["n_post_europe"]))

        render_kpi_strip(
            [
                ("Clubs Audited", f"{len(audit_df)}", "active European seasons"),
                ("Post-Europe Matches", f"{total_post_eu}", "true rest ≤ 4 days"),
                ("Full-Rest Baseline", f"{total_full}", "true rest ≥ 6 days"),
                ("Weighted Pts − xPts Swing", f"{weighted_swing:+.2f}", "post-Europe vs. full rest"),
            ]
        )

        col_fat_chart, col_fat_tbl = st.columns([1.0, 1.2], gap="medium")

        with col_fat_chart:
            with st.container(border=True):
                render_section_header(
                    "European Fixture Fatigue Audit (2021–2025)",
                    "Opponent-adjusted Points Over Expected swing (Post-Europe ≤4d vs. Full Rest). Forest Emerald = resilient; Cool Slate = fatigued.",
                )
                chart_df = audit_df.sort_values("pts_oe_swing", ascending=False).reset_index(drop=True)
                bar_colors = [
                    PALETTE["ered_primary"] if v >= 0 else PALETTE["muted"]
                    for v in chart_df["pts_oe_swing"]
                ]
                min_x = float(chart_df["pts_oe_swing"].min())
                max_x = float(chart_df["pts_oe_swing"].max())
                fig_fat = go.Figure(
                    go.Bar(
                        y=chart_df["club"],
                        x=chart_df["pts_oe_swing"],
                        orientation="h",
                        marker_color=bar_colors,
                        text=[f"{v:+.2f}" for v in chart_df["pts_oe_swing"]],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                fig_fat.add_vline(x=0, line_color=PALETTE["ink"], line_width=1.2)
                fig_fat.update_layout(
                    height=430,
                    plot_bgcolor=PALETTE["card"],
                    paper_bgcolor=PALETTE["card"],
                    font=dict(family="Inter, sans-serif", size=12, color=PALETTE["ink"]),
                    margin=dict(l=12, r=44, t=12, b=24),
                    xaxis=dict(
                        range=[min_x - 0.14, max_x + 0.14],
                        title="Points Over Expected Swing",
                        gridcolor=PALETTE["border"],
                        zeroline=False,
                    ),
                    yaxis=dict(autorange="reversed", title=None, showgrid=False),
                )
                st.plotly_chart(fig_fat, width="stretch", config=PLOT_CONFIG)

        with col_fat_tbl:
            with st.container(border=True):
                render_section_header(
                    "Audited Club-Level Summary",
                    "Cross-referenced against 477 verified UEFA (UCL/UEL/UECL) fixtures.",
                )
                display_audit = audit_df[
                    [
                        "club", "n_post_europe", "n_full_rest",
                        "ppg_post_europe", "ppg_full_rest", "ppg_swing",
                        "pts_oe_swing", "gd_oe_swing",
                    ]
                ].rename(
                    columns={
                        "club": "Club",
                        "n_post_europe": "N (EU)",
                        "n_full_rest": "N (Full)",
                        "ppg_post_europe": "PPG (EU)",
                        "ppg_full_rest": "PPG (Full)",
                        "ppg_swing": "PPG Δ",
                        "pts_oe_swing": "Adj Pts Δ",
                        "gd_oe_swing": "Adj GD Δ",
                    }
                )
                st.dataframe(
                    display_audit.style.format(
                        {
                            "PPG (EU)": "{:.2f}",
                            "PPG (Full)": "{:.2f}",
                            "PPG Δ": "{:+.2f}",
                            "Adj Pts Δ": "{:+.2f}",
                            "Adj GD Δ": "{:+.2f}",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                    height=430,
                )

        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
        with st.expander("Inspect Match-Level Post-Europe Ledger by Club"):
            chosen_club = st.selectbox("Select Club", audit_df["club"].tolist(), index=0)
            club_matches = load_post_europe_matches(chosen_club)
            st.dataframe(club_matches, width="stretch", hide_index=True, height=300)


# ================= TAB 4: EREDIVISIE TALENT LAB (2021-2025) =================
with tab4:
    scouting_board = load_scouting_board()
    if scouting_board.empty:
        st.warning("Scouting rankings not populated yet. Run `python models/eredivisie_progression.py`.")
    else:
        render_kpi_strip(
            [
                ("Player-Season Profiles", f"{len(scouting_board):,}", "2021/22 – 2024/25 study"),
                ("U23 Breakout Stars", f"{int(scouting_board['is_u23_breakout'].sum())}", "npxG+xA ≥ 10 & age ≤ 23"),
                ("Empirical Peak Age", "26.5 yrs", "quadratic output curve"),
                ("EPL Translation Haircut", "0.72×", "calibrated cross-league discount"),
            ]
        )

        fc1, fc2, fc3 = st.columns([1.6, 1.2, 0.8], vertical_alignment="bottom")
        with fc1:
            roles_all = sorted(scouting_board["player_role"].dropna().unique().tolist())
            role_filter = st.multiselect("Tactical Role", options=roles_all, default=roles_all)
        with fc2:
            age_range = st.slider("Age Range", min_value=17, max_value=36, value=(18, 25))
        with fc3:
            u23_only = st.checkbox("U23 Breakouts Only", value=False)

        filtered = scouting_board[
            (scouting_board["player_role"].isin(role_filter))
            & (scouting_board["age"] >= age_range[0])
            & (scouting_board["age"] <= age_range[1])
        ].copy()
        if u23_only:
            filtered = filtered[filtered["is_u23_breakout"] == True]  # noqa: E712

        p1, p2 = st.columns(2, gap="medium")
        with p1:
            with st.container(border=True):
                render_section_header(
                    "Career Age Curve vs. Non-Penalty Output",
                    "Dashed curve marks the empirical population baseline peaking at age 26.5.",
                )
                ages_eval = np.linspace(18, 34, 100)
                curve_eval = -0.065 * (ages_eval - 26.5) ** 2 + 13.8
                fig_age = px.scatter(
                    filtered,
                    x="age",
                    y="total_npxg_plus_xa",
                    color="player_role",
                    size="shots_taken",
                    hover_name="player_name",
                    hover_data={
                        "historical_eredivisie_club": True,
                        "current_club_2026": True,
                        "season": True,
                        "goals_scored": True,
                        "scouting_grade": True,
                    },
                    labels={"age": "Age", "total_npxg_plus_xa": "npxG + xA", "player_role": ""},
                    color_discrete_map={
                        "Striker / Finisher": PALETTE["pl_primary"],
                        "Playmaker / Creator": PALETTE["ered_primary"],
                        "Dual Threat (Winger/Forward)": PALETTE["slate"],
                    },
                )
                fig_age.add_trace(
                    go.Scatter(
                        x=ages_eval,
                        y=curve_eval,
                        mode="lines",
                        name="Age Curve (Peak 26.5)",
                        line=dict(color=PALETTE["ered_dark"], width=2, dash="dash"),
                    )
                )
                fig_age.update_layout(
                    height=380,
                    plot_bgcolor=PALETTE["card"],
                    paper_bgcolor=PALETTE["card"],
                    font=dict(family="Inter, sans-serif", size=11, color=PALETTE["ink"]),
                    margin=dict(l=12, r=12, t=12, b=20),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                    xaxis=dict(gridcolor=PALETTE["border"]),
                    yaxis=dict(gridcolor=PALETTE["border"]),
                )
                st.plotly_chart(fig_age, width="stretch", config=PLOT_CONFIG)

        with p2:
            with st.container(border=True):
                render_section_header(
                    "Finishing Skill vs. Expected Volume",
                    "Separates sustainable chance volume from short-term finishing variance.",
                )
                fig_fin = px.scatter(
                    filtered,
                    x="total_xg",
                    y="goals_scored",
                    color="finishing_delta_xg",
                    color_continuous_scale="Blues",
                    hover_name="player_name",
                    hover_data={"current_club_2026": True, "season": True, "xg_per_shot": True},
                    labels={"total_xg": "Expected Goals (xG)", "goals_scored": "Actual Goals", "finishing_delta_xg": "G − xG"},
                )
                max_val = (
                    float(max(filtered["total_xg"].max(), filtered["goals_scored"].max()))
                    if not filtered.empty
                    else 25.0
                )
                fig_fin.add_trace(
                    go.Scatter(
                        x=[0, max_val],
                        y=[0, max_val],
                        mode="lines",
                        name="Neutral (G = xG)",
                        line=dict(color=PALETTE["muted"], width=1.5, dash="dot"),
                    )
                )
                fig_fin.update_layout(
                    height=380,
                    plot_bgcolor=PALETTE["card"],
                    paper_bgcolor=PALETTE["card"],
                    font=dict(family="Inter, sans-serif", size=11, color=PALETTE["ink"]),
                    coloraxis_showscale=False,
                    margin=dict(l=12, r=12, t=12, b=20),
                    xaxis=dict(gridcolor=PALETTE["border"]),
                    yaxis=dict(gridcolor=PALETTE["border"]),
                )
                st.plotly_chart(fig_fin, width="stretch", config=PLOT_CONFIG)

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            render_section_header(
                "Player Deep Dive & Spatial Shot Map",
                "Inspect individual shot locations (Forest Emerald = goal, Cool Slate = non-goal) and season progression.",
            )
            top_candidates = sorted(scouting_board["player_name"].dropna().unique().tolist())
            default_p = "S. Giménez" if "S. Giménez" in top_candidates else top_candidates[0]
            selected_player = st.selectbox(
                "Select Player", options=top_candidates, index=top_candidates.index(default_p)
            )
            player_shots, player_hist = load_player_deep_dive(selected_player)

            c_map, c_hist = st.columns([1.0, 1.15], gap="medium")
            with c_map:
                if not player_shots.empty:
                    fig_shots = px.scatter(
                        player_shots,
                        x="x",
                        y="y",
                        color="isGoal",
                        size="xG",
                        color_discrete_map={True: PALETTE["ered_primary"], False: PALETTE["light_slate"]},
                        hover_data={"distance": True, "xG": ":.3f", "Type_of_play": True, "Bodypart": True, "season_code": True},
                        labels={"x": "Attacking Half (Goal at X=100)", "y": "Pitch Width", "isGoal": "Goal"},
                    )
                    fig_shots.update_layout(
                        xaxis=dict(range=[50, 102], gridcolor=PALETTE["border"]),
                        yaxis=dict(range=[0, 100], gridcolor=PALETTE["border"]),
                        height=300,
                        plot_bgcolor=PALETTE["card"],
                        paper_bgcolor=PALETTE["card"],
                        font=dict(family="Inter, sans-serif", size=11, color=PALETTE["ink"]),
                        margin=dict(l=8, r=8, t=8, b=8),
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                    )
                    st.plotly_chart(fig_shots, width="stretch", config=PLOT_CONFIG)
                else:
                    st.info("No recorded shot coordinates for this player.")

            with c_hist:
                st.dataframe(
                    player_hist[
                        ["season", "team_name", "shots_taken", "goals_scored", "total_xg", "xa_created", "epl_translated_npxg_xa", "scouting_grade"]
                    ]
                    .rename(
                        columns={
                            "season": "Season",
                            "team_name": "Club",
                            "shots_taken": "Shots",
                            "goals_scored": "Goals",
                            "total_xg": "xG",
                            "xa_created": "xA",
                            "epl_translated_npxg_xa": "EPL xOut",
                            "scouting_grade": "Grade",
                        }
                    )
                    .style.format({"xG": "{:.2f}", "xA": "{:.2f}", "EPL xOut": "{:.2f}", "Grade": "{:.1f}"}),
                    width="stretch",
                    hide_index=True,
                    height=300,
                )

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            render_section_header(
                "Top 30 Filtered Scouting Profiles (Cross-Referenced to 2026)",
                "Historical Eredivisie output discounted by 0.72× for Premier League translation.",
            )
            display_board = filtered[
                [
                    "player_name", "current_club_2026", "historical_eredivisie_club",
                    "age", "player_role", "season", "goals_scored", "total_xg",
                    "xa_created", "epl_translated_npxg_xa", "scouting_grade",
                ]
            ].rename(
                columns={
                    "player_name": "Player",
                    "current_club_2026": "Club (2026)",
                    "historical_eredivisie_club": "Eredivisie Club",
                    "age": "Age",
                    "player_role": "Role",
                    "season": "Season",
                    "goals_scored": "Goals",
                    "total_xg": "xG",
                    "xa_created": "xA",
                    "epl_translated_npxg_xa": "EPL xOut",
                    "scouting_grade": "Grade",
                }
            )
            st.dataframe(
                display_board.head(30)
                .style.format({"xG": "{:.2f}", "xA": "{:.2f}", "EPL xOut": "{:.2f}", "Grade": "{:.1f}"})
                .background_gradient(subset=["Grade"], cmap="Blues"),
                width="stretch",
                hide_index=True,
                height=420,
            )


# ----------------- EDITORIAL FOOTER -----------------
exported_ts = manifest.get("exported_at_utc") or "Live Local Warehouse"
st.markdown(
    f'<div class="ftd-footer">'
    f'<strong>Football Through Data</strong> &nbsp;·&nbsp; Open-source hobby project by '
    f'<a href="https://www.linkedin.com/in/edlo1/" target="_blank" '
    f'style="color:{PALETTE["ink"]};font-weight:600;text-decoration:underline;text-underline-offset:2px;">Ed Lo</a>'
    f' (<a href="https://www.linkedin.com/in/edlo1/" target="_blank" style="color:{PALETTE["muted"]};">LinkedIn</a>)'
    f', built with AI-assisted workflows &nbsp;·&nbsp; Mode: {data_mode.upper()} ({exported_ts})<br/>'
    f'Data sources: 100% open public football feeds (football-data.co.uk &amp; open spatial shot telemetry). '
    f'Educational statistical estimates only — <strong>not betting or financial advice</strong>.'
    f'</div>',
    unsafe_allow_html=True,
)

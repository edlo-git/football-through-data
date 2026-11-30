#!/usr/bin/env python3
"""
Football Through Data - Interactive Analytics Workbench
Powered by Streamlit, DuckDB, PyMC Bayesian inference & Dixon-Coles Tau.
"""

import streamlit as st
import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import poisson
from pathlib import Path
import os
import sys

# Add project root to python path
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

from models.prediction_tracker import dixon_coles_tau, simulate_dixon_coles_match, DB_PATH
from models.bayesian_time_decay import load_all_fixtures, fit_time_decayed_model, extract_current_ratings
from models.season_simulator import simulate_rest_of_season

st.set_page_config(
    page_title="Football Through Data",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #1e2130;
        padding: 16px 20px;
        border-radius: 10px;
        border: 1px solid #2e344e;
        margin-bottom: 15px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding-top: 10px;
        padding-bottom: 10px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

if not Path(DB_PATH).exists():
    st.error("⚠️ DuckDB database not found at `data/football.duckdb`!")
    st.info("To initialize the database from scratch with historical fixtures and models, run:\n\n```bash\npython scripts/bootstrap_db.py\n```")
    st.stop()

@st.cache_resource
def get_db_connection():
    return duckdb.connect(str(DB_PATH), read_only=True)

@st.cache_data(ttl=600)
def load_league_model(league_name):
    df = load_all_fixtures(league_name)
    trace, teams, team_to_idx = fit_time_decayed_model(df)
    ratings_df = extract_current_ratings(trace, teams)
    
    # Extract mean parameters
    mu = float(np.mean(trace.posterior["mu"].values))
    home_adv = float(np.mean(trace.posterior["home_advantage"].values))
    att_means = np.mean(trace.posterior["att"].values.reshape(-1, len(teams)), axis=0)
    def_means = np.mean(trace.posterior["defense"].values.reshape(-1, len(teams)), axis=0)
    
    return {
        "teams": teams,
        "team_to_idx": team_to_idx,
        "ratings_df": ratings_df,
        "mu": mu,
        "home_adv": home_adv,
        "att_means": att_means,
        "def_means": def_means
    }

@st.cache_data(ttl=600)
def get_current_standings(league_name):
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute(f"""
        SELECT 
            team, 
            COUNT(*) as MP, 
            CAST(SUM(w) AS INT) as W, 
            CAST(SUM(d) AS INT) as D, 
            CAST(SUM(l) AS INT) as L, 
            CAST(SUM(gf) AS INT) as GF, 
            CAST(SUM(ga) AS INT) as GA, 
            CAST(SUM(gd) AS INT) as GD, 
            CAST(SUM(pts) AS INT) as Pts
        FROM (
            SELECT home_team as team, 
                   CASE WHEN full_time_result = 'H' THEN 1 ELSE 0 END as w,
                   CASE WHEN full_time_result = 'D' THEN 1 ELSE 0 END as d,
                   CASE WHEN full_time_result = 'A' THEN 1 ELSE 0 END as l,
                   home_goals as gf, away_goals as ga, home_goals - away_goals as gd,
                   CASE WHEN full_time_result = 'H' THEN 3 WHEN full_time_result = 'D' THEN 1 ELSE 0 END as pts
            FROM silver.fixtures WHERE league_name = '{league_name}' AND season_code = '2627' AND home_goals IS NOT NULL
            UNION ALL
            SELECT away_team as team, 
                   CASE WHEN full_time_result = 'A' THEN 1 ELSE 0 END as w,
                   CASE WHEN full_time_result = 'D' THEN 1 ELSE 0 END as d,
                   CASE WHEN full_time_result = 'H' THEN 1 ELSE 0 END as l,
                   away_goals as gf, home_goals as ga, away_goals - home_goals as gd,
                   CASE WHEN full_time_result = 'A' THEN 3 WHEN full_time_result = 'D' THEN 1 ELSE 0 END as pts
            FROM silver.fixtures WHERE league_name = '{league_name}' AND season_code = '2627' AND home_goals IS NOT NULL
        ) GROUP BY team ORDER BY Pts DESC, GD DESC, GF DESC;
    """).df()
    con.close()
    df.insert(0, 'Pos', range(1, len(df) + 1))
    return df

@st.cache_data(ttl=600)
def run_cached_simulations(league_name, deductions_tuple):
    deductions = dict(deductions_tuple) if deductions_tuple else {}
    return simulate_rest_of_season(league=league_name, n_simulations=3000, points_deductions=deductions)

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.image("https://img.icons8.com/isometric/100/football2.png", width=64)
    st.title("Football Intelligence")
    st.caption("Bayesian MCMC • Dixon-Coles • Market Odds Arbitrage")
    st.markdown("---")
    
    selected_league = st.selectbox(
        "Select League",
        ["premier_league", "championship", "league_one", "eredivisie"],
        format_func=lambda x: {
            "premier_league": "🏴󠁧󠁢󠁥󠁮󠁧󠁿 Premier League (EPL)",
            "championship": "🏴󠁧󠁢󠁥󠁮󠁧󠁿 Championship (EFL)",
            "league_one": "🏴󠁧󠁢󠁥󠁮󠁧󠁿 League One (EFL)",
            "eredivisie": "🇳🇱 Eredivisie"
        }.get(x, x)
    )
    
    rho_param = st.slider(
        "Dixon-Coles Low-Score Correction (ρ)",
        min_value=-0.25,
        max_value=0.0,
        value=-0.11,
        step=0.01,
        help="Negative correlation factor boosting 0-0 and 1-1 draws while depressing 1-0 and 0-1 scorelines."
    )
    
    st.markdown("---")
    st.caption("📍 Local DuckDB: `data/football.duckdb`")
    st.caption("⚡ Model: Exponential Time-Decay NUTS (λ_half = 365d)")

# Load Model for selected league
with st.spinner(f"Loading Bayesian posterior for {selected_league.replace('_', ' ').title()}..."):
    model_data = load_league_model(selected_league)

# ----------------- MAIN TABS -----------------
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🏆 League Standings & Projected Finish",
    "📊 Prediction Tracker", 
    "🎯 Match Simulator & Odds", 
    "🧬 Tactical DNA Matrix",
    "📉 Managerial Turmoil & xG Timelines",
    "🗺️ Markov Pitch Control & Expected Threat (xT)",
    "🔭 Talent Lab: Age Curves & Scouting"
])


# ================= TAB 1: LEAGUE TABLE & PROJECTED FINISH =================
with tab1:
    league_titles = {
        "premier_league": "Premier League",
        "championship": "EFL Championship",
        "league_one": "EFL League One",
        "eredivisie": "Eredivisie"
    }
    league_title = league_titles.get(selected_league, selected_league.title())
    st.subheader(f"🏆 {league_title} 2026/27 Standings & Projected Finish")
    st.write("Live table combined with 3,000-run Monte Carlo Bayesian season simulations.")
    
    # Standings and Monte Carlo Simulation
    with st.spinner("Calculating standings and Monte Carlo projections..."):
        standings_df = get_current_standings(selected_league)
        sim_df = run_cached_simulations(selected_league, ())
        if sim_df is None or sim_df.empty:
            # Direct non-cached execution fallback
            from models.season_simulator import simulate_rest_of_season
            sim_df = simulate_rest_of_season(league=selected_league, n_simulations=1000)
    
    # Merge current standings with simulation projections
    merged_table = standings_df.merge(
        sim_df[['team', 'exp_final_pts', 'title_prob', 'cl_prob', 'relegation_prob']],
        on='team',
        how='left'
    )
    
    # Format target objectives depending on division
    if selected_league == "premier_league":
        target_name = "Champions League (Top 4)"
        target_col = "UCL %"
        total_fixtures = 38
    elif selected_league == "eredivisie":
        target_name = "Champions League (Top 3)"
        target_col = "UCL %"
        total_fixtures = 34
    elif selected_league == "championship":
        target_name = "Auto Promotion to EPL (Top 2)"
        target_col = "Auto Promo %"
        total_fixtures = 46
    else: # league_one
        target_name = "Auto Promotion to Champ (Top 2)"
        target_col = "Auto Promo %"
        total_fixtures = 46
        
    col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)
    with col_kpi1:
        leader = standings_df.iloc[0]['team']
        leader_pts = standings_df.iloc[0]['Pts']
        st.metric("Current Table Leader", f"{leader}", f"{leader_pts} pts")
    with col_kpi2:
        top_fav = sim_df.sort_values('title_prob', ascending=False).iloc[0]
        st.metric("Model Title Favorite", f"{top_fav['team']}", f"{top_fav['title_prob']:.1f}% Title Prob")
    with col_kpi3:
        st.metric("Key Target Tier", target_name)
    with col_kpi4:
        st.metric("Matches Played So Far", f"{standings_df['MP'].iloc[0]} / {total_fixtures}")
        
    st.markdown("---")
    
    # Table View
    st.markdown("##### 📋 Complete League Table & End-of-Season Probabilities")
    
    display_tbl = merged_table[[
        'Pos', 'team', 'MP', 'W', 'D', 'L', 'GF', 'GA', 'GD', 'Pts',
        'exp_final_pts', 'title_prob', 'cl_prob', 'relegation_prob'
    ]].rename(columns={
        'team': 'Club',
        'exp_final_pts': 'Exp Final Pts',
        'title_prob': 'Champion %',
        'cl_prob': target_col,
        'relegation_prob': 'Relegation %'
    })
    
    st.dataframe(
        display_tbl.style.format({
            'Exp Final Pts': '{:.1f}',
            'Champion %': '{:.1f}%',
            target_col: '{:.1f}%',
            'Relegation %': '{:.1f}%'
        }).background_gradient(subset=[target_col], cmap='Greens', vmin=0, vmax=100)
          .background_gradient(subset=['Relegation %'], cmap='Reds', vmin=0, vmax=100),
        use_container_width=True,
        hide_index=True
    )
    
    # Visual Projections
    col_chart_ucl, col_chart_pts = st.columns([1, 1])
    
    with col_chart_ucl:
        st.markdown(f"##### 🎯 {target_name} Likelihood")
        sorted_ucl = merged_table.sort_values('cl_prob', ascending=False)
        fig_cl = px.bar(
            sorted_ucl,
            y='team',
            x='cl_prob',
            orientation='h',
            labels={'cl_prob': f'{target_name} (%)', 'team': 'Club'},
            text='cl_prob'
        )
        fig_cl.update_traces(
            texttemplate='%{text:.1f}%', 
            textposition='outside',
            marker_color='#10b981'
        )
        fig_cl.update_layout(
            height=520, 
            margin=dict(l=20, r=40, t=20, b=20),
            yaxis=dict(autorange="reversed", title=None),
            xaxis=dict(range=[0, 105], title="Qualification Probability (%)")
        )
        st.plotly_chart(fig_cl, use_container_width=True)
        
    with col_chart_pts:
        st.markdown("##### 📈 Projected Final Points Distribution")
        sorted_pts = merged_table.sort_values('exp_final_pts', ascending=False)
        fig_pts = px.bar(
            sorted_pts,
            y='team',
            x='exp_final_pts',
            orientation='h',
            labels={'exp_final_pts': 'Projected Points', 'team': 'Club'},
            text='exp_final_pts'
        )
        fig_pts.update_traces(
            texttemplate='%{text:.1f} pts', 
            textposition='outside',
            marker_color='#3b82f6'
        )
        fig_pts.update_layout(
            height=520, 
            margin=dict(l=20, r=50, t=20, b=20),
            yaxis=dict(autorange="reversed", title=None),
            xaxis=dict(range=[0, sorted_pts['exp_final_pts'].max() * 1.15], title="Expected Final Points")
        )
        st.plotly_chart(fig_pts, use_container_width=True)


# ================= TAB 2: PREDICTION TRACKER =================
with tab2:
    st.subheader("📊 Persistent Prediction Tracker")
    st.write("Logs pre-match model fair odds vs bookmaker market consensus and tracks Brier scores upon settlement.")
    
    con = duckdb.connect(str(DB_PATH), read_only=True)
    tracker_df = con.execute("SELECT * FROM gold.prediction_tracker ORDER BY match_date DESC, created_at DESC").df()
    con.close()
    
    if tracker_df.empty:
        st.info("No predictions tracked yet in `gold.prediction_tracker`.")
    else:
        pending_count = len(tracker_df[tracker_df['status'] == 'PENDING'])
        settled_count = len(tracker_df[tracker_df['status'] == 'SETTLED'])
        
        # Accuracy Metrics Summary
        from models.snapshot_and_accuracy import compute_model_accuracy
        acc = compute_model_accuracy(selected_league)
        
        col_t1, col_t2, col_t3, col_t4 = st.columns(4)
        with col_t1:
            st.metric("Total Tracked Matches", len(tracker_df))
        with col_t2:
            st.metric("Pending Matches", pending_count)
        with col_t3:
            st.metric("Settled Matches", settled_count)
        with col_t4:
            brier_display = f"{acc['mean_brier']:.4f}" if acc['mean_brier'] is not None else "Pending..."
            st.metric("Mean Brier Score (1X2)", brier_display, help="Lower is better. 0.00 = perfect; 0.60 = elite benchmark; 0.66 = coin flip.")
            
        # European Cup Congestion & Rest Window Monitor
        con = duckdb.connect(str(DB_PATH), read_only=True)
        fatigue_df = con.execute(f"""
            SELECT match_date, kickoff_time, home_team, away_team,
                   home_europe_comp, home_rest_hours, home_fatigue_att_mult, home_fatigue_def_mult,
                   away_europe_comp, away_rest_hours, away_fatigue_att_mult, away_fatigue_def_mult
            FROM silver.scheduled_fixtures
            WHERE (home_in_europe = true OR away_in_europe = true)
              AND league_name = '{selected_league}'
              AND status = 'SCHEDULED'
            ORDER BY match_date, kickoff_time;
        """).df()
        con.close()
        
        if not fatigue_df.empty:
            with st.expander("🇪🇺 European Congestion & Rest Window Monitor (UEFA Matchday 2 Impact)", expanded=True):
                st.caption("Teams playing on short rest (< 72h or 72-96h) receive empirical fatigue adjustments: attack discount (-3% to -7%) and defensive penalty (+2% to +6%).")
                st.dataframe(
                    fatigue_df.rename(columns={
                        "match_date": "Date",
                        "kickoff_time": "KO",
                        "home_team": "Home",
                        "away_team": "Away",
                        "home_europe_comp": "Home Comp",
                        "home_rest_hours": "Home Rest (h)",
                        "home_fatigue_att_mult": "Home Att Mult",
                        "home_fatigue_def_mult": "Home Def Mult",
                        "away_europe_comp": "Away Comp",
                        "away_rest_hours": "Away Rest (h)",
                        "away_fatigue_att_mult": "Away Att Mult",
                        "away_fatigue_def_mult": "Away Def Mult"
                    }),
                    use_container_width=True,
                    hide_index=True
                )
                
        st.markdown("#### Tracked Fixtures & Market Settlement")
        
        display_cols = [
            "match_date", "league_name", "home_team", "away_team", 
            "exp_goals_home", "exp_goals_away", 
            "pred_fair_odds_h", "market_odds_h", "edge_home",
            "pred_fair_odds_a", "market_odds_a", "edge_away",
            "market_bias_flag",
            "actual_result", "brier_score", "status"
        ]
        
        st.dataframe(
            tracker_df[display_cols].rename(columns={
                "match_date": "Date",
                "league_name": "League",
                "home_team": "Home",
                "away_team": "Away",
                "exp_goals_home": "xG (H)",
                "exp_goals_away": "xG (A)",
                "pred_fair_odds_h": "Model Fair (H)",
                "market_odds_h": "Market (H)",
                "edge_home": "Edge (H)",
                "pred_fair_odds_a": "Model Fair (A)",
                "market_odds_a": "Market (A)",
                "edge_away": "Edge (A)",
                "market_bias_flag": "Market Bias Signal",
                "actual_result": "Result",
                "brier_score": "Brier",
                "status": "Status"
            }).style.format({
                "xG (H)": "{:.2f}",
                "xG (A)": "{:.2f}",
                "Model Fair (H)": "{:.2f}",
                "Market (H)": "{:.2f}",
                "Edge (H)": "{:+.1%}",
                "Model Fair (A)": "{:.2f}",
                "Market (A)": "{:.2f}",
                "Edge (A)": "{:+.1%}",
                "Brier": "{:.4f}"
            }, na_rep="-"),
            use_container_width=True
        )
        
        # Historical Snapshots Timeline
        con = duckdb.connect(str(DB_PATH), read_only=True)
        snaps_df = con.execute(f"""
            SELECT gameweek, snapshot_date, team, exp_final_pts, cl_prob, title_prob 
            FROM gold.season_snapshots 
            WHERE league_name = '{selected_league}'
            ORDER BY gameweek ASC, exp_final_pts DESC
        """).df()
        con.close()
        
        if not snaps_df.empty and len(snaps_df['gameweek'].unique()) > 1:
            st.markdown("---")
            st.markdown("#### ⏳ Historical Snapshot Progression Over Time")
            fig_hist = px.line(
                snaps_df,
                x='gameweek',
                y='cl_prob',
                color='team',
                markers=True,
                labels={'gameweek': 'Gameweek', 'cl_prob': 'Champions League Prob (%)'},
                title="Champions League Qualification Trajectory Across Weekly Snapshots"
            )
            fig_hist.update_layout(height=400, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(fig_hist, use_container_width=True)


# ================= TAB 3: MATCH SIMULATOR & ODDS =================
with tab3:
    st.subheader("🎯 Match Outcome & Fair Odds Engine")
    st.write("Calculates bivariate goal distributions adjusted with Dixon-Coles tau correction.")
    
    # Tracked upcoming fixtures with live odds
    con = duckdb.connect(str(DB_PATH), read_only=True)
    tracked_fixtures_df = con.execute(f"""
        SELECT home_team, away_team, match_date, market_odds_h, market_odds_d, market_odds_a 
        FROM gold.prediction_tracker 
        WHERE league_name = '{selected_league}' AND status = 'PENDING'
        ORDER BY match_date ASC
    """).df()
    con.close()
    
    teams_list = sorted(model_data["teams"])
    
    # 1. Quick select upcoming match
    default_h = "Arsenal" if "Arsenal" in teams_list else teams_list[0]
    default_a = "Leeds" if "Leeds" in teams_list else teams_list[1]
    
    if not tracked_fixtures_df.empty:
        st.markdown("##### ⚡ Quick Select: Upcoming Fixtures with Live Odds")
        fixture_labels = [
            f"📅 {row['match_date']} : {row['home_team']} vs {row['away_team']}" 
            for _, row in tracked_fixtures_df.iterrows()
        ]
        options = ["-- Choose an Upcoming Tracked Match --"] + fixture_labels
        chosen = st.selectbox(
            "Select Tracked Fixture (auto-populates teams & odds below):", 
            options, 
            index=0
        )
        if chosen != "-- Choose an Upcoming Tracked Match --":
            matchup_str = chosen.split(" : ")[1]
            default_h, default_a = matchup_str.split(" vs ")
            
    col_h, col_a = st.columns(2)
    with col_h:
        h_idx_val = teams_list.index(default_h) if default_h in teams_list else 0
        home_team = st.selectbox("🏠 Home Team", teams_list, index=h_idx_val)
    with col_a:
        avail_away = [t for t in teams_list if t != home_team]
        a_idx_val = avail_away.index(default_a) if default_a in avail_away else 0
        away_team = st.selectbox("✈️ Away Team", avail_away, index=a_idx_val)
        
    h_idx = model_data["team_to_idx"][home_team]
    a_idx = model_data["team_to_idx"][away_team]
    
    # Check European fatigue multipliers from silver.scheduled_fixtures
    con = duckdb.connect(str(DB_PATH), read_only=True)
    fatigue_info = con.execute("""
        SELECT home_in_europe, home_europe_comp, home_rest_hours, home_fatigue_att_mult, home_fatigue_def_mult,
               away_in_europe, away_europe_comp, away_rest_hours, away_fatigue_att_mult, away_fatigue_def_mult
        FROM silver.scheduled_fixtures
        WHERE home_team = ? AND away_team = ? AND status = 'SCHEDULED'
        ORDER BY match_date LIMIT 1;
    """, [home_team, away_team]).fetchone()
    con.close()
    
    h_att_mult, h_def_mult = 1.0, 1.0
    a_att_mult, a_def_mult = 1.0, 1.0
    fatigue_banner = None
    
    if fatigue_info:
        h_eu, h_comp, h_rest, h_att_mult, h_def_mult, a_eu, a_comp, a_rest, a_att_mult, a_def_mult = fatigue_info
        parts = []
        if h_eu and h_rest < 168:
            parts.append(f"🏠 **{home_team}**: {h_comp} ({h_rest}h rest ➔ Att: {h_att_mult:.2f}x, Def: {h_def_mult:.2f}x)")
        if a_eu and a_rest < 168:
            parts.append(f"✈️ **{away_team}**: {a_comp} ({a_rest}h rest ➔ Att: {a_att_mult:.2f}x, Def: {a_def_mult:.2f}x)")
        if parts:
            fatigue_banner = " | ".join(parts)
            
    base_lh = float(np.exp(model_data["mu"] + model_data["home_adv"] + model_data["att_means"][h_idx] + model_data["def_means"][a_idx]))
    base_la = float(np.exp(model_data["mu"] + model_data["att_means"][a_idx] + model_data["def_means"][h_idx]))
    
    lh = base_lh * h_att_mult * a_def_mult
    la = base_la * a_att_mult * h_def_mult
    
    if fatigue_banner:
        st.info(f"⚡ **European Cup Congestion Tax Active**: {fatigue_banner}")
        
    match_sim = simulate_dixon_coles_match(lh, la, rho=rho_param, max_goals=6)
    
    # Lookup live market odds from gold.prediction_tracker if available
    con = duckdb.connect(str(DB_PATH), read_only=True)
    mkt_row = con.execute(f"""
        SELECT market_odds_h, market_odds_d, market_odds_a 
        FROM gold.prediction_tracker 
        WHERE home_team = '{home_team}' AND away_team = '{away_team}' 
        ORDER BY created_at DESC LIMIT 1
    """).df()
    con.close()
    
    # Defaults or retrieved market odds
    if not mkt_row.empty and not pd.isna(mkt_row['market_odds_h'].iloc[0]):
        book_h = float(mkt_row['market_odds_h'].iloc[0])
        book_d = float(mkt_row['market_odds_d'].iloc[0])
        book_a = float(mkt_row['market_odds_a'].iloc[0])
        has_real_mkt = True
    else:
        book_h, book_d, book_a = 0.0, 0.0, 0.0
        has_real_mkt = False
        
    # Arbitrage / Positive Expected Value (EV) calculation
    # Edge = (P_model * Market_Odds) - 1
    edge_h = (match_sim['p_home'] * book_h - 1.0) if book_h > 0 else 0.0
    edge_d = (match_sim['p_draw'] * book_d - 1.0) if book_d > 0 else 0.0
    edge_a = (match_sim['p_away'] * book_a - 1.0) if book_a > 0 else 0.0
    
    # Metrics display using correct dictionary keys (fair_h, fair_d, fair_a)
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric(label=f"Exp Goals ({home_team})", value=f"{lh:.2f}")
    with m2:
        st.metric(label=f"Exp Goals ({away_team})", value=f"{la:.2f}")
    with m3:
        delta_str = f"Mkt: {book_h:.2f} (Edge: {edge_h:+.1%})" if book_h > 0 else None
        st.metric(
            label=f"P({home_team}) [Fair: {match_sim['fair_h']:.2f}]", 
            value=f"{match_sim['p_home']*100:.1f}%", 
            delta=delta_str
        )
    with m4:
        delta_str = f"Mkt: {book_d:.2f} (Edge: {edge_d:+.1%})" if book_d > 0 else None
        st.metric(
            label=f"P(Draw) [Fair: {match_sim['fair_d']:.2f}]", 
            value=f"{match_sim['p_draw']*100:.1f}%", 
            delta=delta_str
        )
    with m5:
        delta_str = f"Mkt: {book_a:.2f} (Edge: {edge_a:+.1%})" if book_a > 0 else None
        st.metric(
            label=f"P({away_team}) [Fair: {match_sim['fair_a']:.2f}]", 
            value=f"{match_sim['p_away']*100:.1f}%", 
            delta=delta_str
        )
        
    st.markdown("---")
    
    # 1. True Risk-Free Arbitrage Check (Dutching across all 3 outcomes)
    # If 1/book_h + 1/book_d + 1/book_a < 1.0, a risk-free multi-book arbitrage exists.
    if has_real_mkt and book_h > 0 and book_d > 0 and book_a > 0:
        market_margin = (1.0 / book_h) + (1.0 / book_d) + (1.0 / book_a)
        is_risk_free_arb = market_margin < 1.0
    else:
        market_margin = 1.0
        is_risk_free_arb = False
        
    # 2. Positive Expected Value (+EV) Model Edge
    # Edge = (P_model * Market_Odds) - 1. Requires a minimum edge (>+5%) to overcome bookmaker vig.
    ev_picks = []
    if book_h > 0 and edge_h > 0.05:
        ev_picks.append((f"{home_team} Win", book_h, match_sim['fair_h'], match_sim['p_home'], edge_h))
    if book_d > 0 and edge_d > 0.05:
        ev_picks.append(("Draw", book_d, match_sim['fair_d'], match_sim['p_draw'], edge_d))
    if book_a > 0 and edge_a > 0.05:
        ev_picks.append((f"{away_team} Win", book_a, match_sim['fair_a'], match_sim['p_away'], edge_a))
        
    if is_risk_free_arb:
        st.success(f"💰 **Risk-Free Arbitrage Detected**: Total Market Margin = **{market_margin:.3f} (< 1.0)**! Dutching all 3 outcomes guarantees profit.")
    elif ev_picks:
        for pick, m_odds, f_odds, prob, edge in ev_picks:
            prob_pct = prob * 100
            st.warning(
                f"📊 **Model Value (+EV) Discrepancy on [{pick}]**: Market Odds = **{m_odds:.2f}** (Implied: {100/m_odds:.1f}%) vs "
                f"Model Probability = **{prob_pct:.1f}%** (Fair Odds: **{f_odds:.2f}**, Edge: **+{edge:.1%}**).\n\n"
                f"*Note: A +EV mathematical edge does NOT mean the outcome is likely to win. For example, a 10% underdog priced at 10.0+ has a positive mathematical edge if true probability is ~10.6%, but will still lose ~90% of the time.*"
            )
    elif has_real_mkt:
        st.info("ℹ️ Market consensus is fully calibrated for this fixture (no value edge > +5% found).")
    else:
        st.caption("💡 Select an upcoming tracked fixture (e.g. Arsenal vs Leeds, Liverpool vs Man City, Ajax vs Nijmegen) to see real-time bookmaker odds and edge flags.")
    
    col_chart1, col_chart2 = st.columns([1, 1])
    
    with col_chart1:
        st.markdown("##### 🎲 Dixon-Coles Scoreline Matrix")
        score_matrix = match_sim["joint_matrix"][:6, :6] * 100
        
        fig_heat = px.imshow(
            score_matrix,
            labels=dict(x=f"{away_team} Goals", y=f"{home_team} Goals", color="Prob (%)"),
            x=[str(i) for i in range(6)],
            y=[str(i) for i in range(6)],
            color_continuous_scale="Viridis",
            text_auto=".1f"
        )
        fig_heat.update_layout(
            margin=dict(l=20, r=20, t=30, b=20),
            height=380
        )
        st.plotly_chart(fig_heat, use_container_width=True)
        
    with col_chart2:
        st.markdown("##### 📈 Outcome & Derivative Markets")
        
        prob_df = pd.DataFrame({
            "Market": [
                f"{home_team} Win", "Draw", f"{away_team} Win",
                "Over 2.5 Goals", "Under 2.5 Goals", "Both Teams To Score (BTTS)"
            ],
            "Probability (%)": [
                match_sim['p_home'] * 100,
                match_sim['p_draw'] * 100,
                match_sim['p_away'] * 100,
                match_sim['p_over25'] * 100,
                (1 - match_sim['p_over25']) * 100,
                match_sim['p_btts'] * 100
            ],
            "Model Fair Odds": [
                match_sim['fair_h'],
                match_sim['fair_d'],
                match_sim['fair_a'],
                round(1.0 / match_sim['p_over25'], 2) if match_sim['p_over25'] > 0 else 0,
                round(1.0 / (1 - match_sim['p_over25']), 2) if (1 - match_sim['p_over25']) > 0 else 0,
                round(1.0 / match_sim['p_btts'], 2) if match_sim['p_btts'] > 0 else 0
            ],
            "Live Market Odds": [
                book_h if book_h > 0 else None,
                book_d if book_d > 0 else None,
                book_a if book_a > 0 else None,
                None, None, None
            ],
            "Edge (EV)": [
                f"{edge_h:+.1%}" if book_h > 0 else "-",
                f"{edge_d:+.1%}" if book_d > 0 else "-",
                f"{edge_a:+.1%}" if book_a > 0 else "-",
                "-", "-", "-"
            ],
            "Arbitrage Signal": [
                "🔥 VALUE BUY" if edge_h > 0.03 else ("PASS" if book_h > 0 else "NO ODDS"),
                "🔥 VALUE BUY" if edge_d > 0.03 else ("PASS" if book_d > 0 else "NO ODDS"),
                "🔥 VALUE BUY" if edge_a > 0.03 else ("PASS" if book_a > 0 else "NO ODDS"),
                "-", "-", "-"
            ]
        })
        
        fig_bar = px.bar(
            prob_df,
            x="Market",
            y="Probability (%)",
            text="Probability (%)",
            color="Probability (%)",
            color_continuous_scale="Blues"
        )
        fig_bar.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
        fig_bar.update_layout(
            margin=dict(l=20, r=20, t=30, b=20),
            height=380,
            yaxis=dict(range=[0, 100])
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        
    st.dataframe(prob_df, use_container_width=True)


# ================= TAB 4: TACTICAL DNA MATRIX =================
with tab4:
    st.subheader(f"🧬 Tactical DNA: Attack Power vs Defensive Solidity ({selected_league.replace('_', ' ').title()})")
    st.write("Latent Poisson parameters estimated by Time-Decayed Bayesian MCMC. (Values centered around 0.0)")
    
    ratings_df = model_data["ratings_df"]
    
    fig_dna = px.scatter(
        ratings_df,
        x="defense_solidity",
        y="attack_power",
        text="team",
        color="net_power",
        color_continuous_scale="RdYlGn",
        size=[18] * len(ratings_df),
        labels={
            "defense_solidity": "Defensive Solidity (-θ_def) [Higher = Fewer Goals Conceded]",
            "attack_power": "Attack Power (θ_att) [Higher = More Goals Scored]",
            "net_power": "Net Power Rating"
        }
    )
    
    fig_dna.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
    fig_dna.add_vline(x=0, line_dash="dash", line_color="gray", opacity=0.5)
    
    fig_dna.update_traces(textposition='top center', textfont=dict(size=12, color="white"))
    fig_dna.update_layout(
        height=600,
        margin=dict(l=40, r=40, t=40, b=40)
    )
    
    st.plotly_chart(fig_dna, use_container_width=True)
    st.dataframe(ratings_df, use_container_width=True)


# ================= TAB 5: MANAGERIAL TURMOIL & XG TIMELINES =================
with tab5:
    st.subheader("📉 Multi-Season Rolling xG & Managerial Inflections")
    st.write("Analyzes underlying chance creation ($xG$), defensive concession ($xGA$), and finishing luck over time to evaluate if managerial turnover was structural or variance-driven.")
    
    from models.managerial_xg_timeline import load_team_xg_timeline, get_team_managerial_inflections, MANAGERIAL_INFLECTIONS
    
    # Filter for top divisions only as requested
    top_divisions = ["premier_league", "eredivisie"]
    active_league = selected_league if selected_league in top_divisions else "premier_league"
    
    if selected_league not in top_divisions:
        st.info("ℹ️ Managerial xG timeline is currently focused on top-tier divisions. Switched view to **Premier League**.")
        
    league_label = "🏴󠁧󠁢󠁥󠁮󠁧󠁿 Premier League" if active_league == "premier_league" else "🇳🇱 Eredivisie"
    
    col_t_sel1, col_t_sel2 = st.columns([1, 1])
    with col_t_sel1:
        # Load unique clubs for this league
        con = duckdb.connect(str(DB_PATH), read_only=True)
        top_teams = sorted(con.execute(f"SELECT DISTINCT home_team FROM silver.fixtures WHERE league_name = '{active_league}'").df()['home_team'].tolist())
        con.close()
        
        # Benchmarked default teams with notable managerial storylines
        default_team = "Man United" if active_league == "premier_league" and "Man United" in top_teams else ("Ajax" if "Ajax" in top_teams else top_teams[0])
        def_idx = top_teams.index(default_team) if default_team in top_teams else 0
        
        analyzed_team = st.selectbox(f"Select Club ({league_label}):", top_teams, index=def_idx)
        
    with col_t_sel2:
        roll_window = st.slider("Rolling Match Window (Smoothing)", min_value=3, max_value=10, value=5, help="Number of consecutive matches used to calculate the moving average.")
        
    with st.spinner(f"Extracting 5-season xG timeline for {analyzed_team}..."):
        timeline_df = load_team_xg_timeline(league_name=active_league, team_name=analyzed_team, window=roll_window)
        inflections = get_team_managerial_inflections(analyzed_team)
        
    if timeline_df.empty:
        st.warning(f"No match history found for {analyzed_team}.")
    else:
        # KPI Summary across entire multi-season span
        kpi_x1, kpi_x2, kpi_x3, kpi_x4 = st.columns(4)
        with kpi_x1:
            avg_xg = timeline_df['team_xg'].mean()
            st.metric("Avg xG For / Game", f"{avg_xg:.2f}")
        with kpi_x2:
            avg_xga = timeline_df['opponent_xg'].mean()
            st.metric("Avg xGA Against / Game", f"{avg_xga:.2f}")
        with kpi_x3:
            net_xgd = avg_xg - avg_xga
            st.metric("Net xGD / Game", f"{net_xgd:+.2f}")
        with kpi_x4:
            net_luck = (timeline_df['finishing_luck'] + timeline_df['goalkeeping_luck']).sum()
            st.metric("Cumulative Finishing & GK Luck", f"{net_luck:+.1f} goals", help="Positive means scoring more than xG and opponents scoring less than xGA. Negative indicates underperforming conversion.")
            
        st.markdown("---")
        
        # 1. Main Trajectory: Rolling xG vs xGA with Managerial Markers
        st.markdown(f"##### ⚔️ Rolling {roll_window}-Match xG (Attack) vs xGA (Defense) with Managerial Inflection Points")
        
        fig_timeline = go.Figure()
        
        # Rolling xG (Attacking creation)
        fig_timeline.add_trace(go.Scatter(
            x=timeline_df['match_date'],
            y=timeline_df['roll_xg'],
            mode='lines',
            name=f'{analyzed_team} xG (Attack Quality)',
            line=dict(color='#10b981', width=2.5)
        ))
        
        # Rolling xGA (Defensive concession)
        fig_timeline.add_trace(go.Scatter(
            x=timeline_df['match_date'],
            y=timeline_df['roll_xga'],
            mode='lines',
            name='Opponent xGA (Defensive Concession)',
            line=dict(color='#ef4444', width=2.5)
        ))
        
        # Net Rolling xGD (Fill area)
        fig_timeline.add_trace(go.Scatter(
            x=timeline_df['match_date'],
            y=timeline_df['roll_xgd'],
            mode='lines',
            name='Net xGD (Process Edge)',
            line=dict(color='#3b82f6', width=1.5, dash='dot')
        ))
        
        # Managerial Transition Vertical Lines
        for m in inflections:
            fig_timeline.add_vline(
                x=m['date'], 
                line_width=1.5, 
                line_dash="dash", 
                line_color="#f59e0b",
                annotation_text=m['manager'],
                annotation_position="top left",
                annotation_font=dict(size=10, color="#f59e0b")
            )
            
        fig_timeline.update_layout(
            height=480,
            margin=dict(l=20, r=20, t=30, b=20),
            xaxis_title="Match Date (2021 - 2026)",
            yaxis_title=f"Rolling {roll_window}-Match Average (Goals / Match)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_timeline, use_container_width=True)
        
        # 2. Process vs Luck Decomposition
        col_luck1, col_luck2 = st.columns([1, 1])
        
        with col_luck1:
            st.markdown("##### 🍀 Cumulative Luck vs Process (Goals vs xG)")
            fig_cum = go.Figure()
            fig_cum.add_trace(go.Scatter(
                x=timeline_df['match_date'],
                y=timeline_df['cum_goals'],
                mode='lines',
                name='Actual Goals Scored',
                line=dict(color='#60a5fa', width=2)
            ))
            fig_cum.add_trace(go.Scatter(
                x=timeline_df['match_date'],
                y=timeline_df['cum_xg'],
                mode='lines',
                name='Cumulative xG Created',
                line=dict(color='#9ca3af', width=2, dash='dash')
            ))
            fig_cum.update_layout(
                height=350,
                margin=dict(l=20, r=20, t=20, b=20),
                xaxis_title="Match Date",
                yaxis_title="Cumulative Goals",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig_cum, use_container_width=True)
            
        with col_luck2:
            st.markdown("##### 📉 Rolling Process Edge (xGD)")
            colors = ['#10b981' if v >= 0 else '#ef4444' for v in timeline_df['roll_xgd']]
            fig_bar_xgd = go.Figure()
            fig_bar_xgd.add_trace(go.Bar(
                x=timeline_df['match_date'],
                y=timeline_df['roll_xgd'],
                marker_color=colors,
                name='Rolling xGD'
            ))
            fig_bar_xgd.add_hline(y=0, line_color="gray", line_width=1)
            fig_bar_xgd.update_layout(
                height=350,
                margin=dict(l=20, r=20, t=20, b=20),
                xaxis_title="Match Date",
                yaxis_title="Net xGD per Match"
            )
            st.plotly_chart(fig_bar_xgd, use_container_width=True)
            
        # Managerial Inflections Table
        if inflections:
            st.markdown("##### 📋 Documented Managerial Inflection Points")
            inflection_df = pd.DataFrame(inflections)[['date', 'manager', 'type']].rename(columns={
                'date': 'Effective Date',
                'manager': 'Managerial Transition',
                'type': 'Event Type'
            })
            st.table(inflection_df)


# ================= TAB 6: MARKOV PITCH CONTROL & EXPECTED THREAT (xT) =================
with tab6:
    st.subheader("🗺️ Spatial Markov Chain: Expected Threat ($xT$) & Ball Progression")
    st.write(
        "Solves the recursive Bellman Equation over a 96-zone pitch Markov chain: "
        r"$V(i) = S_i \times xG_i + (1 - S_i) \sum_{j} T_{i \to j} V(j)$. "
        "Quantifies the probability of a goal occurring within the next 5 actions from any location on the pitch."
    )
    
    from models.markov_expected_threat import solve_expected_threat_surface, compute_player_threat_rankings
    
    con = duckdb.connect(str(DB_PATH), read_only=True)
    with st.spinner("Solving Markov chain value iteration across 29,261 spatial events..."):
        V_threat, xt_grid = solve_expected_threat_surface(con)
        threat_rankings_df = compute_player_threat_rankings(con, V_threat)
    con.close()
    
    col_xt_m1, col_xt_m2, col_xt_m3, col_xt_m4 = st.columns(4)
    with col_xt_m1:
        st.metric("Pitch Discretization", "96 Zones", "12 Length × 8 Width")
    with col_xt_m2:
        st.metric("Own Goal Baseline Threat", f"{V_threat.min():.4f}", "Deep defensive zone")
    with col_xt_m3:
        st.metric("Penalty Box Peak Threat", f"{V_threat.max():.4f}", "Prime scoring territory")
    with col_xt_m4:
        st.metric("Spatial Events Analyzed", "29,261", "Empirical shot/assist coordinates")
        
    st.markdown("---")
    
    col_pitch, col_ranks = st.columns([1.1, 0.9])
    
    with col_pitch:
        st.markdown("##### 📍 The Expected Threat ($xT$) Surface")
        st.caption("Values represent the likelihood that a possession entering that zone results in a goal.")
        
        # Plotly heatmap representation of the 12x8 pitch
        fig_pitch = px.imshow(
            xt_grid,
            labels=dict(x="Pitch Length (Own Goal ➔ Opponent Goal)", y="Pitch Width (Right ➔ Left)", color="Threat Value (xT)"),
            x=[f"Zone L{i+1}" for i in range(12)],
            y=[f"Width W{j+1}" for j in range(8)],
            color_continuous_scale="Plasma",
            text_auto=".3f"
        )
        fig_pitch.update_layout(
            height=460,
            margin=dict(l=20, r=20, t=30, b=20)
        )
        st.plotly_chart(fig_pitch, use_container_width=True)
        
    with col_ranks:
        st.markdown("##### 👑 Top Ball Progressors & Playmakers")
        st.caption("Combines Expected Threat Delivery ($xT$) with Expected Assists ($xA$).")
        
        display_ranks = threat_rankings_df[[
            'Rank', 'player_name', 'club', 'chances_created', 'expected_assists_xa', 'total_threat_created'
        ]].rename(columns={
            'player_name': 'Player',
            'club': 'Club',
            'chances_created': 'Chances',
            'expected_assists_xa': 'xA',
            'total_threat_created': 'Threat Added'
        })
        
        st.dataframe(
            display_ranks.head(15).style.format({
                'xA': '{:.2f}',
                'Threat Added': '{:.2f}'
            }).background_gradient(subset=['Threat Added'], cmap='Oranges'),
            use_container_width=True,
            hide_index=True,
            height=430
        )

# ================= TAB 7: TALENT LAB, AGE CURVES & SCOUTING =================
with tab7:
    st.subheader("🔭 Eredivisie Talent Lab: Age Curves, Finishing Skill & Cross-League Arbitrage")
    st.markdown(
        "Combines **29,261 spatial events** across 4 seasons into a comprehensive recruitment engine. "
        "Separates baseline ability from short-term form variance, fits quadratic age-progression curves "
        r"($\mu(\text{Age}) = \beta_0 + \beta_1 \text{Age} + \beta_2 \text{Age}^2$), and discounts output with an empirical "
        "**0.72× Premier League translation factor**."
    )
    
    con = duckdb.connect(str(DB_PATH), read_only=True)
    scouting_board = con.execute("""
        SELECT * FROM gold.eredivisie_scouting_rankings
    """).df()
    
    player_seasons_all = con.execute("""
        SELECT * FROM silver.eredivisie_player_season_stats
    """).df()
    con.close()
    
    # Overview KPI Metrics
    col_t1, col_t2, col_t3, col_t4 = st.columns(4)
    with col_t1:
        st.metric("Total Player Profiles", f"{len(scouting_board):,}", "Multi-Season History")
    with col_t2:
        u23_count = int(scouting_board['is_u23_breakout'].sum())
        st.metric("U23 Breakout Stars", f"{u23_count}", "npxG+xA ≥ 10.0 & Age ≤ 23")
    with col_t3:
        st.metric("Empirical Peak Age", "26.5 Years", "Offensive Output Arc")
    with col_t4:
        st.metric("EPL Translation Haircut", "0.72×", "Defensive Difficulty Discount")
        
    st.markdown("---")
    
    # Filter Controls
    f_col1, f_col2, f_col3, f_col4 = st.columns([1.2, 1.2, 1, 1.2])
    with f_col1:
        role_filter = st.multiselect(
            "Filter Role",
            options=sorted(scouting_board['player_role'].unique()),
            default=sorted(scouting_board['player_role'].unique())
        )
    with f_col2:
        age_range = st.slider("Age Filter", min_value=17, max_value=36, value=(18, 25))
    with f_col3:
        u23_only = st.checkbox("Only U23 Breakouts", value=False)
    with f_col4:
        form_filter = st.selectbox(
            "Recent Form Filter",
            options=["All", "🔥 Running Hot", "❄️ Cold Run (Buy Low)", "⚡ Stable / Neutral"]
        )
        
    filtered_board = scouting_board[
        (scouting_board['player_role'].isin(role_filter)) &
        (scouting_board['age'] >= age_range[0]) &
        (scouting_board['age'] <= age_range[1])
    ]
    if u23_only:
        filtered_board = filtered_board[filtered_board['is_u23_breakout'] == True]
    if form_filter != "All":
        filtered_board = filtered_board[filtered_board['form_status'].str.contains(form_filter.split()[1], na=False)]
        
    col_plot1, col_plot2 = st.columns([1.1, 0.9])
    
    with col_plot1:
        st.markdown("##### 📈 Career Age Curves vs Actual Production")
        st.caption("Dots represent player-seasons. Dashed line denotes empirical population age curve peaking at 26.5.")
        
        # Fit age curve for visualization
        ages_eval = np.linspace(18, 34, 100)
        # Empirical coefficients from fitted progression model
        curve_eval = -0.065 * (ages_eval - 26.5)**2 + 13.8
        
        fig_age = px.scatter(
            filtered_board,
            x="age",
            y="total_npxg_plus_xa",
            color="player_role",
            size="shots_taken",
            hover_name="player_name",
            hover_data={
                "historical_eredivisie_club": True,
                "current_club_2026": True,
                "health_status_2026": True,
                "season": True,
                "goals_scored": True,
                "total_xg": True,
                "xa_created": True,
                "scouting_grade": True
            },
            labels={
                "age": "Player Age (Season)",
                "total_npxg_plus_xa": "Total npxG + xA Output",
                "player_role": "Tactical Role"
            },
            color_discrete_map={
                "Striker / Finisher": "#ef4444",
                "Playmaker / Creator": "#3b82f6",
                "Dual Threat (Winger/Forward)": "#10b981"
            }
        )
        
        # Add baseline curve
        fig_age.add_trace(go.Scatter(
            x=ages_eval,
            y=curve_eval,
            mode="lines",
            name="Baseline Age Peak Curve",
            line=dict(color="#f59e0b", width=2.5, dash="dash")
        ))
        
        fig_age.update_layout(
            height=430,
            margin=dict(l=20, r=20, t=25, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )
        st.plotly_chart(fig_age, use_container_width=True)
        
    with col_plot2:
        st.markdown("##### 🎯 Finishing Skill vs Expected Volume ($G - xG$)")
        st.caption("Identifies sustainable volume drivers vs variance-driven hot streaks.")
        
        fig_finishing = px.scatter(
            filtered_board,
            x="total_xg",
            y="goals_scored",
            color="finishing_delta_xg",
            color_continuous_scale="RdBu_r",
            hover_name="player_name",
            hover_data={
                "current_club_2026": True,
                "health_status_2026": True,
                "season": True,
                "xg_per_shot": True,
                "form_status": True
            },

            labels={
                "total_xg": "Expected Goals (xG)",
                "goals_scored": "Actual Goals",
                "finishing_delta_xg": "G - xG Delta"
            }
        )
        
        # Add 1:1 diagonal line
        max_val = max(filtered_board["total_xg"].max(), filtered_board["goals_scored"].max()) if len(filtered_board) > 0 else 30
        fig_finishing.add_trace(go.Scatter(
            x=[0, max_val],
            y=[0, max_val],
            mode="lines",
            name="Neutral Finishing (G = xG)",
            line=dict(color="#94a3b8", width=1.5, dash="dot")
        ))
        
        fig_finishing.update_layout(
            height=430,
            margin=dict(l=20, r=20, t=25, b=20)
        )
        st.plotly_chart(fig_finishing, use_container_width=True)
        
    st.markdown("---")
    
    # Player Deep Dive & Spatial Shot Map
    st.markdown("##### 🔍 Individual Player Deep Dive & Spatial Shot Chart")
    top_candidates = sorted(scouting_board['player_name'].unique())
    selected_player = st.selectbox("Select Player for Deep Dive", options=top_candidates, index=top_candidates.index("S. Giménez") if "S. Giménez" in top_candidates else 0)
    
    con = duckdb.connect(str(DB_PATH), read_only=True)
    player_shots = con.execute("""
        SELECT x, y, xG, isGoal, distance, angle, Bodypart, Type_of_play, season_code, Date
        FROM bronze.shot_events
        WHERE PlayerId = ?
        ORDER BY Date ASC;
    """, [selected_player]).df()
    
    player_seasons_history = con.execute("""
        SELECT season_code as season, team_name, shots_taken, goals_scored, total_xg, finishing_delta_xg, chances_created, xa_created, epl_translated_npxg_xa, scouting_grade, form_status
        FROM silver.eredivisie_player_season_stats
        WHERE player_name = ?
        ORDER BY season ASC;
    """, [selected_player]).df()
    con.close()
    
    c_shot_map, c_hist = st.columns([1.1, 0.9])
    
    with c_shot_map:
        st.markdown(f"**Spatial Shot Map: {selected_player} ({len(player_shots)} Career Shots)**")
        if len(player_shots) > 0:
            fig_shots = px.scatter(
                player_shots,
                x="x",
                y="y",
                color="isGoal",
                size="xG",
                color_discrete_map={True: "#22c55e", False: "#ef4444"},
                hover_data={"distance": True, "xG": ":.3f", "Type_of_play": True, "Bodypart": True, "season_code": True},
                labels={"x": "Pitch Length (0-100)", "y": "Pitch Width (0-100)", "isGoal": "Goal Scored"}
            )
            fig_shots.update_layout(
                xaxis=dict(range=[50, 102], title="Attacking Half (Goal at X=100)"),
                yaxis=dict(range=[0, 100], title="Width"),
                height=350,
                margin=dict(l=10, r=10, t=10, b=10)
            )
            st.plotly_chart(fig_shots, use_container_width=True)
        else:
            st.info("No recorded shots for this player.")
            
    with c_hist:
        st.markdown(f"**Multi-Season Progression Table: {selected_player}**")
        st.dataframe(
            player_seasons_history.style.format({
                'total_xg': '{:.2f}',
                'finishing_delta_xg': '{:+.2f}',
                'xa_created': '{:.2f}',
                'epl_translated_npxg_xa': '{:.2f}',
                'scouting_grade': '{:.1f}'
            }),
            use_container_width=True,
            hide_index=True,
            height=350
        )
        
    st.markdown("---")
    
    # Recruitment Board Table
    st.markdown("##### 📋 Eredivisie Recruitment & Valuation Arbitrage Board (Cross-Referenced to 2026)")
    st.caption("Tracks historical Eredivisie scouting signals against actual realized 2026 club destinations, transfer fees, and health availability.")
    
    display_board = filtered_board[[
        'player_name', 'current_club_2026', 'current_league_2026', 'health_status_2026',
        'historical_eredivisie_club', 'age', 'player_role', 'season',
        'goals_scored', 'total_xg', 'finishing_delta_xg',
        'xa_created', 'total_npxg_plus_xa',
        'epl_translated_npxg_xa', 'scouting_grade', 'market_outcome'
    ]].rename(columns={
        'player_name': 'Player',
        'current_club_2026': 'Current Club (2026)',
        'current_league_2026': 'League (2026)',
        'health_status_2026': 'Health & Availability',
        'historical_eredivisie_club': 'Eredivisie Club',
        'age': 'Age',
        'player_role': 'Role',
        'season': 'Peak Season',
        'goals_scored': 'Goals',
        'total_xg': 'xG',
        'finishing_delta_xg': 'G - xG',
        'xa_created': 'xA',
        'total_npxg_plus_xa': 'npxG + xA',
        'epl_translated_npxg_xa': 'EPL Fair xOutput',
        'scouting_grade': 'Scout Grade',
        'market_outcome': 'Realized Market Outcome'
    })
    
    st.dataframe(
        display_board.head(30).style.format({
            'xG': '{:.2f}',
            'G - xG': '{:+.2f}',
            'xA': '{:.2f}',
            'npxG + xA': '{:.2f}',
            'EPL Fair xOutput': '{:.2f}',
            'Scout Grade': '{:.1f}'
        }).background_gradient(subset=['Scout Grade'], cmap='Blues'),
        use_container_width=True,
        hide_index=True,
        height=480
    )

    st.markdown("---")
    
    # Immutable Historical Scouting Audit Trail & Realization Tracker
    st.markdown("##### 📜 Immutable Scouting Audit Log & Prediction Realization")
    st.caption(
        "Historical scouting evaluations are archived snapshot-by-snapshot into `gold.scouting_historical_log`. "
        "Past grades and translated predictions are **never overwritten**, allowing continuous evaluation of "
        "whether early signals accurately predicted top-tier European transfers and realized fees."
    )
    
    con = duckdb.connect(str(DB_PATH), read_only=True)
    historical_log_df = con.execute("""
        SELECT 
            snapshot_timestamp as logged_at,
            player_name as player,
            historical_club as eredivisie_club,
            evaluated_season as season,
            scouting_grade,
            predicted_epl_output as pred_epl_output,
            realized_2026_club,
            realized_2026_league,
            realized_transfer_fee,
            outcome_status
        FROM gold.scouting_historical_log
        WHERE is_u23_breakout = true
        ORDER BY scouting_grade DESC
        LIMIT 25;
    """).df()
    con.close()
    
    st.dataframe(
        historical_log_df.style.format({
            'scouting_grade': '{:.1f}',
            'pred_epl_output': '{:.2f}'
        }).background_gradient(subset=['scouting_grade'], cmap='Greens'),
        use_container_width=True,
        hide_index=True,
        height=380
    )






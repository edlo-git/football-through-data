#!/usr/bin/env python3
"""
Benchmark Tournament: Pure Bayesian vs. Pure XGBoost vs. Hybrid Fusion Model.

Strict Temporal Validation Protocol (Zero Overlap):
- Training Set: Seasons 21/22 to 23/24 (1,140 EPL matches)
- Test Set: Season 24/25 out-of-sample (380 EPL matches)

Models Evaluated:
1. Pure Bayesian Dixon-Coles (Poisson rate sampling)
2. Pure XGBoost (Contextual tabular rolling features only)
3. Hybrid Model 1: Feature Fusion (XGBoost using Bayesian attack/defense + contextual features)
4. Hybrid Model 2: Probability Stacking (Optimal convex blend w*P_bayes + (1-w)*P_xgboost)
"""

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import poisson
import pymc as pm
from xgboost import XGBClassifier
from sklearn.metrics import log_loss
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "data" / "football.duckdb"

def multi_brier_score(y_true_indices, p_matrix):
    """Compute multi-class Brier score: sum of squared errors between one-hot actual and predicted prob."""
    n = len(y_true_indices)
    one_hot = np.zeros_like(p_matrix)
    for i, target in enumerate(y_true_indices):
        one_hot[i, int(target)] = 1.0
    return np.mean(np.sum((p_matrix - one_hot)**2, axis=1))

def simulate_match_probs(lh, la, max_goals=10):
    goals = np.arange(max_goals + 1)
    p_h = poisson.pmf(goals, lh)
    p_a = poisson.pmf(goals, la)
    joint = np.outer(p_h, p_a)
    ph = float(np.sum(np.tril(joint, -1)))
    pd_ = float(np.sum(np.diag(joint)))
    pa = float(np.sum(np.triu(joint, 1)))
    tot = ph + pd_ + pa
    return ph / tot, pd_ / tot, pa / tot

def run_tournament(league="premier_league"):
    con = duckdb.connect(str(DB_PATH))
    df = con.execute(f"""
        SELECT * FROM silver.match_features 
        WHERE league_name = '{league}' 
        ORDER BY match_date ASC;
    """).df()
    con.close()
    
    # 1. Strictly separate partitions
    train_df = df[df["split_group"] == "train"].copy().reset_index(drop=True)
    test_df  = df[df["split_group"] == "validation"].copy().reset_index(drop=True)
    
    print(f"\n=========================================================================")
    print(f"      TOURNAMENT: BAYESIAN VS XGBOOST VS HYBRID ({league.upper()})        ")
    print(f"=========================================================================")
    print(f"Training partition (21/22 - 23/24): {len(train_df)} matches (Strictly Prior)")
    print(f"Testing partition  (24/25 out-of-sample): {len(test_df)} matches (Strictly Out-of-Sample)")
    
    # 2. Fit Bayesian Model on Training Set ONLY
    teams = np.sort(pd.concat([train_df["home_team"], train_df["away_team"]]).unique())
    n_teams = len(teams)
    t2i = {team: i for i, team in enumerate(teams)}
    
    h_idx_train = train_df["home_team"].map(t2i).values
    a_idx_train = train_df["away_team"].map(t2i).values
    
    with pm.Model() as bayes_model:
        mu = pm.Normal("mu", mu=0.25, sigma=0.15)
        home_adv = pm.Normal("home_adv", mu=0.22, sigma=0.10)
        sigma_att = pm.HalfNormal("sigma_att", sigma=0.4)
        sigma_def = pm.HalfNormal("sigma_def", sigma=0.4)
        
        att_raw = pm.Normal("att_raw", mu=0, sigma=sigma_att, shape=n_teams)
        def_raw = pm.Normal("def_raw", mu=0, sigma=sigma_def, shape=n_teams)
        
        att = pm.Deterministic("att", att_raw - pm.math.mean(att_raw))
        defense = pm.Deterministic("defense", def_raw - pm.math.mean(def_raw))
        
        log_lh = mu + home_adv + att[h_idx_train] + defense[a_idx_train]
        log_la = mu + att[a_idx_train] + defense[h_idx_train]
        
        pm.Poisson("obs_h", mu=pm.math.exp(log_lh), observed=train_df["home_goals"].values)
        pm.Poisson("obs_a", mu=pm.math.exp(log_la), observed=train_df["away_goals"].values)
        
        print("\nSampling Bayesian posterior parameters on training set...")
        trace = pm.sample(draws=1000, tune=1000, chains=2, return_inferencedata=True, progressbar=False)
        
    mu_val = float(trace.posterior["mu"].mean())
    h_adv_val = float(trace.posterior["home_adv"].mean())
    att_means = trace.posterior["att"].values.reshape(-1, n_teams).mean(axis=0)
    def_means = trace.posterior["defense"].values.reshape(-1, n_teams).mean(axis=0)
    
    # Function to attach Bayesian latent features
    def get_bayes_preds_and_features(sub_df):
        p_bayes_list = []
        att_h_list, def_a_list = [], []
        att_a_list, def_h_list = [], []
        lambda_h_list, lambda_a_list = [], []
        
        for _, r in sub_df.iterrows():
            ht, at = r["home_team"], r["away_team"]
            hi = t2i.get(ht, None)
            ai = t2i.get(at, None)
            
            # If newly promoted team without prior, fallback to 0.0 (league mean)
            ath = att_means[hi] if hi is not None else 0.0
            dfa = def_means[ai] if ai is not None else 0.0
            ata = att_means[ai] if ai is not None else 0.0
            dfh = def_means[hi] if hi is not None else 0.0
            
            lh = np.exp(mu_val + h_adv_val + ath + dfa)
            la = np.exp(mu_val + ata + dfh)
            
            ph, pd_, pa = simulate_match_probs(lh, la)
            p_bayes_list.append([ph, pd_, pa])
            
            att_h_list.append(ath)
            def_a_list.append(dfa)
            att_a_list.append(ata)
            def_h_list.append(dfh)
            lambda_h_list.append(lh)
            lambda_a_list.append(la)
            
        p_bayes_arr = np.array(p_bayes_list)
        feats_dict = {
            "bayes_p_home": p_bayes_arr[:, 0],
            "bayes_p_draw": p_bayes_arr[:, 1],
            "bayes_p_away": p_bayes_arr[:, 2],
            "bayes_att_home": att_h_list,
            "bayes_def_away": def_a_list,
            "bayes_att_away": att_a_list,
            "bayes_def_home": def_h_list,
            "bayes_lambda_home": lambda_h_list,
            "bayes_lambda_away": lambda_a_list
        }
        return p_bayes_arr, pd.DataFrame(feats_dict)

    # 3. Generate Bayesian features for Train and Test sets
    p_bayes_train, bayes_feats_train = get_bayes_preds_and_features(train_df)
    p_bayes_test, bayes_feats_test   = get_bayes_preds_and_features(test_df)
    
    # Contextual tabular features (Strictly available prior to match)
    context_cols = [
        "home_rest_days", "away_rest_days", "rest_days_delta",
        "home_roll5_pts", "away_roll5_pts", "pts_delta",
        "home_roll5_gd", "away_roll5_gd",
        "home_roll5_xgd", "away_roll5_xgd", "xg_diff_delta",
        "home_roll5_finishing_luck", "away_roll5_finishing_luck"
    ]
    
    X_train_pure = train_df[context_cols].values
    X_test_pure  = test_df[context_cols].values
    
    X_train_hybrid = pd.concat([train_df[context_cols], bayes_feats_train], axis=1).values
    X_test_hybrid  = pd.concat([test_df[context_cols], bayes_feats_test], axis=1).values
    
    y_train = train_df["target_outcome"].values
    y_test  = test_df["target_outcome"].values
    
    # 4. Train Pure XGBoost
    print("\nTraining Pure XGBoost (Contextual Features Only)...")
    xgb_pure = XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.05, 
        subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="mlogloss"
    )
    xgb_pure.fit(X_train_pure, y_train)
    p_xgb_pure_test = xgb_pure.predict_proba(X_test_pure)
    
    # 5. Train Hybrid Model 1 (Feature Fusion: Context + Bayesian Priors)
    print("Training Hybrid Model 1 (XGBoost with Bayesian Priors & Contextual Features)...")
    xgb_hybrid = XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, eval_metric="mlogloss"
    )
    xgb_hybrid.fit(X_train_hybrid, y_train)
    p_xgb_hybrid_test = xgb_hybrid.predict_proba(X_test_hybrid)
    
    # 6. Hybrid Model 2: Probability Stacking (Optimal Ensemble Blend)
    # Search for optimal weight w in [0, 1] on training predictions
    p_xgb_pure_train = xgb_pure.predict_proba(X_train_pure)
    best_w = 0.5
    best_brier = 999
    for w in np.linspace(0.0, 1.0, 101):
        blend_train = w * p_bayes_train + (1.0 - w) * p_xgb_pure_train
        score = multi_brier_score(y_train, blend_train)
        if score < best_brier:
            best_brier = score
            best_w = w
            
    print(f"Optimal Ensemble Stacking Weight: {best_w*100:.1f}% Bayesian + {(1-best_w)*100:.1f}% XGBoost")
    p_stacked_test = best_w * p_bayes_test + (1.0 - best_w) * p_xgb_pure_test
    
    # 7. Benchmark against Closing Bookmaker Odds
    p_market_test = test_df[["market_p_home", "market_p_draw", "market_p_away"]].values
    
    # 8. Evaluation Metrics
    models = {
        "1. Pure Bayesian Dixon-Coles": p_bayes_test,
        "2. Pure XGBoost (Context Only)": p_xgb_pure_test,
        "3. Hybrid 1: Feature Fusion (XGB + Bayes)": p_xgb_hybrid_test,
        "4. Hybrid 2: Probability Stacking (Ensemble)": p_stacked_test,
        "5. Benchmark: Closing Market Odds (Bet365)": p_market_test
    }
    
    results = []
    for name, probs in models.items():
        brier = multi_brier_score(y_test, probs)
        logloss = log_loss(y_test, probs)
        results.append({
            "Model Name": name,
            "Multi-Class Brier Score": round(float(brier), 4),
            "Log-Loss": round(float(logloss), 4)
        })
        
    df_eval = pd.DataFrame(results).sort_values("Multi-Class Brier Score", ascending=True)
    
    print("\n==================================================================================")
    print("               FINAL OUT-OF-SAMPLE TOURNAMENT SCORECARD (LOWER IS BETTER)        ")
    print("==================================================================================")
    print(df_eval.to_string(index=False))

    # Feature Importance of Hybrid XGBoost
    hybrid_cols = context_cols + list(bayes_feats_train.columns)
    importances = pd.DataFrame({
        "Feature": hybrid_cols,
        "Importance": xgb_hybrid.feature_importances_
    }).sort_values("Importance", ascending=False)
    
    print("\n--- Top Features Driven by the Hybrid Model ---")
    print(importances.head(8).to_string(index=False))

if __name__ == "__main__":
    run_tournament("premier_league")

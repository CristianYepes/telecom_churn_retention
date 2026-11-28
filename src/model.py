"""Model comparison, ranking quality reweighted to the real population, and SHAP drivers grouped into levers."""
import lightgbm as lgb
import xgboost as xgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import lib
from style import ACCENT, GREY, LIGHT_GREY, NAVY

PI_R = 0.02
PI_S = 49562 / 100000

LEVERS = {
    "Contract cycle": ["months", "in_renewal_window"],
    "Handset": ["eqpdays", "hnd_price", "hnd_webcap", "refurb_new", "models", "phones",
                "dualband", "new_cell", "handset_age_vs_tenure"],
    "Network quality": ["drops_per_attempt"],
    "Billing and plan": ["rev_Mean", "totmrc_Mean", "ovrmou_Mean", "ovrrev_Mean", "vceovr_Mean",
                         "datovr_Mean", "change_rev", "totrev", "adjrev", "avgrev", "avg3rev",
                         "avg6rev", "revenue_trend", "overage_share"],
    "Account and credit": ["crclscod", "asl_flag", "uniqsubs", "actvsubs", "creditcd",
                           "custcare_Mean", "ccrndmou_Mean", "cc_mou_Mean"],
    "Household (not actionable)": ["prizm_social_one", "area", "ownrent", "lor", "dwlltype", "marital",
                                   "adults", "infobase", "income", "numbcars", "HHstatin", "dwllsize",
                                   "forgntvl", "ethnic", "kid0_2", "kid3_5", "kid6_10", "kid11_15",
                                   "kid16_17", "truck", "rv"],
}


def lever_of(column):
    for lever, columns in LEVERS.items():
        if column in columns:
            return lever
    if column.startswith(("drop_", "blck_", "unan_")):
        return "Network quality"
    return "Usage"


def make_lgbm():
    return lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                              random_state=lib.SEED, deterministic=True,
                              force_col_wise=True, verbose=-1)


def make_xgb():
    return xgb.XGBClassifier(n_estimators=600, learning_rate=0.03, max_depth=6, subsample=0.8,
                             colsample_bytree=0.7, tree_method="hist", enable_categorical=True,
                             max_cat_to_onehot=1, random_state=lib.SEED, eval_metric="logloss", n_jobs=8)


def make_logistic(X):
    numeric = X.select_dtypes("number").columns.tolist()
    prepare = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=50), lib.CATEGORICAL),
    ])
    return lambda: make_pipeline(prepare, LogisticRegression(max_iter=3000, C=1.0))


def cv_summary(aucs):
    return {"mean": float(np.mean(aucs)), "std": float(np.std(aucs)), "folds": aucs}


def population_capture(y, p, weights, cutoffs=(0.10, 0.20)):
    """Share of real leavers that falls in the top X% of customers by risk,
    with customers weighted to the real population."""
    order = np.argsort(-p)
    cum_weight = np.cumsum(weights[order]) / weights.sum()
    cum_churn = np.cumsum((weights * y)[order]) / (weights * y).sum()
    return {cutoff: float(cum_churn[np.searchsorted(cum_weight, cutoff)]) for cutoff in cutoffs}, cum_weight, cum_churn


def figure_models(save_fig, base, lr, xg, lg):
    names = ["Always 'stay'\n(baseline)", "Logistic\nregression", "XGBoost", "LightGBM"]
    values = [base, lr["mean"], xg["mean"], lg["mean"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.barh(range(4), values, color=[LIGHT_GREY, GREY, GREY, ACCENT], height=0.6)
    for i, v in enumerate(values):
        ax.text(v + 0.004, i, f"{v:.3f}", va="center", fontsize=12,
                color=ACCENT if i == 3 else "#1A1A1A", fontweight="heavy" if i == 3 else "normal")
    ax.set_yticks(range(4), names)
    ax.set_xlim(0.45, max(values) + 0.06)
    ax.set_xlabel("ROC-AUC, 5-fold cross-validation (0.5 = coin flip)")
    save_fig(fig, "f5_models")


def figure_capture(save_fig, cum_weight, cum_churn, capture):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(cum_weight * 100, cum_churn * 100, color=NAVY, lw=2.2)
    ax.plot([0, 100], [0, 100], color=GREY, lw=1, ls="--")
    for cutoff, value in capture.items():
        ax.plot(cutoff * 100, value * 100, "o", color=ACCENT, ms=7)
        ax.annotate(f"top {cutoff:.0%}: {value:.0%} of leavers", (cutoff * 100, value * 100),
                    xytext=(12, -14), textcoords="offset points", color=ACCENT, fontsize=11)
    ax.text(62, 52, "random targeting", color=GREY, fontsize=10, rotation=28)
    ax.set_xlabel("Customers contacted, ranked by model risk (%)")
    ax.set_ylabel("Share of all leavers reached (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    save_fig(fig, "f6_capture")


def figure_levers(save_fig, lever_weight):
    series = pd.Series(lever_weight).sort_values()
    actionable = {"Contract cycle", "Handset"}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.barh(series.index, series.values * 100,
            color=[ACCENT if n in actionable else LIGHT_GREY for n in series.index], height=0.6)
    for i, v in enumerate(series.values):
        ax.text(v * 100 + 0.5, i, f"{v:.0%}", va="center", fontsize=11)
    ax.set_xlabel("Share of the model's explanation (mean |SHAP|, %)")
    ax.set_xlim(0, series.max() * 100 * 1.2)
    save_fig(fig, "f7_levers")


def run(df, record, save_fig):
    X_base, y = lib.prepare_X(df)
    X, _ = lib.prepare_X(lib.add_features(df))

    lr = cv_summary(lib.cv_oof(X_base, y, make_logistic(X_base))[1])
    lg_base = cv_summary(lib.cv_oof(X_base, y, make_lgbm)[1])
    xg = cv_summary(lib.cv_oof(X, y, make_xgb)[1])
    oof, aucs = lib.cv_oof(X, y, make_lgbm)
    lg = cv_summary(aucs)
    lg_rep = cv_summary(lib.cv_oof(X, y, make_lgbm)[1])

    record("cv_auc_baseline", 0.5, "model", kind="definition")
    record("cv_auc_lr", lr["mean"], "model", **lr)
    record("cv_auc_lgbm_no_features", lg_base["mean"], "model", **lg_base)
    record("cv_auc_xgb", xg["mean"], "model", **xg)
    record("cv_auc_lgbm", lg["mean"], "model", **lg)
    record("cv_auc_lgbm_rep", lg_rep["mean"], "model", **lg_rep)
    record("delta_auc_features", round(lg["mean"] - lg_base["mean"], 4), "model")
    best_complex = "LightGBM" if lg["mean"] >= xg["mean"] else "XGBoost"
    auc_complex = max(lg["mean"], xg["mean"])
    chosen = best_complex if auc_complex >= lr["mean"] + 0.01 else "LogisticRegression"
    record("chosen_model", chosen, "model",
           rule="the better of LightGBM and XGBoost, only if it beats logistic regression by 0.01 AUC or more")

    univ = lib.univariate_auc(X, y)
    best = max(univ, key=univ.get)
    record("univariate_auc_max", round(univ[best], 3), "model", feature=best)

    record("churn_by_decile", [round(v, 4) for v in lib.churn_by_decile(y, oof)], "model", note="sample rates")
    record("oof_mean", round(float(oof.mean()), 4), "model")
    record("brier", round(float(brier_score_loss(y, oof)), 4), "model")
    record("accuracy_threshold_05", round(float(accuracy_score(y, oof >= 0.5)), 4), "model",
           note="only for comparison with the tutorial's 0.6368")

    weights = lib.population_weights(y, PI_R)
    p_real = lib.correct_prior(oof, PI_S, PI_R)
    record("pi_r", PI_R, "assumption", kind="assumption", reference="[1] FCC 2003: 1.5-3% a month")
    record("p_r_weighted_mean", round(float(np.average(p_real, weights=weights)), 5), "model")
    capture, cum_weight, cum_churn = population_capture(y, oof, weights)
    record("capture_top10_pop", round(capture[0.10], 3), "model")
    record("capture_top20_pop", round(capture[0.20], 3), "model")

    contrib = lib.oof_contributions(X, y, make_lgbm)
    feature_weight = contrib.abs().mean()
    lever_weight = feature_weight.groupby(feature_weight.index.map(lever_of)).sum()
    lever_weight = (lever_weight / lever_weight.sum()).round(4)
    record("lever_weights", lever_weight.to_dict(), "model", note="mean |SHAP| grouped by lever")
    top_features = feature_weight.sort_values(ascending=False).head(10)
    record("top10_features_shap", {k: round(float(v), 4) for k, v in top_features.items()}, "model")

    figure_models(save_fig, 0.5, lr, xg, lg)
    figure_capture(save_fig, cum_weight, cum_churn, capture)
    figure_levers(save_fig, lever_weight.to_dict())
    return oof

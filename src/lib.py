"""Pure functions: data loading, cross-validation, prior correction, campaign maths,
Monte Carlo and A/B sample size. No file output and no plotting here."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

SEED = 42
N_FOLDS = 5
CATEGORICAL = [
    "new_cell", "crclscod", "asl_flag", "prizm_social_one", "area", "dualband",
    "refurb_new", "hnd_webcap", "ownrent", "dwlltype", "marital", "infobase",
    "HHstatin", "dwllsize", "ethnic", "kid0_2", "kid3_5", "kid6_10",
    "kid11_15", "kid16_17", "creditcd",
]
MISSING_CATEGORY = "Missing"


# ---------- Data ----------

def load_and_join(data_dir: Path) -> pd.DataFrame:
    """Reads Record.csv and Client.csv, joins them 1:1 on Customer_ID (fails if not 1:1)
    and treats impossible values: eqpdays < 0 becomes NaN.
    Returns 100000 rows x 100 columns."""
    record = pd.read_csv(Path(data_dir) / "Record.csv")
    client = pd.read_csv(Path(data_dir) / "Client.csv")
    df = record.merge(client, on="Customer_ID", how="inner", validate="one_to_one")
    if len(df) != len(record) or len(df) != len(client):
        raise ValueError(f"the join loses rows: record {len(record)}, client {len(client)}, joined {len(df)}")
    df["eqpdays"] = df["eqpdays"].where(df["eqpdays"] >= 0)
    return df


def prepare_X(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Returns (X, y). X without Customer_ID or churn; the 21 CATEGORICAL columns as dtype
    category, with NaN turned into the MISSING_CATEGORY level. y = churn (0/1)."""
    X = df.drop(columns=["Customer_ID", "churn"]).copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype("object").fillna(MISSING_CATEGORY).astype(str).astype("category")
    return X, df["churn"].to_numpy()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features with a business reason behind them. Division by zero -> NaN."""
    def ratio(a, b):
        return a / b.where(b != 0)

    d = df.copy()
    d["in_renewal_window"] = d["months"].between(10, 13).astype(int)
    d["handset_age_vs_tenure"] = ratio(d["eqpdays"], d["months"] * 30.4)
    d["usage_trend"] = ratio(d["change_mou"], d["avg3mou"])
    d["drops_per_attempt"] = ratio(d["drop_blk_Mean"], d["attempt_Mean"])
    d["revenue_trend"] = ratio(d["change_rev"], d["avg3rev"])
    d["overage_share"] = ratio(d["ovrrev_Mean"], d["rev_Mean"])
    return d


# ---------- Model ----------

def cv_oof(X: pd.DataFrame, y: np.ndarray, make_model, seed: int = SEED,
           n_folds: int = N_FOLDS) -> tuple[np.ndarray, list[float]]:
    """StratifiedKFold(n_folds, shuffle, seed). make_model() returns a fresh
    sklearn estimator. Returns (out-of-fold predictions, AUC of each fold)."""
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    oof, aucs = np.zeros(len(y)), []
    for train, valid in folds.split(X, y):
        model = make_model()
        model.fit(X.iloc[train], y[train])
        oof[valid] = model.predict_proba(X.iloc[valid])[:, 1]
        aucs.append(float(roc_auc_score(y[valid], oof[valid])))
    return oof, aucs


def oof_contributions(X: pd.DataFrame, y: np.ndarray, make_model, seed: int = SEED,
                      n_folds: int = N_FOLDS) -> pd.DataFrame:
    """Out-of-fold TreeSHAP with LightGBM pred_contrib, in log-odds.
    Same folds as cv_oof; one column per feature."""
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    contrib = np.zeros((len(y), X.shape[1]))
    for train, valid in folds.split(X, y):
        model = make_model()
        model.fit(X.iloc[train], y[train])
        contrib[valid] = model.predict(X.iloc[valid], pred_contrib=True)[:, :-1]
    return pd.DataFrame(contrib, columns=X.columns, index=X.index)


def univariate_auc(df: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    """AUC of each numeric feature on its own, symmetrised (max(auc, 1-auc)), ignoring NaN."""
    result = {}
    for col in df.select_dtypes("number").columns:
        present = df[col].notna().to_numpy()
        if present.sum() and len(np.unique(y[present])) == 2:
            auc = roc_auc_score(y[present], df[col].to_numpy()[present])
            result[col] = float(max(auc, 1 - auc))
    return result


def churn_by_decile(y: np.ndarray, p: np.ndarray) -> list[float]:
    """Churn rate in each decile of p, from the lowest (1) to the highest (10)."""
    decile = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    return pd.Series(y).groupby(decile.to_numpy()).mean().tolist()


# ---------- Business ----------

def correct_prior(p_s, pi_s: float, pi_r: float):
    """Prior correction (Elkan 2001): moves a probability estimated on the sample
    (churn pi_s) to the real population (churn pi_r).
    k = [pi_r/(1-pi_r)] / [pi_s/(1-pi_s)];  p_r = k·p_s / (k·p_s + 1 - p_s)."""
    k = (pi_r / (1 - pi_r)) / (pi_s / (1 - pi_s))
    p_s = np.asarray(p_s, dtype=float)
    return k * p_s / (k * p_s + 1 - p_s)


def population_weights(y: np.ndarray, pi_r: float, pi_s: float | None = None) -> np.ndarray:
    """Weight of each sample row so that the sample represents the real population:
    churn -> pi_r/pi_s; no churn -> (1-pi_r)/(1-pi_s).
    pi_s is the churn rate of the full sample; pass it explicitly when y is a subset."""
    y = np.asarray(y)
    pi_s = y.mean() if pi_s is None else pi_s
    return np.where(y == 1, pi_r / pi_s, (1 - pi_r) / (1 - pi_s))


def saved_value(arpu, margin: float, horizon_months: int):
    """Margin kept by one saved customer: margin · ARPU · horizon."""
    return margin * np.asarray(arpu, dtype=float) * horizon_months


def campaign(p_r, value, s: float, a: float, c_contact: float, c_offer: float,
             w=None) -> dict:
    """Result of a campaign over the targeted customers (w = weights, default 1).
    saved = Σ w·p_r·s ; benefit = Σ w·p_r·s·value ;
    cost = Σ w·(c_contact + a·c_offer) ; net = benefit - cost."""
    p_r = np.asarray(p_r, dtype=float)
    w = np.ones_like(p_r) if w is None else np.asarray(w, dtype=float)
    saved = float(np.sum(w * p_r * s))
    benefit = float(np.sum(w * p_r * s * np.asarray(value, dtype=float)))
    cost = float(np.sum(w) * (c_contact + a * c_offer))
    return {"customers": float(np.sum(w)), "saved": saved, "benefit": benefit,
            "cost": cost, "net": benefit - cost}


def optimal_campaign(p_r, value, s: float, a: float, c_contact: float, c_offer: float,
                     w=None) -> dict:
    """Campaign only over the customers who pay off: expected saved value
    (p_r·s·value) larger than their cost (c_contact + a·c_offer)."""
    p_r, value = np.asarray(p_r, dtype=float), np.asarray(value, dtype=float)
    w = np.ones_like(p_r) if w is None else np.asarray(w, dtype=float)
    pays_off = p_r * s * value > c_contact + a * c_offer
    return campaign(p_r[pays_off], value[pays_off], s, a, c_contact, c_offer, w[pays_off])


def break_even_s(p_r, value, a: float, c_contact: float, c_offer: float,
                 w=None) -> float:
    """Save rate s* that makes net = 0: cost / Σ w·p_r·value."""
    result = campaign(p_r, value, 1.0, a, c_contact, c_offer, w)
    if result["benefit"] == 0:
        return float("inf")
    return result["cost"] / result["benefit"]


def monte_carlo(p_s, value, y_sample, pi_s: float, ranges: dict, n: int,
                seed: int = SEED, recalibrate: bool = False) -> np.ndarray:
    """n scenarios: draws pi_r, s, a, c_contact and c_offer from `ranges`, corrects the prior,
    reweights and returns the net of each scenario. Each range is (min, max) -> uniform,
    or (min, base, max) -> triangular with its mode at the base value.
    If `ranges` has "margin", value is multiplied by it.
    recalibrate=True: in each scenario only the customers who pay off with those
    parameters are contacted (what the company does once the pilot has measured them).
    Same seed -> same result."""
    rng = np.random.default_rng(seed)

    def draw(r):
        if r[0] == r[-1]:
            return r[0]
        return rng.uniform(*r) if len(r) == 2 else rng.triangular(*r)

    nets = np.empty(n)
    for i in range(n):
        x = {k: draw(ranges[k]) for k in ("pi_r", "s", "a", "c_contact", "c_offer")}
        margin = draw(ranges["margin"]) if "margin" in ranges else 1.0
        p_r = correct_prior(p_s, pi_s, x["pi_r"])
        w = population_weights(y_sample, x["pi_r"], pi_s)
        compute = optimal_campaign if recalibrate else campaign
        nets[i] = compute(p_r, margin * np.asarray(value), x["s"], x["a"],
                          x["c_contact"], x["c_offer"], w)["net"]
    return nets


def n_per_group(p1: float, p2: float, alpha: float = 0.05,
                power: float = 0.8) -> int:
    """Per-group size of a two-proportion A/B test (normal approximation, two-sided):
    n = (z_{1-a/2}·sqrt(2·pm·(1-pm)) + z_{power}·sqrt(p1(1-p1)+p2(1-p2)))² / (p1-p2)²,
    with pm = (p1+p2)/2, rounded up."""
    if p1 == p2:
        raise ValueError("p1 equals p2: there is no effect to detect")
    z_a, z_b = norm.ppf(1 - alpha / 2), norm.ppf(power)
    pm = (p1 + p2) / 2
    n = (z_a * np.sqrt(2 * pm * (1 - pm)) + z_b * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / (p1 - p2) ** 2
    return int(np.ceil(n))

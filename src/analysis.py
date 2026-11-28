"""Full analysis: writes outputs/numbers.json and outputs/figures/*.png.
Usage: python -I src/analysis.py [--until EDA|MODEL|BUSINESS]

Every churn rate in this file is a SAMPLE rate (the sample is balanced, 49.6% churn).
The slides show relative risks (odds ratios) or rates corrected to the real prior.
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import pandas as pd  # noqa: E402

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import lib  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = SRC.parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
FIG = OUTPUTS / "figures"
NUMBERS = OUTPUTS / "numbers.json"
STAGES = ["EDA", "MODEL", "BUSINESS"]

from style import ACCENT, FONT, GREY, LIGHT_GREY, NAVY  # noqa: E402

N = {}


def record(key, value, source, n=None, kind="measured", **extra):
    """Stores one number with where it came from; numbers.json is the only source of the figures in the slides."""
    N[key] = {"value": value, "source": f"analysis.py · {source}", "kind": kind, **({"n": n} if n is not None else {}), **extra}


def odds(p):
    return p / (1 - p)


def odds_ratio(y_a, y_b):
    return float(odds(np.mean(y_a)) / odds(np.mean(y_b)))


def bootstrap_ci_or(y_a, y_b, reps=2000, seed=lib.SEED):
    rng = np.random.default_rng(seed)
    y_a, y_b = np.asarray(y_a), np.asarray(y_b)
    ors = []
    for _ in range(reps):
        a = y_a[rng.integers(0, len(y_a), len(y_a))]
        b = y_b[rng.integers(0, len(y_b), len(y_b))]
        ors.append(odds_ratio(a, b))
    return [float(np.percentile(ors, 2.5)), float(np.percentile(ors, 97.5))]


def save_fig(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


# ---------- EDA ----------

def eda_quality(df):
    record("n_customers", len(df), "eda_quality")
    record("n_columns", df.shape[1], "eda_quality")
    record("sample_churn_pct", round(df.churn.mean() * 100, 2), "eda_quality", n=len(df))
    missing = (df.isna().mean() * 100).sort_values(ascending=False)
    record("missing_top_pct", {k: round(v, 1) for k, v in missing.head(8).items()}, "eda_quality")
    record("cols_missing_over_20pct", int((missing > 20).sum()), "eda_quality")
    raw = pd.read_csv(DATA / "Client.csv", usecols=["eqpdays"]).eqpdays
    record("eqpdays_negative", int((raw < 0).sum()), "eda_quality", note="in the raw CSV; load_and_join sets them to NaN")
    record("rev_nan", int(df.rev_Mean.isna().sum()), "eda_quality")
    record("rev_negative", int((df.rev_Mean < 0).sum()), "eda_quality")
    record("rev_p99", round(float(df.rev_Mean.quantile(0.99)), 2), "eda_quality")
    record("rev_median", round(float(df.rev_Mean.median()), 2), "eda_quality")
    record("rev_mean", round(float(df.rev_Mean.mean()), 2), "eda_quality")
    record("area_top", df.area.value_counts().head(5).to_dict(), "eda_quality")
    record("n_areas", int(df.area.nunique()), "eda_quality")


def eda_months(df):
    ref = df[df.months.between(7, 9)].churn
    m11, m1112 = df[df.months == 11].churn, df[df.months.between(11, 12)].churn
    record("or_m11_vs_m7_9", round(odds_ratio(m11, ref), 2), "eda_months", n=[len(m11), len(ref)],
           ci95=[round(x, 2) for x in bootstrap_ci_or(m11, ref)])
    record("or_m11_12_vs_m7_9", round(odds_ratio(m1112, ref), 2), "eda_months", n=[len(m1112), len(ref)],
           ci95=[round(x, 2) for x in bootstrap_ci_or(m1112, ref)])
    record("n_m11_12", int(len(m1112)), "eda_months")
    pi_s, pi_r = df.churn.mean(), 0.02
    record("oversampling_factor", round(float(pi_s / pi_r), 1), "eda_months", note="sample churn / assumed real churn (2%)")
    for name, group in (("m7_9", ref), ("m11_12", m1112)):
        real = float(lib.correct_prior(group.mean(), pi_s, pi_r))
        record(f"estimated_real_churn_{name}_pct", round(real * 100, 1), "eda_months",
               note="monthly churn corrected to 2% (Elkan 2001)")
    record("sample_pct_m11_12", round(len(m1112) / len(df) * 100, 1), "eda_months")
    months = list(range(6, 31))
    t = df[df.months.isin(months)].groupby("months").churn.agg(["mean", "size"])
    rr = [odds(t.loc[m, "mean"]) / odds(ref.mean()) for m in months]
    record("or_by_month_6_30", {int(m): round(float(r), 2) for m, r in zip(months, rr)}, "eda_months",
           n={int(m): int(t.loc[m, "size"]) for m in months})
    fig, ax = plt.subplots(figsize=(10, 6.4))
    colors = [ACCENT if m in (11, 12) else (NAVY if m in (7, 8, 9) else LIGHT_GREY) for m in months]
    ax.bar(months, rr, color=colors, width=0.75)
    ax.axhline(1, color=GREY, lw=0.8, ls="--")
    for m, r in zip(months, rr):
        if m in (11, 12):
            ax.text(m, r + 0.08, f"{r:.1f}×", ha="center", va="bottom", fontsize=12,
                    color=ACCENT, fontweight="bold")
    ax.set_xticks(months)
    ax.set_xlabel("Months in service at observation")
    ax.set_ylabel("Churn risk vs months 7–9 (odds ratio)")
    ax.set_ylim(0, max(rr) * 1.18)
    ax.text(8, 1.32, "baseline\nmonths 7–9 = 1×", color=NAVY, ha="center", va="bottom", fontsize=10.5)
    save_fig(fig, "f1_renewal_cliff")


def eda_handset(df):
    d = df[df.eqpdays.notna()]
    d = d.assign(band=pd.cut(d.months, [0, 10, 13, 100], labels=["≤10", "11–13", ">13"]),
                 phone=np.where(d.eqpdays > 300, "old", "new"))
    ref = d[(d.band == ">13") & (d.phone == "new")].churn
    res = {}
    for b in ["≤10", "11–13", ">13"]:
        for ph in ["new", "old"]:
            g = d[(d.band == b) & (d.phone == ph)].churn
            res[f"{b}|{ph}"] = {"or": round(odds_ratio(g, ref), 2), "n": int(len(g))}
    record("or_band_phone_vs_over13_new", res, "eda_handset")
    old = d[(d.band == ">13") & (d.phone == "old")].churn
    record("or_old_vs_new_phone_over13", round(odds_ratio(old, ref), 2), "eda_handset",
           n=[len(old), len(ref)], ci95=[round(x, 2) for x in bootstrap_ci_or(old, ref)])
    record("corr_months_eqpdays", round(float(df[["months", "eqpdays"]].corr().iloc[0, 1]), 3), "eda_handset")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(3)
    new_v = [res[f"{b}|new"]["or"] for b in ["≤10", "11–13", ">13"]]
    old_v = [res[f"{b}|old"]["or"] for b in ["≤10", "11–13", ">13"]]
    ax.bar(x - 0.19, new_v, 0.36, color=LIGHT_GREY)
    ax.bar(x + 0.19, old_v, 0.36, color=ACCENT)
    for i in range(3):
        ax.text(x[i] - 0.19, new_v[i] + 0.03, f"{new_v[i]:.1f}×", ha="center", fontsize=11, color=GREY)
        ax.text(x[i] + 0.19, old_v[i] + 0.03, f"{old_v[i]:.1f}×", ha="center", fontsize=11,
                color=ACCENT, fontweight="bold")
    ax.set_xticks(x, ["≤10 months", "11–13 months\n(renewal window)", ">13 months"])
    ax.set_ylabel("Churn risk vs >13 months, newer phone")
    ax.legend(handles=[Patch(color=LIGHT_GREY, label="phone ≤300 days old"), Patch(color=ACCENT, label="phone >300 days old")],
              loc="upper left", frameon=False, fontsize=11)
    ax.set_ylim(0, max(new_v + old_v) * 1.2)
    save_fig(fig, "f2_handset")


def eda_usage(df):
    q = pd.qcut(df.change_mou, 5, labels=False)
    t = df.groupby(q).churn.agg(["mean", "size"])
    ref = df[q == 2].churn
    rr = [odds(t.loc[i, "mean"]) / odds(ref.mean()) for i in range(5)]
    drop = df[q == 0].churn
    record("or_usage_drop_q1_vs_q3", round(odds_ratio(drop, ref), 2), "eda_usage", n=[len(drop), len(ref)],
           ci95=[round(x, 2) for x in bootstrap_ci_or(drop, ref)])
    record("or_change_mou_quintiles_vs_q3", [round(float(r), 2) for r in rr], "eda_usage")
    record("change_mou_q1_cutoff", round(float(df.change_mou.quantile(0.2)), 1), "eda_usage",
           note="upper bound of quintile 1 (minutes/month vs the 3-month average)")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(range(5), rr, color=[ACCENT] + [LIGHT_GREY] * 4, width=0.7)
    for i, r in enumerate(rr):
        ax.text(i, r + 0.02, f"{r:.2f}×", ha="center", fontsize=11, color=ACCENT if i == 0 else GREY,
                fontweight="bold" if i == 0 else "normal")
    ax.set_xticks(range(5), ["Largest\ndrop", "Q2", "Q3\n(reference)", "Q4", "Largest\nincrease"])
    ax.set_xlabel("Change in monthly minutes vs previous 3-month average (quintiles)")
    ax.set_ylabel("Churn risk vs Q3")
    ax.axhline(1, color=GREY, lw=0.8, ls="--")
    ax.set_ylim(0, max(rr) * 1.2)
    save_fig(fig, "f3_usage")


def eda_ruled_out(df):
    ov = odds_ratio(df[df.ovrrev_Mean.fillna(0) > 0].churn, df[df.ovrrev_Mean.fillna(0) == 0].churn)
    cc = odds_ratio(df[df.custcare_Mean.fillna(0) > 0].churn, df[df.custcare_Mean.fillna(0) == 0].churn)
    qb = pd.qcut(df.drop_blk_Mean, 5, labels=False, duplicates="drop")
    rate = df.drop_blk_Mean / df.attempt_Mean.replace(0, np.nan)
    qt = pd.qcut(rate, 5, labels=False, duplicates="drop")
    raw = odds_ratio(df[qb == qb.max()].churn, df[qb == 0].churn)
    per_attempt = odds_ratio(df[qt == qt.max()].churn, df[qt == 0].churn)
    record("or_overage_yes_vs_no", round(ov, 2), "eda_ruled_out")
    record("or_customer_care_yes_vs_no", round(cc, 2), "eda_ruled_out")
    record("or_drops_raw_q5_vs_q1", round(raw, 2), "eda_ruled_out")
    record("or_drops_per_attempt_q5_vs_q1", round(per_attempt, 2), "eda_ruled_out")
    labels = ["Pays overage\nvs not", "Called customer care\nvs not", "Most dropped calls\n(raw count)", "Most dropped calls\n(per attempt)"]
    vals = [ov, cc, raw, per_attempt]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    cols = [LIGHT_GREY, LIGHT_GREY, LIGHT_GREY, NAVY]
    ax.barh(range(4)[::-1], vals, color=cols, height=0.6)
    ax.axvline(1, color=GREY, lw=0.8, ls="--")
    for i, v in zip(range(4)[::-1], vals):
        ax.text(v + 0.01, i, f"{v:.2f}×", va="center", fontsize=11)
    ax.set_yticks(range(4)[::-1], labels)
    ax.set_xlabel("Churn risk (odds ratio; 1.0 = no effect)")
    ax.set_xlim(0, max(vals) * 1.25)
    save_fig(fig, "f4_ruled_out")


def main(argv=None):
    argv = sys.argv if argv is None else argv
    until = argv[argv.index("--until") + 1] if "--until" in argv else "BUSINESS"
    if until not in STAGES:
        raise ValueError(f"--until must be one of {STAGES}, got {until!r}")
    if not (DATA / "Client.csv").exists() or not (DATA / "Record.csv").exists():
        raise FileNotFoundError(f"Client.csv and Record.csv must be in {DATA} (see data/README.md)")
    df = lib.load_and_join(DATA)
    record("figure_font", FONT, "style", kind="config")
    eda_quality(df)
    eda_months(df)
    eda_handset(df)
    eda_usage(df)
    eda_ruled_out(df)
    if STAGES.index(until) >= 1:
        import model
        oof = model.run(df, record, save_fig)
    if STAGES.index(until) >= 2:
        import business
        business.run(df, oof, record, save_fig)
    # A partial run updates only its own keys and keeps the rest of the previous numbers.json.
    previous = json.loads(NUMBERS.read_text()) if NUMBERS.exists() and until != "BUSINESS" else {}
    previous.update(N)
    OUTPUTS.mkdir(exist_ok=True)
    NUMBERS.write_text(json.dumps(previous, indent=1, ensure_ascii=False) + "\n")
    print(f"numbers.json: {len(previous)} keys; figures in {FIG.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()

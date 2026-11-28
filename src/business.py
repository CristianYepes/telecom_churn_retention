"""Business case of the two plays, Renewal and Upgrade: targeting, comparison with offering
everyone, tornado, Monte Carlo before and after the pilot, and pilot design."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import lib
from style import ACCENT, GREY, LIGHT_GREY, NAVY

PI_S = 49562 / 100000

# Base assumptions and ranges, fixed on 2026-11-28. Sources are numbered as in REFERENCES.md.
ASSUMPTIONS = {
    "pi_r": {"base": 0.02, "range": (0.009, 0.03), "source": "[1] FCC 2003; [4] Verizon 2025"},
    "margin": {"base": 0.40, "range": (0.30, 0.45), "source": "[4] Verizon 43.0%, [5] AT&T 43.4% EBITDA"},
    "horizon_months": {"base": 36, "range": (24, 50),
                       "source": "discounted expected life: 2% churn/month and 7-10% a year -> 35-38 months; 50 undiscounted"},
    "s": {"base": 0.20, "range": (0.05, 0.40), "source": "assumption; same value as the example in [9]"},
    "a": {"base": 0.30, "range": (0.20, 0.60), "source": "assumption"},
    "c_contact": {"base": 2.0, "range": (1.0, 5.0), "source": "assumption: digital contact, phone call only for the highest-value customers"},
    "c_offer_renewal": {"base": 50.0, "range": (25.0, 100.0), "source": "assumption: renewal credit"},
    "c_offer_upgrade": {"base": 100.0, "range": (50.0, 150.0), "source": "median hnd_price = 99.99 in the data"},
}
BASE = {k: v["base"] for k, v in ASSUMPTIONS.items()}


def prepare(df, oof):
    d = lib.add_features(df)
    arpu = d["rev_Mean"].clip(lower=0, upper=d["rev_Mean"].quantile(0.99))
    d["arpu"] = arpu.fillna(arpu.median())
    d["p_s"] = oof
    d["renewal"] = d["in_renewal_window"] == 1
    d["upgrade"] = (d["months"] > 13) & (d["eqpdays"] > 300)
    return d


def play_values(d, play, x):
    """Real probability, value of saving and population weight of the customers eligible for a play."""
    g = d[d[play]]
    p_r = lib.correct_prior(g["p_s"].to_numpy(), PI_S, x["pi_r"])
    value = lib.saved_value(g["arpu"].to_numpy(), x["margin"], x["horizon_months"])
    w = lib.population_weights(g["churn"].to_numpy(), x["pi_r"], PI_S)
    return g, p_r, value, w


def target(p_r, value, x, c_offer):
    """Who to contact: the customers whose expected saved value exceeds their cost."""
    return p_r * x["s"] * value > x["c_contact"] + x["a"] * c_offer


def play_result(d, play, x):
    c_offer = x[f"c_offer_{play}"]
    g, p_r, value, w = play_values(d, play, x)
    chosen = target(p_r, value, x, c_offer)
    r = lib.campaign(p_r[chosen], value[chosen], x["s"], x["a"], x["c_contact"], c_offer, w[chosen])
    r["eligible"] = float(w.sum())
    r["expected_churners"] = float(np.sum(w[chosen] * p_r[chosen]))
    r["break_even_s"] = lib.break_even_s(p_r[chosen], value[chosen], x["a"], x["c_contact"], c_offer, w[chosen])
    r["target_churn"] = r["expected_churners"] / r["customers"] if r["customers"] else 0.0
    return r, (g, p_r, value, w, chosen)


def total_net(d, x):
    return sum(play_result(d, play, x)[0]["net"] for play in ("renewal", "upgrade"))


def profit_curve(p_r, value, w, x, c_offer):
    order = np.argsort(-(p_r * value))
    marginal = w[order] * (p_r[order] * x["s"] * value[order] - x["c_contact"] - x["a"] * c_offer)
    return np.cumsum(w[order]) / w.sum(), np.cumsum(marginal)


def figure_profit(save_fig, d, x):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for play, color, name in (("renewal", ACCENT, "Renewal Play"), ("upgrade", NAVY, "Upgrade Play")):
        _, p_r, value, w = play_values(d, play, x)
        covered, net = profit_curve(p_r, value, w, x, x[f"c_offer_{play}"])
        ax.plot(covered * 100, net / 1000, color=color, lw=2.2)
        i = int(np.argmax(net))
        ax.plot(covered[i] * 100, net[i] / 1000, "o", color=color, ms=7)
        ax.annotate(f"{name}: contact top {covered[i]:.0%}", (covered[i] * 100, net[i] / 1000),
                    xytext=(10, 8), textcoords="offset points", color=color, fontsize=11)
    ax.axhline(0, color=GREY, lw=0.8, ls="--")
    ax.set_xlabel("Eligible customers contacted, highest value-at-risk first (%)")
    ax.set_ylabel("Net margin per monthly cycle ($K)")
    save_fig(fig, "f8_profit_curve")


def tornado(d):
    base = total_net(d, BASE)
    rows = []
    for key, assumption in ASSUMPTIONS.items():
        if "range" not in assumption:
            continue
        low, high = (total_net(d, {**BASE, key: v}) for v in assumption["range"])
        rows.append((key, low - base, high - base))
    return base, sorted(rows, key=lambda f: abs(f[2] - f[1]))


LABELS = {"pi_r": "Real monthly churn", "margin": "Margin", "s": "Save rate", "a": "Offer acceptance",
          "c_contact": "Contact cost", "horizon_months": "Value horizon (months)", "c_offer_renewal": "Renewal credit", "c_offer_upgrade": "Handset subsidy"}


def figure_tornado(save_fig, base, rows):
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, (key, low, high) in enumerate(rows):
        ax.barh(i, low / 1000, color=LIGHT_GREY, height=0.6)
        ax.barh(i, high / 1000, color=NAVY, height=0.6)
    ax.set_yticks(range(len(rows)), [f"{LABELS[c]} ({_fmt(c, ASSUMPTIONS[c]['range'][0])}–{_fmt(c, ASSUMPTIONS[c]['range'][1])})"
                                     for c, _, _ in rows])
    ax.axvline(0, color="#1A1A1A", lw=0.8)
    ax.set_xlabel(f"Change in net margin per month vs base case (${base / 1000:,.0f}K), $K")
    ax.text(0.99, 0.02, "■ low end   ", transform=ax.transAxes, ha="right", color=GREY, fontsize=10)
    ax.text(0.99, 0.09, "■ high end   ", transform=ax.transAxes, ha="right", color=NAVY, fontsize=10)
    save_fig(fig, "f9_tornado")


def _fmt(key, v):
    if key.startswith("c_"):
        return f"${v:.0f}"
    return f"{v:g}" if key == "horizon_months" else f"{v:.0%}" if v < 1 else f"{v:g}"


def mc_range(key, triangular):
    lo, hi = ASSUMPTIONS[key]["range"]
    return (lo, ASSUMPTIONS[key]["base"], hi) if triangular else (lo, hi)


def monte_carlo_total(d, n=10000, triangular=True):
    """Before the pilot: the customers are fixed (chosen with the base case) and the parameters vary."""
    nets = np.zeros(n)
    for play in ("renewal", "upgrade"):
        _, _, _, _, chosen = play_result(d, play, BASE)[1]
        g = d[d[play]][chosen]
        ranges = {k: mc_range(k, triangular) for k in ("pi_r", "s", "a", "c_contact", "margin")}
        ranges["c_offer"] = mc_range(f"c_offer_{play}", triangular)
        arpu_h = lib.saved_value(g["arpu"].to_numpy(), 1.0, BASE["horizon_months"])
        nets += lib.monte_carlo(g["p_s"].to_numpy(), arpu_h, g["churn"].to_numpy(), PI_S, ranges, n)
    return nets


def monte_carlo_recalibrated(d, n=10000):
    """After the pilot the company knows s and a, and only contacts the customers who pay off."""
    nets = np.zeros(n)
    for play in ("renewal", "upgrade"):
        g = d[d[play]]
        ranges = {k: mc_range(k, True) for k in ("pi_r", "s", "a", "c_contact", "margin")}
        ranges["c_offer"] = mc_range(f"c_offer_{play}", True)
        arpu_h = lib.saved_value(g["arpu"].to_numpy(), 1.0, BASE["horizon_months"])
        nets += lib.monte_carlo(g["p_s"].to_numpy(), arpu_h, g["churn"].to_numpy(), PI_S, ranges, n,
                                recalibrate=True)
    return nets


def pilot_design(renewal, upgrade, months=3):
    """A/B pilot: the customers chosen by the model, half with the offer and half without.
    Returns the size per group, the smallest detectable save rate and the budget."""
    per_group = months * (renewal["customers"] + upgrade["customers"]) / 2
    p1 = (renewal["expected_churners"] + upgrade["expected_churners"]) / (renewal["customers"] + upgrade["customers"])
    detectable = next(s for s in np.arange(0.01, 1.0, 0.01) if lib.n_per_group(p1, p1 * (1 - s)) <= per_group)
    return {"months": months, "customers_per_group": round(per_group), "group_churn": round(p1, 4),
            "min_detectable_s": round(float(detectable), 2),
            "budget": round(months * (renewal["cost"] + upgrade["cost"]) / 2, 2)}


def figure_monte_carlo(save_fig, nets):
    fig, ax = plt.subplots(figsize=(8, 4.2))
    top = np.percentile(nets, 99) / 1000
    ax.hist(np.clip(nets / 1000, None, top), bins=50, color=NAVY)
    ax.axvline(0, color="#1A1A1A", lw=0.8)
    p50 = np.percentile(nets, 50) / 1000
    ax.axvline(p50, color=ACCENT, lw=1.2, ls="--")
    ax.text(p50, ax.get_ylim()[1] * 0.95, f"  median +${p50:,.1f}K", color=ACCENT, fontsize=11, va="top")
    ax.set_xlabel(f"Net margin per monthly cycle after the pilot ($K); last bar = top 1% (≥ ${top:,.0f}K)")
    ax.set_ylabel("Scenarios")
    save_fig(fig, "f10_monte_carlo")


def offer_to_all(d, play, x):
    """What would happen offering the play to every eligible customer, without the model."""
    _, p_r, value, w = play_values(d, play, x)
    return lib.campaign(p_r, value, x["s"], x["a"], x["c_contact"], x[f"c_offer_{play}"], w)


def figure_all_vs_model(save_fig, rows):
    fig, ax = plt.subplots(figsize=(8, 4))
    names = ["Renewal Play", "Upgrade Play"]
    y = np.arange(2)
    everyone = [rows[p]["all"] / 1000 for p in ("renewal", "upgrade")]
    model = [rows[p]["model"] / 1000 for p in ("renewal", "upgrade")]
    ax.barh(y + 0.18, everyone, 0.34, color=LIGHT_GREY)
    ax.barh(y - 0.18, model, 0.34, color=ACCENT)
    for i in range(2):
        inside = abs(everyone[i]) > 600
        ax.text(everyone[i] + 15 if inside else everyone[i] - 15, y[i] + 0.18, f"offer to all: −${-everyone[i]:,.0f}K",
                va="center", ha="left" if inside else "right", fontsize=11)
        ax.text(15, y[i] - 0.18, f"model-targeted: +${model[i]:,.1f}K", va="center", ha="left",
                fontsize=11, color=ACCENT, fontweight="heavy")
    ax.axvline(0, color="#1A1A1A", lw=0.8)
    ax.set_yticks(y, names)
    ax.set_xlim(min(everyone) * 1.05, -min(everyone) * 0.42)
    ax.set_xlabel("Net margin per monthly cycle, per 100,000 customers ($K)")
    save_fig(fig, "f11_all_vs_model")


def run(df, oof, record, save_fig):
    d = prepare(df, oof)
    record("assumptions", {k: {kk: vv for kk, vv in v.items()} for k, v in ASSUMPTIONS.items()}, "business",
           kind="assumption", status="fixed on 2026-11-28")

    total = {"customers": 0.0, "saved": 0.0, "benefit": 0.0, "cost": 0.0, "net": 0.0}
    for play in ("renewal", "upgrade"):
        r, (g, p_r, value, w, chosen) = play_result(d, play, BASE)
        p1 = r["target_churn"]
        viable = r["customers"] > 0 and r["break_even_s"] < 1
        r["ab_n_per_group"] = lib.n_per_group(p1, p1 * (1 - r["break_even_s"])) if viable else None
        record(f"play_{play}", {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}, "business",
               note="per monthly cycle, population of 100,000 customers")
        for k in total:
            total[k] += r[k]

    churners_per_month = BASE["pi_r"] * 100000
    total["churn_after"] = (churners_per_month - total["saved"]) / 100000
    renewal, upgrade = (play_result(d, p, BASE)[0] for p in ("renewal", "upgrade"))
    total["net_first_year"] = renewal["net"] * 12 + upgrade["net"]
    record("total_plays", {k: round(v, 4) for k, v in total.items()}, "business",
           note="net_first_year = Renewal x 12 cycles (the window refills every month) + Upgrade once")

    comparison = {}
    for play in ("renewal", "upgrade"):
        everyone = offer_to_all(d, play, BASE)
        comparison[play] = {"all": everyone["net"], "model": play_result(d, play, BASE)[0]["net"],
                            "customers_all": everyone["customers"]}
    record("all_vs_model", {p: {k: round(v, 2) for k, v in c.items()} for p, c in comparison.items()}, "business")
    record("all_total_net", round(sum(c["all"] for c in comparison.values()), 2), "business",
           note="both plays offered to every eligible customer, per monthly cycle and 100,000 customers")
    figure_all_vs_model(save_fig, comparison)

    base, rows = tornado(d)
    record("tornado", {"base": round(base, 2), **{c: [round(b, 2), round(a, 2)] for c, b, a in rows}}, "business")

    def summary(nets):
        return {"p_net_positive": round(float((nets > 0).mean()), 4), "mean": round(float(nets.mean()), 2),
                **{f"p{q}": round(float(np.percentile(nets, q)), 2) for q in (10, 50, 90)}, "n": len(nets)}

    nets = monte_carlo_recalibrated(d)
    record("monte_carlo_recalibrated", summary(nets), "business",
           note="after the pilot: only customers who pay off with the measured parameters are contacted")
    record("monte_carlo", summary(monte_carlo_total(d)), "business",
           distribution="triangular with mode at the base value; fixed customers chosen with the base case")
    record("pilot", pilot_design(renewal, upgrade), "business", note="per 100,000 customers")
    record("monte_carlo_uniform", summary(monte_carlo_total(d, triangular=False)), "business",
           distribution="uniform over the range (more pessimistic: the ranges are not centred on the base)")

    figure_profit(save_fig, d, BASE)
    figure_tornado(save_fig, base, rows)
    figure_monte_carlo(save_fig, nets)

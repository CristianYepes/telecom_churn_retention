"""Checks for data, model, business maths and deliverables. Each check names the bug it kills.
Usage:
    python -I src/checks.py              # all checks except S7
    python -I src/checks.py --notebook   # also S7: executes the notebook from scratch (slow)

States: PASS, FAIL (includes "not implemented"), PEND (an artifact from a later step is missing).
Exits with code 1 if any check FAILs.

The expected values of the B checks are computed by hand (the calculation is written next to
each one); they do not come from the code under test.
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))
import lib  # noqa: E402

DATA = ROOT / "data"
NUMBERS = ROOT / "outputs" / "numbers.json"
PDF = ROOT / "report" / "the_renewal_cliff.pdf"
NB = ROOT / "notebooks" / "the_renewal_cliff.ipynb"
REFS_TXT = ROOT / "report" / "references.txt"
REFS_MD = ROOT / "REFERENCES.md"
PI_S = 49562 / 100000
# A sentence the course guide planted to detect copy-paste from its examples.
HIDDEN_SENTENCE = "success means creating more business value than the proposal costs to implement"
FILLER_WORDS = ["leverage", "unlock", "seamless", "cutting-edge", "game-changer",
                "revolutionize", "revolutionise", "delve", "harness", "empower",
                "synergy", "holistic", "paradigm", "elevate", "supercharge",
                "in today's", "landscape"]
EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]")


class Pending(Exception):
    pass


CHECKS = []


def check(cid, kills):
    def deco(f):
        CHECKS.append((cid, kills, f))
        return f
    return deco


def close(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


_cache = {}


def data():
    if "df" not in _cache:
        if not (DATA / "Client.csv").exists():
            raise Pending("data/Client.csv and data/Record.csv are missing (see data/README.md)")
        _cache["df"] = lib.load_and_join(DATA)
    return _cache["df"]


def numbers():
    if not NUMBERS.exists():
        raise Pending("outputs/numbers.json is missing (run src/analysis.py)")
    return json.loads(NUMBERS.read_text())


def key(n, k):
    if k not in n:
        raise Pending(f"key '{k}' is missing from numbers.json")
    return n[k]


def pdf_text():
    if not PDF.exists():
        raise Pending("report/the_renewal_cliff.pdf is missing (run src/build_pdf.py)")
    if "pdf" not in _cache:
        _cache["pdf"] = subprocess.run(["pdftotext", "-layout", str(PDF), "-"],
                                       capture_output=True, text=True, check=True).stdout
    return _cache["pdf"]


# ---------------- D: data ----------------

@check("D1", "rows lost or duplicated by the join; impossible values left untreated")
def d1():
    df = data()
    assert df.shape == (100000, 100), f"shape {df.shape}"
    assert df["Customer_ID"].is_unique, "repeated Customer_ID"
    assert (df["eqpdays"] < 0).sum() == 0, "eqpdays < 0 remain"
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        pd.DataFrame({"Customer_ID": [1, 2, 3], "churn": [0, 1, 0], "months": [7, 11, 20]}).to_csv(t / "Record.csv", index=False)
        pd.DataFrame({"Customer_ID": [1, 2, 2], "eqpdays": [10, -5, 30]}).to_csv(t / "Client.csv", index=False)
        try:
            lib.load_and_join(t)
        except NotImplementedError:
            raise
        except Exception:
            return "100000x100, unique IDs, eqpdays<0 treated; a duplicate makes the join fail"
        raise AssertionError("load_and_join accepted a duplicated Customer_ID")


@check("D2", "wrong target or target with gaps")
def d2():
    y = data()["churn"]
    assert y.isna().sum() == 0, "churn has NaN"
    assert set(y.unique()) == {0, 1}, f"values {set(y.unique())}"
    assert close(y.mean(), PI_S, 1e-6), f"mean {y.mean()}"
    return f"0/1, no NaN, mean {y.mean():.5f}"


@check("D3", "leakage: Customer_ID or churn inside X")
def d3():
    X, y = lib.prepare_X(data())
    assert "Customer_ID" not in X.columns and "churn" not in X.columns
    assert X.shape == (100000, 98), f"X {X.shape}"
    assert len(y) == 100000
    return "X 100000x98 without ID or target"


@check("D4", "missing categorical values that silently disappear")
def d4():
    df = data()
    X, _ = lib.prepare_X(df)
    for c in lib.CATEGORICAL:
        assert isinstance(X[c].dtype, pd.CategoricalDtype), f"{c} is not category"
        assert X[c].isna().sum() == 0, f"{c} keeps NaN"
        n_missing = df[c].isna().sum()
        assert (X[c] == lib.MISSING_CATEGORY).sum() == n_missing, f"{c}: missing {n_missing} != '{lib.MISSING_CATEGORY}'"
    return f"{len(lib.CATEGORICAL)} categoricals, NaN -> '{lib.MISSING_CATEGORY}'"


# ---------------- M: model ----------------

@check("M1", "cross-validation not reproducible")
def m1():
    n = numbers()
    a, b = key(n, "cv_auc_lgbm")["folds"], key(n, "cv_auc_lgbm_rep")["folds"]
    assert a == b, f"{a} != {b}"
    return f"two identical runs: {np.round(a, 4).tolist()}"


@check("M2", "choosing a complex model that does not beat the simple one, or an unstable one")
def m2():
    n = numbers()
    lg, lr, xg = key(n, "cv_auc_lgbm"), key(n, "cv_auc_lr"), key(n, "cv_auc_xgb")
    complex_name, auc_c = ("LightGBM", lg["mean"]) if lg["mean"] >= xg["mean"] else ("XGBoost", xg["mean"])
    expected = complex_name if auc_c >= lr["mean"] + 0.01 else "LogisticRegression"
    assert key(n, "chosen_model")["value"] == expected, f"chosen {n['chosen_model']['value']} but the rule gives {expected}"
    chosen = {"LightGBM": lg, "XGBoost": xg}.get(expected, lr)
    assert chosen["std"] < 0.01, f"std {chosen['std']}"
    return f"LGBM {lg['mean']:.4f}, XGB {xg['mean']:.4f}, LR {lr['mean']:.4f} -> {expected}, std {chosen['std']:.4f}"


@check("M3", "target leakage: a single feature that is almost perfect")
def m3():
    v = key(numbers(), "univariate_auc_max")
    assert v["value"] < 0.8, f"{v}"
    return f"max {v['value']:.3f} ({v.get('feature')})"


@check("M4", "a ranking that is useless for the business")
def m4():
    n = numbers()
    dec = key(n, "churn_by_decile")["value"]
    assert len(dec) == 10
    assert dec[-1] >= 1.5 * PI_S, f"decile 10 = {dec[-1]}"
    return f"decile 10 = {dec[-1]:.3f} ({dec[-1] / PI_S:.2f}x the mean)"


@check("M5", "prior correction misapplied or model uncalibrated")
def m5():
    n = numbers()
    om = key(n, "oof_mean")["value"]
    assert abs(om - PI_S) <= 0.01, f"oof_mean {om}"
    pr, pm = key(n, "pi_r")["value"], key(n, "p_r_weighted_mean")["value"]
    assert abs(pm - pr) <= 0.002, f"weighted mean {pm} vs pi_r {pr}"
    return f"oof {om:.4f}; corrected {pm:.4f} vs pi_r {pr:.4f}"


# ---------------- B: business (expected values computed by hand) ----------------
# 3-customer case: p_r = [0.10, 0.05, 0.02], value = [600, 300, 1200],
# s = 0.2, a = 0.5, c_contact = 2, c_offer = 50.
#   saved   = 0.2·(0.10+0.05+0.02) = 0.2·0.17 = 0.034
#   benefit = 0.2·(0.10·600 + 0.05·300 + 0.02·1200) = 0.2·(60+15+24) = 0.2·99 = 19.8
#   cost    = 3·(2 + 0.5·50) = 3·27 = 81
#   net     = 19.8 - 81 = -61.2
# With weights w = [2, 1, 1]:
#   benefit = 0.2·(2·60 + 15 + 24) = 0.2·159 = 31.8 ; cost = 4·27 = 108 ; net = -76.2
P3, V3 = np.array([0.10, 0.05, 0.02]), np.array([600.0, 300.0, 1200.0])


@check("B1", "prior, value or campaign formulas written wrong")
def b1():
    # prior: p_s = 0.5 with pi_s = 0.5 -> p_r = pi_r (k/(k+1) with k = pi_r/(1-pi_r))
    assert close(lib.correct_prior(0.5, 0.5, 0.02), 0.02, 1e-12)
    # p_s = 0.8: odds 4 · k(0.0204082) = 0.0816327 -> p = 0.0816327/1.0816327 = 0.0754717
    assert close(lib.correct_prior(0.8, 0.5, 0.02), 0.0754717, 1e-6)
    # pi_r = pi_s -> nothing changes
    assert close(lib.correct_prior(0.3, 0.4956, 0.4956), 0.3, 1e-12)
    r = np.asarray(lib.correct_prior(np.array([0.5, 0.8]), 0.5, 0.02))
    assert r.shape == (2,) and close(r[1], 0.0754717, 1e-6), "does not accept arrays"
    # value: 0.4 · 50 · 12 = 240
    assert close(lib.saved_value(50, 0.4, 12), 240)
    c = lib.campaign(P3, V3, s=0.2, a=0.5, c_contact=2, c_offer=50)
    assert close(c["saved"], 0.034) and close(c["benefit"], 19.8)
    assert close(c["cost"], 81) and close(c["net"], -61.2), f"{c}"
    cw = lib.campaign(P3, V3, s=0.2, a=0.5, c_contact=2, c_offer=50, w=np.array([2, 1, 1]))
    assert close(cw["benefit"], 31.8) and close(cw["cost"], 108) and close(cw["net"], -76.2), f"{cw}"
    return "prior, value and campaign (with and without weights) = hand calculation"


@check("B2", "value out of nowhere: with no saves the net must be -cost")
def b2():
    c = lib.campaign(P3, V3, s=0.0, a=0.5, c_contact=2, c_offer=50)
    assert close(c["net"], -81) and close(c["benefit"], 0), f"{c}"
    return "s=0 -> net = -81 = -cost"


@check("B3", "flipped sign: more saves must give more net")
def b3():
    nets = [lib.campaign(P3, V3, s=s, a=0.5, c_contact=2, c_offer=50)["net"] for s in (0, 0.1, 0.2, 0.4, 1)]
    assert all(b > a for a, b in zip(nets, nets[1:])), f"{nets}"
    assert close(nets[3], -41.4), f"s=0.4 -> {nets[3]} (by hand: 39.6-81 = -41.4)"
    return "net increasing in s; s=0.4 -> -41.4"


@check("B4", "break-even inconsistent with the campaign")
def b4():
    s_star = lib.break_even_s(P3, V3, a=0.5, c_contact=2, c_offer=50)
    assert close(s_star, 81 / 99, 1e-12), f"s* {s_star} (by hand 81/99 = 0.818182)"
    c = lib.campaign(P3, V3, s=s_star, a=0.5, c_contact=2, c_offer=50)
    assert close(c["net"], 0, 1e-9), f"net at s* = {c['net']}"
    empty = lib.break_even_s(np.array([]), np.array([]), a=0.5, c_contact=2, c_offer=50)
    assert empty == float("inf"), f"with no targeted customers the break-even must be infinite, not {empty}"
    assert lib.campaign(np.array([]), np.array([]), 0.2, 0.5, 2, 50)["net"] == 0
    return f"s* = {s_star:.6f} = 81/99 and net(s*) = 0; no customers -> s* infinite"


@check("B5", "reweighting to the population done wrong")
def b5():
    # y = [1,0,0,0] -> pi_s = 0.25; pi_r = 0.02: w1 = 0.02/0.25 = 0.08 ; w0 = 0.98/0.75 = 1.306667
    # weighted mean = 0.08 / (0.08 + 3·1.306667) = 0.08/4 = 0.02 ; sum of weights = 4
    w = lib.population_weights(np.array([1, 0, 0, 0]), 0.02)
    assert close(w[0], 0.08) and all(close(x, 0.98 / 0.75) for x in w[1:]), f"{w}"
    assert close(np.average([1, 0, 0, 0], weights=w), 0.02) and close(w.sum(), 4)
    # Subset [1, 0] of that same sample: the weights must use pi_s = 0.25, not 0.5
    sub = lib.population_weights(np.array([1, 0]), 0.02, pi_s=0.25)
    assert close(sub[0], 0.08) and close(sub[1], 0.98 / 0.75), f"subset {sub}"
    return "w = [0.08, 1.3067 x3]; weighted mean 0.02; subset with explicit pi_s"


@check("B6", "Monte Carlo headline not reproducible")
def b6():
    ranges = {"pi_r": (0.01, 0.03), "s": (0.05, 0.4), "a": (0.2, 0.6), "c_contact": (1, 3), "c_offer": (25, 75)}
    args = (np.array([0.5, 0.8, 0.3]), V3, np.array([1, 1, 0]), 0.5, ranges, 200)
    a1, a2 = lib.monte_carlo(*args, seed=7), lib.monte_carlo(*args, seed=7)
    a3 = lib.monte_carlo(*args, seed=8)
    assert len(a1) == 200 and np.array_equal(a1, a2), "same seed, different result"
    assert not np.array_equal(a1, a3), "the seed changes nothing"
    # Degenerate triangular range (min = base = max) everywhere: every scenario = the fixed case
    fixed = {k: (v[0], v[0], v[0]) for k, v in ranges.items()}
    t = lib.monte_carlo(*args[:4], fixed, 5, seed=1)
    w = lib.population_weights(args[2], 0.01, 0.5)
    expected = lib.campaign(lib.correct_prior(args[0], 0.5, 0.01), V3, 0.05, 0.2, 1, 25, w)["net"]
    assert np.allclose(t, expected), f"degenerate triangular {t[:2]} vs {expected}"
    return "same seed identical; other seed different; degenerate triangular = fixed case"


@check("B7", "A/B sample size computed wrong")
def b7():
    # p1 = 0.10, p2 = 0.05: pm = 0.075
    # 1.959964·sqrt(2·0.075·0.925) = 1.959964·0.372492 = 0.730071
    # 0.841621·sqrt(0.09 + 0.0475) = 0.841621·0.370810 = 0.312082
    # (1.042153)² / 0.05² = 1.086083 / 0.0025 = 434.43 -> 435
    assert lib.n_per_group(0.10, 0.05) == 435
    try:
        lib.n_per_group(0.05, 0.05)
    except ValueError:
        return "n(0.10 vs 0.05) = 435; p1 = p2 raises an error"
    raise AssertionError("p1 = p2 should raise ValueError")


@check("B8", "recalibrated campaign that contacts customers who do not pay off")
def b8():
    # Same 3-customer case, a = 0.5, cost per contact = 2 + 0.5·50 = 27.
    # s = 0.2: expected saved value = 0.2·[60, 15, 24] = [12, 3, 4.8], all < 27 -> nobody, net 0
    c = lib.optimal_campaign(P3, V3, s=0.2, a=0.5, c_contact=2, c_offer=50)
    assert c["customers"] == 0 and c["net"] == 0, f"{c}"
    # s = 1: [60, 15, 24] -> only the first one (60 > 27): net = 60 - 27 = 33
    c = lib.optimal_campaign(P3, V3, s=1.0, a=0.5, c_contact=2, c_offer=50)
    assert c["customers"] == 1 and close(c["net"], 33), f"{c}"
    ranges = {"pi_r": (0.01, 0.02, 0.03), "s": (0.05, 0.2, 0.4), "a": (0.2, 0.3, 0.6),
              "c_contact": (1, 2, 5), "c_offer": (25, 50, 100)}
    nets = lib.monte_carlo(np.array([0.5, 0.8, 0.3]), V3, np.array([1, 1, 0]), 0.5, ranges, 300,
                           seed=3, recalibrate=True)
    assert (nets >= -1e-9).all(), f"negative net when recalibrating: {nets.min()}"
    return "s=0.2 -> nobody (net 0); s=1 -> 1 customer, net 33; recalibrated never negative"


# ---------------- S: deliverables ----------------

@check("S1", "format: more than 15 pages, more than 10 MB or wrong file name")
def s1():
    pdf_text()
    info = subprocess.run(["pdfinfo", str(PDF)], capture_output=True, text=True, check=True).stdout
    pages = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    mb = PDF.stat().st_size / 1024 / 1024
    assert pages <= 15, f"{pages} pages"
    assert mb <= 10, f"{mb:.2f} MB"
    assert NB.exists(), f"missing {NB.name}"
    return f"{pages} pages, {mb:.2f} MB"


@check("S2", "requirement: model, metric and score not written as text")
def s2():
    t, n = pdf_text(), numbers()
    model = key(n, "chosen_model")["value"]
    auc = key(n, "cv_auc_lgbm" if model == "LightGBM" else "cv_auc_lr")["mean"]
    name = "LightGBM" if model == "LightGBM" else "Logistic"
    assert name in t, f"{name} does not appear"
    assert "ROC-AUC" in t or "ROC AUC" in t, "ROC-AUC does not appear"
    assert f"{auc:.3f}" in t or f"{auc:.2f}" in t, f"the score {auc:.3f} does not appear"
    return f"{name}, ROC-AUC and {auc:.3f} in the text"


def _forms(v, out):
    if isinstance(v, bool):
        return
    if isinstance(v, (int, float)):
        for x in (abs(v), abs(v) * 100, abs(v) / 1000, abs(v) / 1e6):
            for d in range(4):
                out.add(f"{x:.{d}f}")
                out.add(f"{x:,.{d}f}")
    elif isinstance(v, dict):
        for x in v.values():
            _forms(x, out)
    elif isinstance(v, list):
        for x in v:
            _forms(x, out)


@check("S3", "invented or stale numbers in the slides")
def s3():
    t, n = pdf_text(), numbers()
    allowed = set()
    _forms(n, allowed)
    if REFS_MD.exists():
        allowed |= {m.rstrip(".,") for m in re.findall(r"\d[\d,]*\.?\d*", REFS_MD.read_text())}
    bad = []
    for tok in re.findall(r"(?<![\w.])\d[\d,]*\.?\d*", t):
        tok = tok.rstrip(".,")
        plain = tok.replace(",", "")
        if tok in allowed or plain in allowed:
            continue
        if re.fullmatch(r"\d+", plain) and (int(plain) <= 100 or 1990 <= int(plain) <= 2030):
            continue
        bad.append(tok)
    assert not bad, f"no source: {sorted(set(bad))[:15]}"
    return "every number has a source"


@check("S4", "citations in the slides that do not match references.txt")
def s4():
    t = pdf_text()
    if not REFS_TXT.exists():
        raise Pending("report/references.txt is missing")
    in_pdf = {int(x) for x in re.findall(r"\[(\d+)\]", t)}
    in_txt = {int(x) for x in re.findall(r"^\[(\d+)\]", REFS_TXT.read_text(), re.M)}
    assert in_pdf == in_txt, f"only in PDF {in_pdf - in_txt}; only in txt {in_txt - in_pdf}"
    assert in_txt == set(range(1, len(in_txt) + 1)), f"numbering with gaps {sorted(in_txt)}"
    return f"{len(in_txt)} references, same in PDF and txt"


@check("S5", "copying the hidden sentence planted in the course guide")
def s5():
    t = re.sub(r"\s+", " ", pdf_text().lower())
    assert HIDDEN_SENTENCE not in t, "the hidden sentence is in the PDF"
    return "absent"


@check("S6", "requirement: too few visualisations")
def s6():
    pdf_text()
    out = subprocess.run(["pdfimages", "-list", str(PDF)], capture_output=True, text=True, check=True).stdout
    rows = [line.split() for line in out.strip().splitlines()[2:]]
    charts = [f for f in rows if f[2] == "image" and f[5] != "gray"]
    assert len(charts) >= 6, f"{len(charts)} colour charts (the paper shadows show up as grey images)"
    return f"{len(charts)} colour charts; the paper shadows (grey) do not count"


@check("S7", "notebook that does not run or does not reproduce numbers.json")
def s7():
    if "--notebook" not in sys.argv:
        raise Pending("runs with --notebook")
    if not NB.exists():
        raise Pending("notebooks/the_renewal_cliff.ipynb is missing (run src/build_notebook.py)")
    reference = NUMBERS.read_text()
    with tempfile.TemporaryDirectory() as t:
        r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--ExecutePreprocessor.timeout=1800", "--output-dir", t, "--output", "executed.ipynb",
                            NB.name], cwd=NB.parent, capture_output=True, text=True)
    new_text = NUMBERS.read_text()
    if new_text != reference:
        NUMBERS.write_text(reference)  # keep the committed numbers; the failure is reported below
    assert r.returncode == 0, r.stderr[-800:]
    ref, new = json.loads(reference), json.loads(new_text)
    different = [k for k in ref if ref[k] != new.get(k)]
    assert not different, f"different in the notebook: {different[:10]}"
    return f"executed from scratch; {len(ref)} identical keys"


@check("S8", "slides with boilerplate filler wording or emojis")
def s8():
    t = pdf_text()
    tl = t.lower()
    bad = [p for p in FILLER_WORDS if re.search(r"(?<![a-z])" + re.escape(p) + r"(?![a-z])", tl)]
    emojis = EMOJI.findall(t)
    assert not bad and not emojis, f"words {bad}; emojis {emojis[:5]}"
    return "no emojis or filler words"


def main():
    rows, failures = [], 0
    for cid, kills, f in CHECKS:
        try:
            state, detail = "PASS", f() or ""
        except NotImplementedError:
            state, detail = "FAIL", "not implemented"
        except Pending as e:
            state, detail = "PEND", str(e)
        except AssertionError as e:
            state, detail = "FAIL", str(e) or "assert"
        except Exception as e:
            state, detail = "FAIL", f"{type(e).__name__}: {e}"
        failures += state == "FAIL"
        rows.append((cid, state, detail, kills))
    width = min(max(len(r[2]) for r in rows), 70)
    print(f"{'ID':<4} {'STATE':<6} {'DETAIL':<{width}}  KILLS")
    for cid, state, detail, kills in rows:
        print(f"{cid:<4} {state:<6} {detail[:width]:<{width}}  {kills}")
    tot = {e: sum(r[1] == e for r in rows) for e in ("PASS", "FAIL", "PEND")}
    print(f"\nPASS {tot['PASS']} · FAIL {tot['FAIL']} · PEND {tot['PEND']} · total {len(rows)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

"""Builds the 16:9 HTML slides and report/references.txt from outputs/numbers.json,
REFERENCES.md and the figures.
Usage: python -I src/slides.py [slide numbers...]
Style: asymmetric paper compositions on a dark background.
"""
import json
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
N = json.loads((ROOT / "outputs" / "numbers.json").read_text())
OUTPUT = ROOT / "outputs" / "slides" / "index.html"
REFERENCES_MD = ROOT / "REFERENCES.md"
REFERENCES_TXT = ROOT / "report" / "references.txt"

CSS = """
@page { size: 1280px 720px; margin: 0; }
:root { --bg: #1E1E1F; --paper: #F2F1ED; --card: #FAFAF7; --tape: rgba(214, 200, 170, 0.78);
        --navy: #14213D; --accent: #D1495B; --grey: #8A8F98; --line: #DEDCD5; --text: #1A1A1A; }
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: var(--bg); font-family: Avenir, "Helvetica Neue", Arial, sans-serif; color: var(--text); }
.slide { width: 1280px; height: 720px; position: relative; overflow: hidden; page-break-after: always; background: var(--bg); }

.sheet { position: absolute; background: var(--paper); box-shadow: 0 18px 40px rgba(0, 0, 0, 0.45); }
.sheet.main { left: 34px; top: 30px; width: 808px; height: 628px; padding: 40px 44px 30px 74px; }
.rings { position: absolute; left: 24px; top: 70px; display: flex; flex-direction: column; gap: 70px; }
.rings span { width: 13px; height: 13px; border-radius: 50%; background: var(--bg); }
.card { position: absolute; background: var(--card); box-shadow: 0 14px 30px rgba(0, 0, 0, 0.40); }
.card.side { left: 818px; top: 92px; width: 418px; height: 520px; transform: rotate(1.1deg); padding: 46px 38px 30px; }
.tape { position: absolute; width: 132px; height: 30px; background: var(--tape); top: -14px; left: 140px; transform: rotate(-3deg); }
.mirror .sheet.main { left: 438px; }
.mirror .card.side { left: 40px; top: 104px; transform: rotate(-1.1deg); }
.mirror .footer { left: 470px; }

.tracker { font-size: 11.5px; letter-spacing: 0.16em; text-transform: uppercase; color: var(--grey); margin-bottom: 10px; }
h1 { font-family: Didot, "Bodoni 72", Georgia, serif; font-weight: 400; font-size: 33px; line-height: 1.13; color: var(--text); }
.chart { margin-top: 18px; display: flex; justify-content: center; }
.chart img { max-width: 100%; max-height: 448px; }

.stat { font-family: Didot, "Bodoni 72", Georgia, serif; font-size: 62px; line-height: 1; color: var(--accent); }
.stat.navy { color: var(--navy); }
.stat-text { font-size: 14px; line-height: 1.4; margin-top: 8px; }
.point { font-size: 14.5px; line-height: 1.45; margin-top: 18px; }
.point b, .block b { color: var(--navy); font-weight: 600; }
.divider { height: 1px; background: var(--line); margin-top: 20px; }
.label { font-size: 11.5px; letter-spacing: 0.14em; text-transform: uppercase; color: var(--grey); margin-bottom: 6px; }

.blocks { display: grid; grid-template-columns: 1fr 1fr; gap: 26px 34px; margin-top: 30px; }
.block { border-top: 1px solid var(--line); padding-top: 12px; font-size: 14.5px; line-height: 1.45; }
.block .num { font-family: Didot, "Bodoni 72", Georgia, serif; font-size: 40px; line-height: 1.05; color: var(--navy); margin-bottom: 4px; }
.block .num.accent { color: var(--accent); }

.steps { margin-top: 30px; }
.step { display: grid; grid-template-columns: 70px 190px 1fr; gap: 10px; padding: 15px 0; border-top: 1px solid var(--line);
        font-size: 14.5px; line-height: 1.4; align-items: baseline; }
.step .n { font-family: Didot, "Bodoni 72", Georgia, serif; font-size: 26px; color: var(--grey); }
.step .t { font-family: Didot, "Bodoni 72", Georgia, serif; font-size: 19px; }

table.plays { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 14px; }
table.plays th { text-align: left; font-weight: 600; color: var(--navy); padding: 6px 4px; border-bottom: 1px solid var(--line); }
table.plays td { padding: 6px 4px; border-bottom: 1px solid var(--line); vertical-align: top; }

.cover h1 { font-size: 88px; line-height: 1; margin-top: 150px; }
.cover .sub { font-family: Didot, "Bodoni 72", Georgia, serif; font-size: 30px; color: #55575C; margin-top: 18px; }
.refs { font-size: 11.6px; line-height: 1.42; margin-top: 22px; }
.refs p { margin-bottom: 8px; padding-left: 26px; text-indent: -26px; }

.footer { position: absolute; left: 74px; right: 44px; bottom: 16px; display: flex; justify-content: space-between;
       font-size: 10px; color: #A7A7A2; }
"""


def v(key, field="value"):
    return N[key][field]


def pct(x, decimals=0):
    return f"{x * 100:.{decimals}f}%"


def thousands(x, decimals=1):
    return f"${abs(x) / 1000:,.{decimals}f}K"


def slide(number, main, side, source, mirror=False):
    rings = '<div class="rings">' + "<span></span>" * 6 + "</div>"
    css_class = "slide mirror" if mirror else "slide"
    return f"""
<section class="{css_class}">
  <div class="sheet main">{rings}{main}</div>
  <div class="card side"><div class="tape"></div>{side}</div>
  <div class="footer"><span>{source}</span><span>{number:02d}</span></div>
</section>"""


def header(tracker, title):
    return f'<div class="tracker">{tracker}</div><h1>{title}</h1>'


def chart(name, height=448):
    return f'<div class="chart"><img src="../figures/{name}.png" style="max-height:{height}px" alt=""></div>'


def s01_cover():
    main = ('<div class="cover"><div class="tracker">Proof-of-concept results · Retention proposal</div>'
            '<h1>The Renewal Cliff</h1><div class="sub">who to keep, when, and at what cost</div></div>')
    side = """
  <div class="label">Prepared for</div><div class="point" style="margin-top:0">Company A executive team</div>
  <div class="divider"></div>
  <div class="label" style="margin-top:20px">Prepared by</div><div class="point" style="margin-top:0">Cristian Yepes · GCI World 2026</div>
  <div class="divider"></div>
  <div class="point">Built on Company A's own data: 100,000 customers, 100 variables, plus public market sources.</div>"""
    return slide(1, main, side, "November 2026")


def s02_summary():
    play_r = v("play_renewal")
    main = header("Executive summary",
                  "Company A loses customers at contract renewal; targeting the right few turns a "
                  "loss-making retention offer into a profitable one") + f"""
<div class="blocks">
  <div class="block"><div class="num accent">{v('or_m11_vs_m7_9'):.1f}×</div><b>The problem.</b> Churn risk at month 11, when the first-year contract ends, vs months 7–9.</div>
  <div class="block"><div class="num">{v('capture_top20_pop'):.0%}</div><b>The model.</b> LightGBM (ROC-AUC {v('cv_auc_lgbm'):.3f}) finds this share of all leavers in the riskiest 20% of customers.</div>
  <div class="block"><div class="num">−${abs(v('all_total_net')) / 1e6:.1f}M</div><b>Offer to everyone.</b> Net margin per month of a blanket renewal and upgrade offer.</div>
  <div class="block"><div class="num accent">+{thousands(v('total_plays')['net'])}</div><b>Offer by the model.</b> Net per month, only to customers whose saved margin exceeds the offer cost.</div>
</div>"""
    side = f"""
  <div class="label">The decision we ask for</div>
  <div class="stat navy" style="font-size:46px">3-month pilot</div>
  <div class="stat-text">Budget {thousands(v('pilot')['budget'])} per 100,000 customers.</div>
  <div class="divider"></div>
  <div class="point"><b>Two plays:</b> a renewal offer in months 10–13 and a handset upgrade for customers past month 13 with phones older than 300 days.</div>
  <div class="point"><b>Scale rule:</b> roll out when the measured save rate beats the break-even of {pct(play_r['break_even_s'])}.</div>"""
    return slide(2, main, side, "Money figures per monthly cycle and per 100,000 customers, at a real churn of 2% a month [1].")


def s03_market():
    main = header("Market context",
                  "US wireless is a saturated switching market: carriers lose 1.5–3% of customers every month") + """
<div class="blocks">
  <div class="block"><div class="num accent">1.5–3%</div>Monthly churn reported by most US carriers in the contract era [1].</div>
  <div class="block"><div class="num">1–2 years</div>Typical contract tied to a subsidised handset [2]; carriers ended these contracts in 2015 [3].</div>
  <div class="block"><div class="num">0.91%</div>Verizon's postpaid phone churn in 2025 [4]: lower than in the contract era, still a headline number.</div>
  <div class="block"><div class="num">43%</div>EBITDA margin of Verizon Consumer and AT&amp;T Mobility in 2025 [4][5]: each kept customer is high-margin revenue.</div>
</div>"""
    side = """
  <div class="label">So what for Company A</div>
  <div class="point" style="margin-top:6px"><b>Growth comes from keeping customers.</b> Analysts noted that acquiring new customers had become costly as the market matured [1].</div>
  <div class="point"><b>The renewal moment still exists.</b> AT&amp;T linked its 2025 churn rise to customers reaching the end of device financing [10].</div>
  <div class="point"><b>Where we look:</b> the contract cycle in Company A's own data.</div>"""
    return slide(3, main, side, "Sources: [1] FCC (2003); [2] FCC (2014); [3] FCC (2016); [4] Verizon (2025); [5] AT&T (2025); [10] AT&T earnings call (2025).", mirror=True)


def s04_data():
    main = header("The data and what we fixed",
                  f"{v('n_customers'):,} customers and {v('n_columns')} variables, but the sample overstates churn "
                  f"{v('oversampling_factor'):.0f}-fold, so every money figure is corrected") + f"""
<div class="blocks">
  <div class="block"><div class="num accent">{v('sample_churn_pct'):.1f}%</div>Churn in the sample, far above any real carrier: leavers are over-represented.</div>
  <div class="block"><div class="num">{pct(v('pi_r'))}</div>Real monthly churn used for every money figure, from FCC data [1], corrected with Elkan's method [6].</div>
  <div class="block"><div class="num">{v('cols_missing_over_20pct')}</div>Variables with more than 20% missing values, kept and flagged instead of guessed.</div>
  <div class="block"><div class="num">{v('eqpdays_negative')}</div>Impossible negative handset ages set to missing; {v('rev_nan')} missing revenues excluded from money figures.</div>
</div>"""
    side = f"""
  <div class="label">Why the correction matters</div>
  <div class="stat">{v('oversampling_factor'):.0f}×</div>
  <div class="stat-text">how much a money figure would be inflated if read straight from the sample.</div>
  <div class="divider"></div>
  <div class="point"><b>Relative risks hold:</b> a 4× higher risk stays 4× after the correction, as long as leavers and stayers were each sampled at random.</div>"""
    return slide(4, main, side, "Source: Company A data (Client.csv and Record.csv joined one-to-one on Customer_ID). [1] FCC (2003); [6] Elkan (2001).")


def s05_cliff():
    or11, ci = v("or_m11_vs_m7_9"), N["or_m11_vs_m7_9"]["ci95"]
    side = f"""
  <div class="stat">{or11:.1f}×</div>
  <div class="stat-text">churn risk at month 11 vs months 7–9<br>(95% CI {ci[0]:.1f}–{ci[1]:.1f})</div>
  <div class="divider"></div>
  <div class="point"><b>In real terms</b>, monthly churn rises from about {v('estimated_real_churn_m7_9_pct'):.1f}% to
       {v('estimated_real_churn_m11_12_pct'):.1f}% in months 11–12.</div>
  <div class="point"><b>Why month 11:</b> phones were sold with one- or two-year contracts [2], and churn is
       measured 31–60 days later, right when the first year ends.</div>
  <div class="point"><b>{v('n_m11_12'):,} customers</b> in the data sit in months 11–12; there is no second peak at month 24.</div>"""
    main = header("What the data says · 1 of 3", "Churn risk quadruples at<br>the 12-month renewal point") + chart("f1_renewal_cliff")
    return slide(5, main, side,
                 "Source: Company A data, n = 100,000. Risk = odds ratio vs months 7–9; real churn corrected "
                 "from the 50% sample to 2% a month [1][6]. [2] FCC (2014).")


def s06_handset():
    t = v("or_band_phone_vs_over13_new")
    ci = N["or_old_vs_new_phone_over13"]["ci95"]
    main = header("What the data says · 2 of 3", "Outside the renewal window, an old handset<br>raises churn risk "
                  f"{v('or_old_vs_new_phone_over13'):.1f}×") + chart("f2_handset", 440)
    side = f"""
  <div class="stat">{v('or_old_vs_new_phone_over13'):.1f}×</div>
  <div class="stat-text">risk for customers past month 13 with a phone older than 300 days (95% CI {ci[0]:.2f}–{ci[1]:.2f})</div>
  <div class="divider"></div>
  <div class="point"><b>{t['>13|old']['n']:,} customers</b> in the data are in this group, the largest of the six groups.</div>
  <div class="point"><b>Inside the renewal window</b> risk is high with any phone ({t['11–13|new']['or']:.1f}× new, {t['11–13|old']['or']:.1f}× old): the contract drives it there.</div>
  <div class="point"><b>The lever:</b> a handset upgrade, which also restarts the cycle.</div>"""
    return slide(6, main, side, "Source: Company A data, n = 100,000. Risk = odds ratio vs customers past month 13 with a phone of 300 days or less.", mirror=True)


def s07_ruled_out():
    main = header("What the data says · 3 of 3", "Three obvious suspects do not explain churn:<br>overage fees, care calls and raw dropped calls") + chart("f4_ruled_out", 430)
    side = f"""
  <div class="label">What we tested and set aside</div>
  <div class="point" style="margin-top:6px"><b>Overage fees:</b> {v('or_overage_yes_vs_no'):.2f}×, no effect.</div>
  <div class="point"><b>Customer care calls:</b> {v('or_customer_care_yes_vs_no'):.2f}×; callers leave less, not more.</div>
  <div class="point"><b>Dropped calls:</b> the raw count points the wrong way ({v('or_drops_raw_q5_vs_q1'):.2f}×) because heavy users have more drops and stay. Per attempt, the real signal appears ({v('or_drops_per_attempt_q5_vs_q1'):.2f}×), but it is weak.</div>"""
    return slide(7, main, side, "Source: Company A data, n = 100,000. Risk = odds ratio; 1.0 means no effect. Dropped calls compared top vs bottom fifth.")


def s08_problem():
    main = header("Problem definition", "The business question: which customers should get which offer, and when, "
                  "so that each offer earns more than it costs") + """
<div class="steps">
  <div class="step"><span class="n">01.</span><span class="t">Objective</span><span>Keep more margin than the retention spend costs.</span></div>
  <div class="step"><span class="n">02.</span><span class="t">Decision</span><span>Each month: who gets the renewal offer, who gets the handset upgrade, who gets nothing.</span></div>
  <div class="step"><span class="n">03.</span><span class="t">Target</span><span>Churn: the customer leaves 31–60 days after the observation date. One row per customer.</span></div>
  <div class="step"><span class="n">04.</span><span class="t">ML task</span><span>Binary classification that ranks customers by churn risk, then by margin at risk.</span></div>
  <div class="step"><span class="n">05.</span><span class="t">Metric</span><span>ROC-AUC for ranking quality; share of leavers reached in the top 20% for the budget.</span></div>
</div>"""
    side = f"""
  <div class="label">Why not accuracy</div>
  <div class="point" style="margin-top:6px">The offer goes to a ranked list, so what matters is putting leavers at the top. ROC-AUC measures exactly that.</div>
  <div class="point"><b>Why churn and not revenue:</b> the renewal cliff is a churn event with a known date, so the action can be scheduled.</div>
  <div class="point"><b>No leakage:</b> no single variable predicts churn on its own (best ROC-AUC {v('univariate_auc_max'):.3f}).</div>"""
    return slide(8, main, side, "Target definition from Company A's data dictionary.", mirror=True)


def s09_model():
    main = header("Model", f"LightGBM ranks leavers best: ROC-AUC {v('cv_auc_lgbm'):.3f} in 5-fold cross-validation, "
                  f"against {v('cv_auc_lr'):.3f} for logistic regression") + chart("f5_models", 380)
    side = f"""
  <div class="label">Model · metric · score</div>
  <div class="stat navy" style="font-size:40px">LightGBM<br>ROC-AUC {v('cv_auc_lgbm'):.3f}</div>
  <div class="stat-text">5-fold cross-validation, ± {v('cv_auc_lgbm', 'std'):.3f} across folds; identical on a second run.</div>
  <div class="divider"></div>
  <div class="point"><b>In plain words:</b> take one customer who leaves and one who stays; the model ranks the leaver higher {v('cv_auc_lgbm') * 100:.0f} times out of 100.</div>
  <div class="point"><b>Why LightGBM:</b> it handles missing values and categories as they are, and captures jumps like month 11 that a straight line misses [7]. It edged XGBoost ({v('cv_auc_xgb'):.3f}) in all 5 folds.</div>
  <div class="point"><b>How:</b> 98 original variables plus 6 business ones (renewal window, handset age vs tenure, usage trend), worth +{v('delta_auc_features'):.3f} ROC-AUC.</div>"""
    return slide(9, main, side, "Source: Company A data, n = 100,000; stratified 5-fold cross-validation, seed 42. [7] Ke et al. (2017).")


def s10_capture():
    main = header("What the model is worth", f"Calling the riskiest 20% of customers reaches "
                  f"{v('capture_top20_pop'):.0%} of all leavers") + chart("f6_capture", 440)
    side = f"""
  <div class="stat">{v('capture_top20_pop'):.0%}</div>
  <div class="stat-text">of all leavers are in the top 20% of the model's ranking; random calling would reach 20%.</div>
  <div class="divider"></div>
  <div class="point"><b>Top 10%:</b> {v('capture_top10_pop'):.0%} of leavers.</div>
  <div class="point"><b>Weighted to reality:</b> the curve counts each customer as they appear in the real base (2% monthly churn), not in the 50% sample.</div>"""
    return slide(10, main, side, "Source: out-of-fold predictions, Company A data, n = 100,000, reweighted to a 2% monthly churn [6].", mirror=True)


def s11_levers():
    p = v("lever_weights")
    main = header("Why customers leave", "Usage trend, handset and contract timing drive the model; handset and timing "
                  "are levers Company A controls") + chart("f7_levers", 420)
    side = f"""
  <div class="label">Reading the model with SHAP [8]</div>
  <div class="point" style="margin-top:6px"><b>Usage ({p['Usage']:.0%}):</b> a sharp fall in minutes is the strongest single signal. It cannot be changed directly, so it decides who to call first.</div>
  <div class="point"><b>Handset ({p['Handset']:.0%}) and contract cycle ({p['Contract cycle']:.0%}):</b> these become the two offers.</div>
  <div class="point"><b>Household ({p['Household (not actionable)']:.0%}):</b> useful for ranking, not for action.</div>"""
    return slide(11, main, side, "Share of the model's explanation = mean absolute SHAP value per group of variables, out-of-fold. [8] Lundberg et al. (2020).")


def s12_proposal():
    r, u = v("play_renewal"), v("play_upgrade")
    main = header("The proposal", f"Offering everyone the deal loses ${abs(v('all_total_net')) / 1e6:.1f}M a month; "
                  "model targeting makes it profitable") + chart("f11_all_vs_model", 300) + f"""
<table class="plays">
  <tr><th>Play</th><th>Who</th><th>Offer</th><th>Contacts / month</th><th>Saved / month</th><th>Net / month</th></tr>
  <tr><td><b>Renewal</b></td><td>Months 10–13</td><td>$50 renewal credit</td><td>{r['customers']:,.0f}</td><td>{r['saved']:.1f}</td><td>+{thousands(r['net'])}</td></tr>
  <tr><td><b>Upgrade</b></td><td>Past month 13, phone &gt; 300 days</td><td>$100 handset subsidy</td><td>{u['customers']:,.0f}</td><td>{u['saved']:.1f}</td><td>+{thousands(u['net'])}</td></tr>
</table>"""
    s = v("assumptions")
    side = f"""
  <div class="label">How the model chooses</div>
  <div class="point" style="margin-top:6px">A customer gets an offer only if <b>risk × save rate × margin kept</b> is larger than the contact and offer cost.</div>
  <div class="divider"></div>
  <div class="label" style="margin-top:18px">Assumptions</div>
  <div class="point" style="margin-top:4px;font-size:13.5px">Margin {pct(s['margin']['base'])} [4][5] · value kept for {s['horizon_months']['base']} months (discounted customer life) · save rate {pct(s['s']['base'])} [9] · acceptance {pct(s['a']['base'])} · contact ${s['c_contact']['base']:.0f}.</div>
  <div class="point" style="font-size:13.5px"><b>First year:</b> +{thousands(v('total_plays')['net_first_year'], 0)} per 100,000 customers.</div>"""
    return slide(12, main, side, "Per monthly cycle and per 100,000 customers at 2% real monthly churn. First year = 12 renewal cycles + one upgrade sweep.", mirror=True)


def s13_pilot():
    mc, pil, r = v("monte_carlo_recalibrated"), v("pilot"), v("play_renewal")
    main = header("Next step", "A 3-month pilot measures the save rate; after it, offers go only where they pay, "
                  "so the campaign does not run at a loss") + chart("f10_monte_carlo", 400)
    side = f"""
  <div class="label">Pilot design</div>
  <div class="point" style="margin-top:6px"><b>Who:</b> customers the model selects, split 50/50 into offer and no offer ({pil['customers_per_group']:,} per group per 100,000 customers).</div>
  <div class="point"><b>Measures:</b> save rate and offer acceptance. <b>Budget:</b> {thousands(pil['budget'])}.</div>
  <div class="point"><b>Scale rule:</b> roll out when the save rate beats {pct(r['break_even_s'])}. In {mc['p_net_positive']:.1%} of 10,000 simulated scenarios the campaign then nets a profit (median +{thousands(mc['p50'])} a month).</div>
  <div class="point" style="font-size:13px;color:#55575C">With 100,000 customers, 3 months only confirm save rates of {pct(pil['min_detectable_s'])} or more; smaller effects need a longer pilot or the full base.</div>"""
    return slide(13, main, side, "Scenarios vary real churn, margin, save rate, acceptance and costs within the ranges in the notebook. [9] GCI Practical Guide.")


def references():
    """First line of each [n] entry in REFERENCES.md, without markdown formatting."""
    rows = []
    for line in REFERENCES_MD.read_text().splitlines():
        if re.match(r"^\[\d+\] ", line):
            rows.append(line.replace("*", "").strip())
    return rows


def s14_references():
    rows = "".join(f"<p>{f}</p>" for f in references())
    main = header("References", "References") + f'<div class="refs">{rows}</div>'
    side = """
  <div class="label">Reproducibility</div>
  <div class="point" style="margin-top:6px">All analysis is reproducible from the notebook (notebooks/the_renewal_cliff.ipynb) and Company A's data.</div>
  <div class="divider"></div>
  <div class="point" style="font-size:13px">Every number in these slides is written by the code to outputs/numbers.json, with the function that produced it.</div>"""
    return slide(14, main, side, "Accessed 28 November 2026.")


SLIDES = {1: s01_cover, 2: s02_summary, 3: s03_market, 4: s04_data, 5: s05_cliff, 6: s06_handset,
          7: s07_ruled_out, 8: s08_problem, 9: s09_model, 10: s10_capture, 11: s11_levers,
          12: s12_proposal, 13: s13_pilot, 14: s14_references}


def main():
    requested = [int(x) for x in sys.argv[1:]] or sorted(SLIDES)
    body = "".join(SLIDES[i]() for i in requested)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
                      f'<title>The Renewal Cliff</title><style>{CSS}</style></head><body>{body}</body></html>')
    REFERENCES_TXT.parent.mkdir(exist_ok=True)
    REFERENCES_TXT.write_text("\n".join(references()) + "\n")
    print(f"{len(requested)} slides -> {OUTPUT}; references -> {REFERENCES_TXT}")


if __name__ == "__main__":
    main()

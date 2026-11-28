# The Renewal Cliff: telecom churn and retention targeting

An end-to-end, data-driven retention proposal for **Company A**, an anonymous US wireless carrier:
- EDA on 100,000 customers.
- A churn model.
- A business case that decides who should receive which offer, and when.

Final assignment of the GCI World 2026 data science course (Matsuo-Iwasawa Lab, The University of Tokyo).

**Deliverables:** [slides (PDF)](report/the_renewal_cliff.pdf) · [notebook](notebooks/the_renewal_cliff.ipynb) · [every number, with its source](outputs/numbers.json)

![Churn risk by month in service](outputs/figures/f1_renewal_cliff.png)

## Key findings

| | |
|---|---|
| **The problem** | Churn risk is **4.1×** higher at month 11, when the first-year contract ends, than in months 7–9 (95% CI 3.9–4.4). In real terms, monthly churn rises from about 0.9% to 3.5%. |
| **Second driver** | Past month 13, a handset older than 300 days raises churn risk **1.7×** (95% CI 1.65–1.77). |
| **Model** | LightGBM, **ROC-AUC 0.706** in stratified 5-fold cross-validation (± 0.003). XGBoost scores 0.705 and logistic regression 0.633. |
| **Targeting value** | The riskiest 20% of customers contain **46%** of all leavers; random targeting would reach 20%. |
| **Offer to everyone** | A blanket renewal + upgrade offer **loses $1.39M per month** per 100,000 customers. |
| **Offer by the model** | Offering only where the expected saved margin exceeds the cost **nets +$3.8K per month**, about +$41K in the first year, per 100,000 customers. |
| **Next step** | A 3-month A/B pilot with a budget of $14.6K. After it, 99.5% of 10,000 simulated scenarios are profitable. |

## Approach

1. **Data and correction.**
   - Record and client tables joined one-to-one on `Customer_ID`.
   - Impossible values (negative handset ages) set to missing.
   - The sample is balanced (49.6% churn) while real carriers lose about 2% a month. Every money figure is therefore moved to the real base rate with **Elkan's prior correction**, and each customer is reweighted to the real population.
2. **EDA.**
   - Risks are measured as **odds ratios with bootstrap confidence intervals**, which stay valid under the 50% sampling.
   - Three obvious suspects were tested and set aside: overage fees, customer-care calls and raw dropped calls.
3. **Model.**
   - Baseline, logistic regression, XGBoost and LightGBM, all under the same stratified 5-fold CV with a fixed seed.
   - A complex model is chosen only if it beats the simple one by at least 0.01 AUC.
   - Six business features (renewal window, handset age vs tenure, usage trend and others) add +0.007 AUC.
   - Drivers come from **out-of-fold TreeSHAP**, grouped into business levers. The two levers Company A controls, contract cycle and handset, become the two offers.
4. **Business case.**
   - Two plays: a renewal credit in months 10–13, and a handset upgrade past month 13 for phones older than 300 days.
   - A customer is contacted only if `risk × save rate × margin kept` exceeds the contact and offer cost.
   - The case is stress-tested with a tornado over every assumption and a Monte Carlo before and after a pilot. It ends with the A/B pilot design: sample size and minimum detectable effect.

Every number in the slides is written by the code to `outputs/numbers.json` with the function that produced it. `src/checks.py` fails if the PDF contains a number with no source.

## Repository layout

```
├── src/
│   ├── lib.py             # pure functions: loading, CV, prior correction, campaign maths, Monte Carlo, A/B size
│   ├── analysis.py        # EDA and the full run -> outputs/numbers.json, outputs/figures/
│   ├── model.py           # model comparison, capture curve, SHAP levers
│   ├── business.py        # the two plays, tornado, Monte Carlo, pilot design
│   ├── style.py           # chart style
│   ├── slides.py          # HTML slides built from numbers.json
│   ├── build_pdf.py       # HTML -> PDF (headless Chrome) + page previews
│   ├── build_notebook.py  # generates the notebook
│   └── checks.py          # data, model, business-maths and deliverable checks
├── notebooks/the_renewal_cliff.ipynb
├── outputs/               # numbers.json, figures/, slides/ (HTML + previews)
├── report/                # the_renewal_cliff.pdf, references.txt
├── data/README.md         # where the (not included) data goes
├── REFERENCES.md          # every source with the exact quote it supports
└── requirements.txt       # pinned versions
```

## How to reproduce

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# put Client.csv and Record.csv in data/ (see data/README.md)

python -I src/analysis.py          # about 4 minutes; writes outputs/numbers.json and outputs/figures/
python -I src/checks.py            # 25 checks; add --notebook to also execute the notebook from scratch
python -I src/build_pdf.py         # slides -> report/the_renewal_cliff.pdf (needs Google Chrome and poppler)
```

To open the notebook, run `jupyter lab notebooks/the_renewal_cliff.ipynb`. It imports the same modules from `src/`.

All seeds are fixed (42). With the pinned versions, two runs give identical numbers.

## Slides

| | |
|---|---|
| ![Cover](outputs/slides/previews/p-01.png) | ![Executive summary](outputs/slides/previews/p-02.png) |
| ![Model](outputs/slides/previews/p-09.png) | ![Proposal](outputs/slides/previews/p-12.png) |

## Limitations

- **Base rate.** The real monthly churn (2%) and the margin (40%) come from public FCC, Verizon and AT&T figures, not from Company A.
- **Untested assumptions.** The save rate (20%) and offer acceptance (30%) are assumptions; the pilot exists to measure them.
- **Modest model.** ROC-AUC 0.706 is enough to beat random targeting by a wide margin, but it is not a precise individual prediction.
- **Pilot power.** With 100,000 customers, a 3-month pilot only confirms save rates of 45% or more. Smaller effects need a longer pilot or the full customer base.

## References

See [`REFERENCES.md`](REFERENCES.md): FCC market reports, Verizon and AT&T 2025 filings, Elkan (2001), Ke et al. (2017) and Lundberg et al. (2020), each with the exact quote it supports.

## License

Code under the [MIT License](LICENSE). The data belongs to its owners and is not covered by this license.

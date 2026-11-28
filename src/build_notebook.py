"""Generates notebooks/the_renewal_cliff.ipynb: the narrative in markdown plus cells that run the
modules in src/, so the notebook and the scripts can never drift apart.
Usage: python -I src/build_notebook.py   (then execute it, see README)
"""
from pathlib import Path

import nbformat as nbf

SRC = Path(__file__).resolve().parent
OUTPUT = SRC.parent / "notebooks" / "the_renewal_cliff.ipynb"

TEXT = {
    "intro": """# The Renewal Cliff: who to keep, when, and at what cost
**GCI World 2026 · Final Assignment**

This notebook reproduces every number and chart in the slides (`report/the_renewal_cliff.pdf`) from Company A's data.

**How to run:** put `Client.csv` and `Record.csv` in `data/` (see `data/README.md`) and run all cells from the `notebooks/` folder. It takes about 4 minutes, and all seeds are fixed (42).

**Structure.** The analysis lives in five small modules in `src/`:
- `style`: the chart style.
- `lib`: pure functions, including data loading, cross-validation, the prior correction (Elkan 2001), the campaign maths, Monte Carlo and A/B sample size.
- `model`: model comparison and SHAP drivers.
- `business`: the business case of the two plays.
- `analysis`: EDA, and it runs everything, writing `outputs/numbers.json` and `outputs/figures/`.""",
    "ideas": """## 1. Two ideas behind the money figures
- **The sample has 49.6% churn**, while real carriers lose about 2% a month (FCC 2003). Probabilities are moved to the real rate with Elkan's prior correction, and every customer is reweighted to the real population.
- **A campaign** saves `p_real × save rate` customers per contact, and pays the contact cost plus the offer cost for everyone who accepts. That includes customers who would have stayed anyway.""",
    "method": """## 2. Method
**EDA.** Risk is measured as odds ratios with bootstrap confidence intervals, which do not depend on the 50% sampling.

**Model.**
- Baseline, logistic regression, XGBoost and LightGBM, under the same stratified 5-fold cross-validation.
- LightGBM is chosen only if it beats the best simple model by at least 0.01 ROC-AUC.
- Drivers come from TreeSHAP (LightGBM `pred_contrib`), computed out-of-fold and grouped into business levers.

**Business case.** There are two plays:
- **Renewal:** months 10–13.
- **Upgrade:** past month 13, with a phone older than 300 days.

A customer receives an offer only if their expected saved margin is larger than its cost. The case also includes the comparison with offering the play to everyone, a tornado over the assumptions, a Monte Carlo before and after recalibrating with the pilot, and the pilot design.""",
    "run": "## 3. Run everything\nThis writes `outputs/numbers.json`, the only source of the numbers in the slides, and `outputs/figures/`.",
    "results": "## 4. Key results",
    "figures": "## 5. Charts used in the slides",
}

CELL_SETUP = """import sys
from pathlib import Path

SRC = Path.cwd().parent / "src"
if not (SRC / "analysis.py").exists():
    raise FileNotFoundError("Run this notebook from the notebooks/ folder of the repository")
sys.path.insert(0, str(SRC))"""

CELL_RUN = """import analysis
analysis.main([])"""

CELL_RESULTS = """import json
import pandas as pd
n = json.loads((SRC.parent / "outputs" / "numbers.json").read_text())
keys = ["or_m11_vs_m7_9", "or_old_vs_new_phone_over13", "cv_auc_lr", "cv_auc_xgb", "cv_auc_lgbm",
        "capture_top20_pop", "all_total_net", "pilot", "monte_carlo_recalibrated", "total_plays"]
pd.DataFrame({"value": [n[k]["value"] for k in keys]}, index=keys)"""

CELL_FIGURES = """from IPython.display import Image, display
for name in ["f1_renewal_cliff", "f2_handset", "f4_ruled_out", "f5_models", "f6_capture",
             "f7_levers", "f11_all_vs_model", "f10_monte_carlo"]:
    display(Image(filename=str(SRC.parent / "outputs" / "figures" / f"{name}.png"), width=760))"""


def main():
    nb = nbf.v4.new_notebook()
    nb["cells"] = [
        nbf.v4.new_markdown_cell(TEXT["intro"]), nbf.v4.new_code_cell(CELL_SETUP),
        nbf.v4.new_markdown_cell(TEXT["ideas"]), nbf.v4.new_markdown_cell(TEXT["method"]),
        nbf.v4.new_markdown_cell(TEXT["run"]), nbf.v4.new_code_cell(CELL_RUN),
        nbf.v4.new_markdown_cell(TEXT["results"]), nbf.v4.new_code_cell(CELL_RESULTS),
        nbf.v4.new_markdown_cell(TEXT["figures"]), nbf.v4.new_code_cell(CELL_FIGURES),
    ]
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUTPUT.parent.mkdir(exist_ok=True)
    nbf.write(nb, OUTPUT)
    print(f"{len(nb['cells'])} cells -> {OUTPUT}")


if __name__ == "__main__":
    main()

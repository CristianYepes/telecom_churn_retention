"""Chart style shared by every figure: one accent colour for the data point that matters, greys for the rest."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

NAVY, ACCENT = "#14213D", "#D1495B"
PAPER = "#F2F1ED"
GREY, LIGHT_GREY, TEXT = "#8A8F98", "#C9CDD3", "#1A1A1A"
_fonts = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Avenir", "Helvetica Neue", "Arial") if f in _fonts), "DejaVu Sans")
plt.rcParams.update({
    "font.family": FONT, "font.size": 13, "text.color": TEXT, "axes.labelcolor": TEXT,
    "axes.edgecolor": GREY, "xtick.color": TEXT, "ytick.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 13,
    "axes.titleweight": "normal", "figure.dpi": 100, "savefig.dpi": 200,
    "text.parse_math": False, "savefig.bbox": "tight", "savefig.facecolor": PAPER, "figure.facecolor": PAPER, "axes.facecolor": PAPER, "axes.grid": False,
})

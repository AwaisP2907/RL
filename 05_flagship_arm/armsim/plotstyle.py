"""One plot style for every figure, matching the step-response plot already in the portfolio:
serif type, no top or right border, blue for the main series and grey for the reference."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE = "#1f5fb4"
GREY = "#9a9a9a"
DARK = "#222222"
ORANGE = "#d9730d"
LIGHT_BLUE = "#8fb4e3"


def apply():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 12,
        "axes.labelsize": 13,
        "axes.titlesize": 13,
        "legend.fontsize": 11,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    })
    return plt

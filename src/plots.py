from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

FIGURES = Path(__file__).resolve().parents[1] / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
DIVERGING = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
STYLES = {
    "Markowitz min risk": (BLUE, ":"),
    "Markowitz target": (BLUE, "--"),
    "Markowitz max ratio": (BLUE, "-"),
    "CVaR min risk": (ORANGE, ":"),
    "CVaR target": (ORANGE, "--"),
    "CVaR max ratio": (ORANGE, "-"),
    "Naive best asset": (INK, "-"),
    "Naive random": (AQUA, "-"),
    "Equal weight (1/N)": ("#6a4ce2", "-"),
    "S&P 500": ("#999999", "-"),
}


def use_style():
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bbbbbb",
            "axes.labelcolor": MUTED,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "lines.linewidth": 1.8,
            "legend.frameon": False,
        }
    )


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png")


def weight_heatmap(ax, table, title):
    image = ax.imshow(table.values * 100, cmap=SEQUENTIAL, aspect="auto", vmin=0)
    ax.set_yticks(range(len(table.index)), table.index)
    ax.set_title(title)
    ax.grid(False)
    return image

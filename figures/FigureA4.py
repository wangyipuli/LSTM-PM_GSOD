import os

import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from plot_style import FONT_TICK, figure, save, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "FigureA4")
OUT = os.path.join(HERE, "output")
SEASONS = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]
ONI_YEARS = (2000, 2024)
EVENTS = {"El Niño 2015–16": 2015, "La Niña 2007–08": 2007}
C_WARM, C_COLD = "#C8443C", "#3B6FB6"


def load_oni():
    d = pd.read_csv(os.path.join(DATA, "oni.csv"))
    d["T"] = d["year"] + (d["season"].map({s: i for i, s in enumerate(SEASONS)}) + 0.5) / 12
    return d


def fig_oni():
    d = load_oni()
    d = d[d["year"].between(*ONI_YEARS)]
    fig, ax = figure(1, 1, width="double", height_mm=62)
    t, v = d["T"].to_numpy(), d["oni"].to_numpy()
    ax.fill_between(t, 0.5, v, where=v >= 0.5, color=C_WARM, alpha=0.75, lw=0, interpolate=True)
    ax.fill_between(t, -0.5, v, where=v <= -0.5, color=C_COLD, alpha=0.75, lw=0, interpolate=True)
    ax.plot(t, v, color="black", lw=0.7)
    ax.axhline(0, color="black", lw=0.4)
    for y, ls in ((0.5, (0, (4, 2))), (-0.5, (0, (4, 2))), (1.5, (0, (1, 2))), (-1.5, (0, (1, 2)))):
        ax.axhline(y, color="#7F7F7F", lw=0.5, ls=ls, zorder=1)
    ax.text(ONI_YEARS[1] + 1.05, 1.5, "strong", va="center", ha="left", fontsize=FONT_TICK, color="#4D4D4D")
    ax.text(ONI_YEARS[1] + 1.05, -1.5, "strong", va="center", ha="left", fontsize=FONT_TICK, color="#4D4D4D")
    for name, y0 in EVENTS.items():
        e = d[(d["T"] > y0 + 0.5) & (d["T"] < y0 + 1.5)]
        k = e["oni"].abs().idxmax()
        up = e.loc[k, "oni"] > 0
        ax.annotate(f"{name}\n{e.loc[k, 'oni']:+.2f} ({e.loc[k, 'season']})".replace("-", "−"), (e.loc[k, "T"], e.loc[k, "oni"]), xytext=(0, 5 if up else -5),
                    textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=FONT_TICK)
    ax.set_xlim(ONI_YEARS[0], ONI_YEARS[1] + 1)
    ax.set_xticks(np.arange(ONI_YEARS[0], ONI_YEARS[1] + 2, 5))
    ax.set_xticks(np.arange(ONI_YEARS[0], ONI_YEARS[1] + 2, 1), minor=True)
    ax.set_ylim(-3, 3.5)
    ax.set_yticks(np.arange(-3, 3.1, 1))
    ax.set_ylabel("Oceanic Niño Index (°C)")
    ax.set_xlabel("Year")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc=C_WARM, alpha=0.75, lw=0, label="El Niño conditions (ONI ≥ +0.5)"),
                       Rectangle((0, 0), 1, 1, fc=C_COLD, alpha=0.75, lw=0, label="La Niña conditions (ONI ≤ −0.5)")], loc="upper left", ncol=2)
    os.makedirs(OUT, exist_ok=True)
    save(fig, os.path.join(OUT, "FigureA4.png"))


if __name__ == "__main__":
    use_style()
    fig_oni()

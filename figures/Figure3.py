import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from plot_style import COLORS, FONT_TICK, figure, panel_label, save, scatter_points, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "Figure3")
OUT = os.path.join(HERE, "output")
W_M2 = r"W m$^{-2}$"
BOX = dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5)
CMAP = LinearSegmentedColormap.from_list("rdylbu_soft", plt.cm.RdYlBu_r(np.linspace(0.14, 1.0, 256)))
LIM = (0, 250)
VMIN = 0.007


def stats(o, s):
    k, b = np.polyfit(o, s, 1)
    return dict(R2=np.corrcoef(o, s)[0, 1] ** 2, RMSE=np.sqrt(np.mean((s - o) ** 2)), BIAS=np.mean(s - o), SLOPE=k, INTERCEPT=b, N=len(o))


def points(ax, o, s, shown, lim, unit, name):
    g = stats(o, s)
    lo, hi = lim
    text = f"CC = {np.sign(g['SLOPE']) * np.sqrt(g['R2']):.2f}\nRMSE = {g['RMSE']:.1f} {unit}\nbias = {g['BIAS']:+.1f} {unit}"
    sc = scatter_points(ax, o[shown], s[shown], CMAP, kde=True, vmin=VMIN)
    ax.plot([lo, hi], [lo, hi], color=COLORS["gray"], lw=0.6, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel(f"Observed {name} ({unit})")
    ax.set_ylabel(f"Predicted {name} ({unit})")
    ax.text(0.03, 0.98, text, transform=ax.transAxes, ha="left", va="top", fontsize=FONT_TICK, bbox=BOX, zorder=6)
    return sc


def count_note(ax, sites, n, what="site-days"):
    ax.text(0.98, 0.03, f"{sites} sites\n{n:,} {what}", transform=ax.transAxes, ha="right", va="bottom", fontsize=FONT_TICK, bbox=BOX, zorder=6)


def density_bar(fig, axes, **kw):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=CMAP), ax=axes, ticks=[0, 1], **kw)
    cb.ax.set_yticklabels(["Low", "High"])
    cb.set_label("Point density", labelpad=-6)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)


def main():
    use_style()
    d = pd.read_csv(os.path.join(DATA, "pairs_daily.csv.gz"))
    e = pd.read_csv(os.path.join(DATA, "pairs_8day.csv.gz"))
    n_sites = pd.read_csv(os.path.join(DATA, "counts.csv")).set_index("scale")["n_sites"]
    fig, axes = figure(2, 2, width=128, height_mm=120)
    for ax, x, scale, col, n_what in ((axes[0, 0], d, "daily", "le_lstm_pm", "site-days"), (axes[0, 1], d, "daily", "le_gleam4", "site-days"),
                                      (axes[1, 0], e, "8day", "le_lstm_pm", "8-day periods"), (axes[1, 1], e, "8day", "le_pmlv2", "8-day periods")):
        points(ax, x["le_observed"].to_numpy(float), x[col].to_numpy(float), x["shown"].to_numpy() == 1, LIM, W_M2, "LE")
        ax.set_ylabel(f"{'Predicted' if col == 'le_lstm_pm' else 'Estimated'} LE ({W_M2})")
        count_note(ax, n_sites[scale], len(x), what=n_what)
    density_bar(fig, axes, shrink=0.35, pad=0.015, aspect=22)
    for ax, letter, title in zip(axes.ravel(), "abcd", ("Daily LE, LSTM-PM", "Daily LE, GLEAM4", "8-day LE, LSTM-PM", "8-day LE, PMLv2")):
        panel_label(ax, letter, title)
    os.makedirs(OUT, exist_ok=True)
    save(fig, os.path.join(OUT, "Figure3.png"))


if __name__ == "__main__":
    main()

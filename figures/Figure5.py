import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import COLORS, PRODUCT_COLORS, end_on_ticks, figure, panel_label, save, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "Figure5")
OUT = os.path.join(HERE, "output")
W_M2 = r"W m$^{-2}$"
OBS_STEP, OBS_MS = 7, 1.7        # the curves are 7-day running means; the observations are drawn as one point every 7 days
C_PM, C_GL, C_PML, C_OBS = PRODUCT_COLORS["LSTM-PM"], PRODUCT_COLORS["GLEAM4"], PRODUCT_COLORS["PMLv2"], COLORS["black"]


def main():
    use_style()
    curves = pd.read_csv(os.path.join(DATA, "seasonal_curves.csv"))
    series = (("le_observed", C_OBS, "Observed"), ("le_gleam4", C_GL, "GLEAM4"), ("le_pmlv2", C_PML, "PMLv2"), ("le_lstm_pm", C_PM, "LSTM-PM"))
    cols = [s[0] for s in series]
    types = list(dict.fromkeys(curves["land_cover"]))
    n_site = curves.groupby("land_cover")["n_sites"].first()
    ncol = 4
    nrow = int(np.ceil(len(types) / ncol))
    fig, axes = figure(nrow, ncol, width="double", height_mm=10 + 42 * nrow, squeeze=False)
    days = np.arange(1, 366)
    month_start = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30]) + 1
    for k, t in enumerate(types):
        ax = axes.ravel()[k]
        g = curves[curves["land_cover"] == t].set_index("day_of_year").reindex(days)
        line = {c: g[c].to_numpy(float) for c in cols}
        for z, (col, c, lab) in enumerate(series):
            if col == "le_observed":
                ax.plot(days[OBS_STEP // 2::OBS_STEP], line[col][OBS_STEP // 2::OBS_STEP], ls="none", marker="o", ms=OBS_MS, mfc=c, mec="none", zorder=8)
                continue
            ax.plot(days, line[col], color=c, lw=1.3 if col == "le_lstm_pm" else 0.9, zorder=3 + z, solid_joinstyle="round")
        ax.set_xlim(1, 366)
        ax.set_xticks(month_start, list("JFMAMJJASOND"))
        ax.tick_params(axis="x", length=2)
        ax.set_ylim(0, max(np.nanmax(v_) for v_ in line.values()))
        ax.yaxis.set_major_locator(plt.MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        end_on_ticks(ax, "y")
        if k % ncol == 0:
            ax.set_ylabel(f"LE ({W_M2})")
        if k // ncol == nrow - 1:
            ax.set_xlabel("Month")
        panel_label(ax, "abcdefghijklmnop"[k], f"{t} ({n_site[t]} sites)")
    for ax in axes.ravel()[len(types):]:
        ax.axis("off")
    L = plt.matplotlib.lines.Line2D
    fig.legend(handles=[L([], [], ls="none", marker="o", ms=OBS_MS + 0.6, mfc=C_OBS, mec="none", label="Observed")] + [L([], [], color=c, lw=1.0, label=lab) for _, c, lab in (series[3], series[1], series[2])],
               loc="outside upper right", ncol=4, handletextpad=0.4, handlelength=1.4, columnspacing=1.4)
    os.makedirs(OUT, exist_ok=True)
    save(fig, os.path.join(OUT, "Figure5.png"))


if __name__ == "__main__":
    main()

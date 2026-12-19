import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

from plot_style import COLORS, MM, save, use_style

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "Figure2")
OUT = os.path.join(HERE, "output")
IGBP_TYPES = ["ENF", "EBF", "DNF", "DBF", "MF", "CSH", "OSH", "WSA", "SAV", "GRA", "WET", "CRO", "CVM"]
SHORT_LEN, SEG_LEN, N_SEG = 30, 7, 26
NCH = 26
HIDDEN, LAYERS = 32, 2
FC = 64
A_WEIGHT, GA_WEIGHT = 0.5, 0.5
CMAP_VAL = LinearSegmentedColormap.from_list("val", [COLORS["blue"], "#9fc8e2", "#e9e9e9", "#f0b08a", COLORS["vermillion"]])
CMAP_MASK = LinearSegmentedColormap.from_list("mask", ["#dedede", COLORS["green"]])
VLIM = 2.5
INK, RULE = "#000000", "#9a9a9a"
C_NN, C_PHY, C_OBS = COLORS["blue"], COLORS["vermillion"], "#7b4ea3"
FS, FS_S, FS_H = 6.2, 5.3, 6.8


def canvas(w, h):
    fig = plt.figure(figsize=(w * MM, h * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, ec=INK, fc="white", lw=0.6, ls="-", z=3):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))


def txt(ax, x, y, s, size=FS, color=INK, ha="center", va="center", bold=False, **kw):
    ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight="bold" if bold else "normal", zorder=6, **kw)


def arrow(ax, p0, p1, color=INK, lw=0.6, head=True):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>" if head else "-", mutation_scale=5, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, zorder=2, joinstyle="miter", capstyle="butt"))


def path(ax, pts, color=INK, lw=0.6):
    xs, ys = zip(*pts[:-1])
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt", solid_joinstyle="miter", zorder=2)
    arrow(ax, pts[-2], pts[-1], color, lw)


def target(ax, xc, y, label, ha="center"):
    ax.text(xc, y, label, fontsize=FS_S, color=C_OBS, ha=ha, va="center", zorder=6,
            bbox=dict(boxstyle="square,pad=0.35", fc="white", ec=C_OBS, lw=0.5, ls=(0, (2.2, 1.4))))


DASH = (0, (2.2, 1.4))
NV = NCH // 2
SEQS = (("Short-term sequence", "S", f"{SHORT_LEN} daily steps $\\times$ {NCH} channels"),
        ("Long-term sequence", "L", f"{N_SEG} {'weekly' if SEG_LEN == 7 else f'{SEG_LEN}-day'} steps $\\times$ {NCH} channels"))

QUANT = ((r"$o_\mathrm{1}$", r"$A_\mathrm{e}=\mu_{A_\mathrm{e}}+\sigma_{A_\mathrm{e}}\,o_\mathrm{1}$", rf"observed $LE+H$,  $w$ = {A_WEIGHT:g}"),
         (r"$o_\mathrm{2}$", r"$g_\mathrm{a}=g_\mathrm{a,0}\,\exp\mathrm{(}o_\mathrm{2}\mathrm{)}$", rf"observed $u_*^\mathrm{{2}}/u$,  $w$ = {GA_WEIGHT:g}"),
         (r"$o_\mathrm{3}$", r"$g_\mathrm{s}=g_\mathrm{s,0}\,\exp\mathrm{(}o_\mathrm{3}\mathrm{)}$", None))
PM_EQ = r"$LE=\dfrac{\mathrm{\Delta}\,A_\mathrm{e}+\rho c_p\,D\,g_\mathrm{a}}{\mathrm{\Delta}+\gamma\,\mathrm{(1}+g_\mathrm{a}/g_\mathrm{s}\mathrm{)}}$"
LE_TARGET = r"observed $LE$,  $w$ = 1"
FORCING = r"$T_\mathrm{a}$,  $P_\mathrm{a}$,  $D$"
HEAT_H, ENC_H = 11.0, 9.5
LSTM_TITLE = r"LSTM encoder, unrolled in time ($\mathbf{h}_\mathrm{0}$, $\mathbf{c}_\mathrm{0}$ from the static encoder)"
EMB_DIM = 4
STATIC_DIM = 32
N_TYPES = len(IGBP_TYPES)


def header(ax, h, x0, x1, label, color):
    ax.plot([x0, x1], [h - 7.2] * 2, color=color, lw=1.0, solid_capstyle="butt", zorder=2)
    txt(ax, (x0 + x1) / 2, h - 4.8, label, FS_H, color=color if color != RULE else INK)


def mini_heat(ax, x, y, w, h, data, hatch_missing):
    nr, nc = data.shape
    xe, ye = np.linspace(x, x + w, nc + 1), np.linspace(y + h, y, nr + 1)
    rows = np.arange(nr)[:, None]
    val = np.ma.masked_array(data, mask=np.broadcast_to(rows >= NV, data.shape))
    msk = np.ma.masked_array(data, mask=np.broadcast_to(rows < NV, data.shape))
    grid = dict(edgecolors="white", linewidth=0.15, antialiased=True, zorder=4)
    ax.pcolormesh(xe, ye, val, cmap=CMAP_VAL, vmin=-VLIM, vmax=VLIM, **grid)
    ax.pcolormesh(xe, ye, msk, cmap=CMAP_MASK, vmin=0, vmax=1, **grid)
    if hatch_missing:
        for r, c in zip(*np.where(data[NV:] == 0)):
            ax.add_patch(Rectangle((xe[c], ye[r + 1]), xe[1] - xe[0], ye[r] - ye[r + 1], fc="none", ec="#7f7f7f", hatch="/" * 30, lw=0, zorder=4.5))
    ax.plot([x, x + w], [ye[NV]] * 2, color=INK, lw=0.5, solid_capstyle="butt", zorder=5)


def input_block(ax, x, y, w, data, seq, hatch):
    name, _, shape = seq
    txt(ax, x, y + 12.1, name, FS, ha="left", bold=True)
    txt(ax, x, y + 9.2, shape, FS_S, ha="left")
    mini_heat(ax, x, y + 1.25 - HEAT_H / 2, w, HEAT_H, data, hatch)


def encoder(ax, xc, yc, w=17.5, h=ENC_H):
    box(ax, xc - w / 2, yc - h / 2, w, h, ec=C_NN, lw=0.7)
    txt(ax, xc, yc + 1.8, "LSTM encoder", FS_S + 0.4, color=C_NN, bold=True)
    txt(ax, xc, yc - 1.9, rf"{LAYERS} layers $\times$ {HIDDEN} units", 5.0)


def lstm_detail(ax, x0, top):
    cw, ch, pad = 9.0, 6.0, 2.0
    y2, y1, yx = top - 10.5, top - 19.5, top - 26.6
    c0 = x0 + pad + 7.3 + 2.3 + cw / 2
    cols = [c0, c0 + 17.5, c0 + 27.5, c0 + 37.5]
    steps = ["1", "2", None, "T"]
    right, bottom = cols[-1] + cw / 2 + pad, yx - 2.4
    box(ax, x0, bottom, right - x0, top - bottom, ec=RULE, lw=0.5, z=1)
    txt(ax, x0 + pad, top - 2.6, LSTM_TITLE, FS_S, ha="left")
    for layer, y in ((2, y2), (1, y1)):
        txt(ax, x0 + pad, y, f"Layer {layer}", FS_S, ha="left")
        arrow(ax, (cols[0] - cw / 2 - 2.3, y), (cols[0] - cw / 2, y))
        for k, (xc, s) in enumerate(zip(cols, steps)):
            if s is None:
                txt(ax, xc, y, "···", FS)
                arrow(ax, (cols[k - 1] + cw / 2, y), (xc - 2.0, y))
                arrow(ax, (xc + 2.0, y), (cols[k + 1] - cw / 2, y))
                continue
            last = layer == LAYERS and s == "T"
            box(ax, xc - cw / 2, y - ch / 2, cw, ch, ec=C_NN, lw=1.3 if last else 0.7, fc="#e3eef6" if last else "white")
            txt(ax, xc, y, "LSTM", FS_S, color=C_NN, bold=last)
            if k == 0:
                arrow(ax, (xc + cw / 2, y), (cols[1] - cw / 2, y))
                txt(ax, (xc + cols[1]) / 2, y + 1.9,
                    rf"$\mathbf{{h}}^{{\mathrm{{({layer})}}}}_\mathrm{{1}},\,\mathbf{{c}}^{{\mathrm{{({layer})}}}}_\mathrm{{1}}$", 5.0)
    for xc, s in zip(cols, steps):
        if s is None:
            txt(ax, xc, yx, "···", FS)
            continue
        sub = rf"\mathrm{{{s}}}" if s.isdigit() else s
        txt(ax, xc, yx, rf"$\mathbf{{x}}_{{{sub}}}$", FS)
        arrow(ax, (xc, yx + 1.7), (xc, y1 - ch / 2))
        arrow(ax, (xc, y1 + ch / 2), (xc, y2 - ch / 2))
        txt(ax, xc + 0.8, (y1 + y2) / 2, rf"$\mathbf{{h}}^{{\mathrm{{(1)}}}}_{{{sub}}}$", 5.0, ha="left")
    arrow(ax, (cols[-1], y2 + ch / 2), (cols[-1], y2 + ch / 2 + 3.6), color=C_NN, lw=0.9)
    txt(ax, cols[-1] - 1.0, y2 + ch / 2 + 2.0, r"$\mathbf{h}^{\mathrm{(2)}}_{T}$  to fusion", FS_S, color=C_NN, ha="right")
    return right, bottom


def draw(xs, xl, site):
    w, h = 120.0, 105.0
    fig, ax = canvas(w, h)
    y_s = h - 24.0
    y_l = y_s - 36.3
    y_c = (y_s + y_l) / 2
    y_n = y_s - 24.1
    header(ax, h, 4, 28, "Inputs", RULE)
    header(ax, h, 31.5, 79, "Neural network (trainable)", C_NN)
    header(ax, h, 85, 118.5, "Physical layer (fixed)", C_PHY)

    for y, data, seq in ((y_s, xs, SEQS[0]), (y_l, xl, SEQS[1])):
        yy = y + 1.25
        up = y == y_s
        input_block(ax, 4, y, 24, data, seq, hatch=up)
        arrow(ax, (28.6, yy), (31.5, yy))
        encoder(ax, 40.25, yy)
        path(ax, [(49, yy), (56, yy), (56, y_n + (1.1 if up else -1.1))])
        txt(ax, 49.8, yy + (2.3 if up else -2.5), rf"$\mathbf{{h}}^{{\mathrm{{{seq[1]}}}}}$:  {HIDDEN}", FS_S, ha="left")
    ax.add_patch(Circle((56, y_n), 1.1, fc=INK, ec=INK, lw=0, zorder=4))

    top = y_s + 1.25 - ENC_H / 2 - 3.2
    y_emb, y_fc1, y_fc2 = top - 5.8, top - 11.6, y_n
    box(ax, 31.5, top - 20.4, 17.5, 20.4, ec=C_NN, fc="none", lw=0.7)
    txt(ax, 40.25, top - 2.2, "Static encoder", FS_S + 0.4, color=C_NN, bold=True)
    for y, label in ((y_emb, f"Embedding ({EMB_DIM})"), (y_fc1, f"FC ({STATIC_DIM}), ReLU"), (y_fc2, f"FC ({STATIC_DIM})")):
        box(ax, 33, y - 1.9, 14.5, 3.8, ec=C_NN, lw=0.5)
        txt(ax, 40.25, y, label, 5.0)
    arrow(ax, (40.25, y_emb - 1.9), (40.25, y_fc1 + 1.9))
    arrow(ax, (40.25, y_fc1 - 1.9), (40.25, y_fc2 + 1.9))

    txt(ax, 4, y_emb + 5.3, "Static attributes", FS, ha="left", bold=True)
    txt(ax, 4, y_emb + 2.6, f"land-cover type ({N_TYPES} classes)", FS_S, ha="left")
    cell = 24.0 / N_TYPES
    onehot = np.zeros((1, N_TYPES))
    onehot[0, IGBP_TYPES.index(site["land_cover_type"])] = 1
    grid = dict(edgecolors="white", linewidth=0.15, antialiased=True, zorder=4)
    ax.pcolormesh(np.linspace(4, 28, N_TYPES + 1), [y_emb - cell / 2, y_emb + cell / 2], onehot, cmap=CMAP_MASK, vmin=0, vmax=1, **grid)
    ax.pcolormesh([4, 4 + cell], [y_fc1 - cell / 2, y_fc1 + cell / 2], [[float(site["latitude"]) / 90.0]], cmap=CMAP_VAL, vmin=-1, vmax=1, **grid)
    txt(ax, 4 + cell + 1.2, y_fc1, "latitude", FS_S, ha="left")
    ax.pcolormesh([16, 16 + cell], [y_fc1 - cell / 2, y_fc1 + cell / 2], [[float(site["elevation_m"]) / 1000.0]], cmap=CMAP_VAL, vmin=-VLIM, vmax=VLIM, **grid)
    txt(ax, 16 + cell + 1.2, y_fc1, "elevation", FS_S, ha="left")
    arrow(ax, (28.6, y_emb), (33, y_emb))
    arrow(ax, (28.6, y_fc1), (33, y_fc1))
    arrow(ax, (47.5, y_n), (54.9, y_n))
    txt(ax, 49.8, y_n + 2.0, rf"$\mathbf{{e}}$:  {STATIC_DIM}", FS_S, ha="left")
    for y_from, y_to in ((top, y_s + 1.25 - ENC_H / 2), (top - 20.4, y_l + 1.25 + ENC_H / 2)):
        arrow(ax, (45.5, y_from), (45.5, y_to))
        txt(ax, 44.6, (y_from + y_to) / 2, r"linear:  $\mathbf{h}_\mathrm{0},\,\mathbf{c}_\mathrm{0}$", 5.0, ha="right")
    txt(ax, 54.4, y_n + 11.0, "concatenate", FS_S, rotation=90)

    arrow(ax, (57.1, y_n), (62, y_n))
    txt(ax, 59.6, y_n + 2.0, f"{2 * HIDDEN + STATIC_DIM}", FS_S)
    for x, label in ((62, f"Fully connected ({FC}), ReLU"), (73, "Linear (3)")):
        box(ax, x, y_l - 4.5, 6, y_s - y_l + 11.5, ec=C_NN, lw=0.7)
        txt(ax, x + 3, y_c + 1.25, label, FS_S, rotation=90)
    arrow(ax, (68, y_n), (73, y_n))
    txt(ax, 70.5, y_n + 2.0, f"{FC}", FS_S)

    ys = [y_s + 1.25, y_c + 1.25, y_l + 1.25]
    for y, (o, eq, obs) in zip(ys, QUANT):
        arrow(ax, (79, y), (85, y))
        txt(ax, 81.8, y + 1.9, o, FS_S)
        box(ax, 85, y - 2.6, 24, 5.2, ec=C_PHY, lw=0.7)
        txt(ax, 97, y, eq, FS)
        ax.plot([109, 113.5], [y, y], color=C_PHY, lw=0.6, solid_capstyle="butt", zorder=2)
        if obs:
            target(ax, 97, y - 5.55, obs)
    yq = y_l - 17.0
    path(ax, [(113.5, ys[0]), (113.5, yq + 8)], color=C_PHY)
    box(ax, 84.5, yq - 8, 34, 16, ec=C_PHY, lw=0.9)
    txt(ax, 101.5, yq, PM_EQ, 7.4)

    y_r = yq - 17.0
    box(ax, 84.5, y_r - 4, 19, 8, ec=INK, lw=0.5)
    txt(ax, 94, y_r + 1.6, "Same-day forcing", FS_S)
    txt(ax, 94, y_r - 1.6, FORCING, FS)
    arrow(ax, (94, y_r + 4), (94, yq - 8))
    arrow(ax, (112.5, yq - 8), (112.5, y_r + 5), color=C_PHY)
    box(ax, 107, y_r - 5, 11, 10, ec=INK, lw=0.9)
    txt(ax, 112.5, y_r + 1.3, r"$LE$", 7.6)
    txt(ax, 112.5, y_r - 2.6, r"W m$^{-2}$", 5.0)
    ax.plot([112.5, 112.5], [y_r - 5, y_r - 6.6], color=C_OBS, lw=0.5, ls=DASH, zorder=2)
    target(ax, 118.4, y_r - 8.6, LE_TARGET, ha="right")

    x_f, top = 14.0, y_l - 8.75
    right, bottom = lstm_detail(ax, x_f, top)
    y_enc = y_l + 1.25 - ENC_H / 2
    for xa, xb in ((31.5, x_f), (49.0, right)):
        ax.plot([xa, xb], [y_enc, top], color=RULE, lw=0.5, solid_capstyle="round", zorder=1)

    box(ax, x_f, bottom - 5.6, 5, 3.2, ec=C_OBS, lw=0.5, ls=DASH)
    txt(ax, x_f + 6.3, bottom - 4.0, "training target (flux-tower sites only);  $w$, weight in the loss", FS_S, color=C_OBS, ha="left")
    os.makedirs(OUT, exist_ok=True)
    save(fig, os.path.join(OUT, "Figure2.png"))


def main():
    use_style()
    xs = pd.read_csv(os.path.join(DATA, "short_term_sequence.csv"), index_col=0).to_numpy()
    xl = pd.read_csv(os.path.join(DATA, "long_term_sequence.csv"), index_col=0).to_numpy()
    site = pd.read_csv(os.path.join(DATA, "static_attributes.csv")).iloc[0]
    plt.rcParams["mathtext.default"] = "it"
    plt.rcParams["hatch.linewidth"] = 0.25
    draw(xs, xl, site)


if __name__ == "__main__":
    main()

import argparse
import glob
import os
import shutil

import numpy as np
import pandas as pd
import torch

from LSTM_PM import LSTMPM, N_SEG, SEG_LEN, SHORT_LEN, fluxes

ROOT = os.environ.get("VIRTUAL_ET_ROOT", "data")
PROC = f"{ROOT}/processed_data"
TRAIN_DIR = f"{PROC}/train_data"
SITE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sites")
VAL_TABLE = f"{SITE_DIR}/fluxnet_validation_sites.csv"
PRODUCTION_SITES = f"{SITE_DIR}/fluxnet_production_sites.csv"
OUT_DIR = os.environ.get("VIRTUAL_ET_RESULT", "results") + "/lstm_pm"
MODEL_DIR = f"{ROOT}/models/lstm_pm"

INPUT_NAMES = ["TA_F", "TD", "VPD_F", "WS_F", "PA_F", "P_F", "NDVI", "LSWI", "NIRV", "RA", "TMAX", "TMIN", "DTR"]
P_CH = 5
SITE_CAP = 365
A_WEIGHT, GA_WEIGHT = 0.5, 0.5
GA_RANGE = (0.001, 1.0)

HIDDEN, LAYERS = 32, 2
BATCH, WEIGHT_DECAY, GRAD_CLIP = 512, 1e-4, 1.0
LR, FACTOR, LR_MIN = 1e-6, 0.5, 1e-7
MAX_EPOCHS = 1500
SMOOTH = 10
REL_DELTA = 0.01
REL_TOL = 0.03
REL_SELECT = 0.01
TRAIN_WINDOW, REL_DROP = 25, 0.01
MAX_HALVE = 3
CONFIRM = 25
WORSE_STOP = 25
SAVE_EVERY = 25
EVAL_BATCH = 8192


def site_weights(n_site):
    return np.minimum(1.0, SITE_CAP / np.asarray(n_site, dtype=np.float64))


def saturation_vp(t):
    return 6.108 * np.exp(17.27 * t / (t + 237.3))


def seg_log_stats(values, select, seg_len):
    lp = values[:, P_CH].astype(np.float64)
    ok = ~np.isnan(lp)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, np.expm1(lp), 0.0))])
    cn = np.concatenate([[0], np.cumsum(ok)])
    t = np.where(select)[0]
    t = t[t >= seg_len - 1]
    s, n = cs[t + 1] - cs[t + 1 - seg_len], cn[t + 1] - cn[t + 1 - seg_len]
    x = np.log1p(s[n > 0])
    return float(x.mean()), float(x.std())


class WindowBuilder:

    def __init__(self, values, mask, device, seg_len=SEG_LEN, n_seg=N_SEG):
        v = torch.as_tensor(values)
        self.valid = ~torch.isnan(v)
        self.values = torch.nan_to_num(v, nan=0.0)
        self.mask = torch.as_tensor(mask).float()
        zero = torch.zeros(1, v.shape[1], dtype=torch.float64)
        self.cs_val = torch.cat([zero, torch.cumsum(self.values.double(), 0)])
        self.cs_cnt = torch.cat([zero, torch.cumsum(self.valid.double(), 0)])
        self.cs_mask = torch.cat([zero, torch.cumsum(self.mask.double(), 0)])
        p_mm = torch.expm1(self.values[:, P_CH].double()) * self.valid[:, P_CH]
        self.cs_p = torch.cat([zero[:, 0], torch.cumsum(p_mm, 0)])
        for k, x in list(vars(self).items()):
            setattr(self, k, x.to(device))
        self.device = device
        self.seg_len, self.n_seg = seg_len, n_seg
        self.mean = self.std = self.p_mean = self.p_std = None

    def set_stats(self, mean, std, p_mean, p_std):
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=self.device)
        self.std = torch.as_tensor(std, dtype=torch.float32, device=self.device)
        self.p_mean, self.p_std = float(p_mean), float(p_std)

    def batch(self, g, short_len=SHORT_LEN):
        idx = g[:, None] + torch.arange(-short_len + 1, 1, device=self.device)[None, :]
        z = (self.values[idx] - self.mean) / self.std * self.valid[idx]
        xs = torch.cat([z, self.mask[idx]], dim=2)
        edges = g[:, None] + 1 - self.seg_len * torch.arange(self.n_seg, -1, -1, device=self.device)[None, :]
        s, c, m = self.cs_val[edges], self.cs_cnt[edges], self.cs_mask[edges]
        seg_sum, seg_cnt = s[:, 1:] - s[:, :-1], c[:, 1:] - c[:, :-1]
        zl = ((seg_sum / seg_cnt.clamp(min=1)).float() - self.mean) / self.std * (seg_cnt > 0)
        p = self.cs_p[edges]
        ps = torch.log1p(p[:, 1:] - p[:, :-1]).float()
        zl[:, :, P_CH] = (ps - self.p_mean) / self.p_std * (seg_cnt[:, :, P_CH] > 0)
        frac = ((m[:, 1:] - m[:, :-1]) / self.seg_len).float()
        return xs, torch.cat([zl, frac], dim=2)


def input_tensors(v, m, site, sites, device):
    i_ta, i_td, i_vpd, i_pa = (INPUT_NAMES.index(k) for k in ("TA_F", "TD", "VPD_F", "PA_F"))
    ok = (m[:, i_ta] == 1) & (m[:, i_td] == 1)
    with np.errstate(invalid="ignore"):
        vpd = np.clip(saturation_vp(v[:, i_ta].astype(np.float64)) - saturation_vp(v[:, i_td].astype(np.float64)), 0, None)
    v[:, i_vpd] = np.where(ok, vpd, np.nan).astype(np.float32)
    m[:, i_vpd] = ok.astype(m.dtype)
    static = np.stack([sites["LATITUDE"].to_numpy(float) / 90.0, sites["DEM"].to_numpy(float) / 1000.0], axis=1).astype(np.float32)
    return {
        "builder": WindowBuilder(v, m, device),
        "site_t": torch.as_tensor(site, device=device).long(),
        "static_t": torch.as_tensor(static, device=device),
        "igbp_t": torch.as_tensor(sites["IGBP_INDEX"].to_numpy().copy(), device=device).long(),
        "ta_t": torch.as_tensor(np.nan_to_num(v[:, i_ta]), device=device),
        "pa_t": torch.as_tensor(np.nan_to_num(v[:, i_pa], nan=101.3), device=device),
        "vpd_t": torch.as_tensor(np.nan_to_num(v[:, i_vpd]) / 10.0, device=device),
    }


def load_data(device):
    a = np.load(f"{TRAIN_DIR}/fluxnet_arrays.npz")
    f = np.load(f"{TRAIN_DIR}/fluxnet_arrays_flux.npz")
    sites = pd.read_csv(f"{SITE_DIR}/fluxnet_sites.csv")
    v = a["values"].copy()
    d = input_tensors(v, a["mask"].copy(), a["site"], sites, device)
    ga = f["ga_obs"]
    ga_ok = np.isfinite(ga) & (ga > GA_RANGE[0]) & (ga < GA_RANGE[1])
    d.update({"sites": sites, "values": v, "site": a["site"], "date": a["date"], "le": a["le"], "sample": a["sample"],
              "h": f["h"], "ga_obs": np.where(ga_ok, ga, np.nan).astype(np.float32),
              "sample_site": a["site"][a["sample"]]})
    w = np.zeros(len(a["le"]), np.float32)
    w[a["sample"]] = site_weights(np.bincount(d["sample_site"], minlength=len(sites))[d["sample_site"]])
    for name, x in (("le_t", a["le"]), ("w_t", w), ("h_t", np.nan_to_num(f["h"])), ("hok_t", np.isfinite(f["h"])),
                    ("lga_t", np.log(np.where(ga_ok, ga, 1.0))), ("gaok_t", ga_ok)):
        d[name] = torch.as_tensor(x.astype(np.float32), device=device)
    return d


def forward(model, d, g, st):
    xs, xl = d["builder"].batch(g, SHORT_LEN)
    s = d["site_t"][g]
    raw = model(xs, xl, d["static_t"][s], d["igbp_t"][s])
    return fluxes(raw, st, d["ta_t"][g], d["pa_t"][g], d["vpd_t"][g])


def losses(out, d, g, st):
    w = d["w_t"][g]
    wh, wg = w * d["hok_t"][g], w * d["gaok_t"][g]
    s_le = (w * ((out["le"] - d["le_t"][g]) / st["le_std"]) ** 2).sum()
    s_a = (wh * ((out["a"] - d["le_t"][g] - d["h_t"][g]) / st["a_std"]) ** 2).sum()
    s_ga = (wg * (torch.log(out["ga"]) - d["lga_t"][g]) ** 2).sum() / st["lga_var"]
    return torch.stack([s_le, s_a, s_ga]), torch.stack([w.sum(), wh.sum(), wg.sum()])


@torch.no_grad()
def evaluate(model, d, idx, st, keep=False):
    model.eval()
    tot = torch.zeros(2, 3, dtype=torch.float64, device=d["le_t"].device)
    outs = []
    for i in range(0, len(idx), EVAL_BATCH):
        g = torch.as_tensor(idx[i:i + EVAL_BATCH], device=d["le_t"].device)
        out = forward(model, d, g, st)
        s, w = losses(out, d, g, st)
        tot[0] += s.double()
        tot[1] += w.double()
        if keep:
            outs.append({k: v.float().cpu().numpy() for k, v in out.items()})
    loss = dict(zip(("le", "a", "ga"), (tot[0] / tot[1].clamp(min=1e-9)).tolist()))
    loss["total"] = loss["le"] + A_WEIGHT * loss["a"] + GA_WEIGHT * loss["ga"]
    return (loss, {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}) if keep else loss


def split_and_stats(d, fold):
    sites = d["sites"]
    if fold == 0:
        role = pd.read_csv(PRODUCTION_SITES).set_index("SITE_ID")["ROLE"].reindex(sites["SITE_ID"]).to_numpy()
    else:
        val = pd.read_csv(VAL_TABLE)
        val = sites["SITE_ID"].isin(val.loc[val["FOLD"] == fold, "SITE_ID"]).to_numpy()
        role = np.where(sites["GROUP"].to_numpy() == fold, "test", np.where(val, "val", "train"))
    site_role = role[d["sample_site"]]
    idx = {r: d["sample"][site_role == r] for r in ("train", "val", "test")}
    in_train = np.isin(d["site"], np.where(role == "train")[0])
    v = d["values"][in_train]
    norm = {"mean": np.nanmean(v, axis=0), "std": np.nanstd(v, axis=0)}
    norm["p_mean"], norm["p_std"] = seg_log_stats(d["values"], in_train, SEG_LEN)
    le, h, ga = d["le"][idx["train"]], d["h"][idx["train"]], d["ga_obs"][idx["train"]]
    ok, lga = np.isfinite(h), np.log(ga[np.isfinite(ga)])
    st = {"le_std": float(le.std()), "a_mean": float((le + h)[ok].mean()), "a_std": float((le + h)[ok].std()),
          "ga0": float(np.exp(np.median(lga))), "lga_var": float(lga.var())}
    return idx, norm, st


def smooth_series(v, n=SMOOTH):
    c = np.concatenate([[0.0], np.cumsum(np.asarray(v, dtype=float))])
    k = np.arange(1, len(v) + 1)
    return (c[k] - c[np.maximum(k - n, 0)]) / np.minimum(k, n)


class Stopper:

    def __init__(self, lr0):
        self.lr = lr0
        self.best = self.ref = float("inf")
        self.last_new = 0
        self.worse_n, self.n_halved, self.stage_start, self.conv = 0, 0, 0, None
        self.flat, self.smooth, self.val = False, float("nan"), []

    def step(self, epoch, train, val):
        self.val.append(val)
        v = self.smooth = float(np.mean(self.val[-SMOOTH:]))
        self.best = min(self.best, v)
        if v < self.ref * (1 - REL_DELTA):
            self.ref, self.last_new = v, epoch
            self.worse_n, self.conv = 0, None
        elif v > self.best * (1 + REL_TOL):
            self.worse_n += 1
        else:
            self.worse_n = 0
        w = TRAIN_WINDOW
        self.flat = (epoch > w and epoch - self.stage_start >= w and epoch - self.last_new >= w
                     and train[-1 - w] - train[-1] < REL_DROP * train[-1 - w])
        if self.conv is None and self.flat:
            if self.n_halved < MAX_HALVE:
                self.lr = max(self.lr * FACTOR, LR_MIN)
                self.n_halved += 1
                self.stage_start = epoch
            else:
                self.conv = epoch
        return (self.conv is not None and epoch - self.conv >= CONFIRM) or self.worse_n >= WORSE_STOP

    def status(self):
        return {"val_smooth": self.smooth, "n_halved": self.n_halved, "flat": int(self.flat), "worse_n": self.worse_n,
                "conv_epoch": self.conv or 0}

    def taken(self, val):
        v = smooth_series(np.asarray(val, dtype=float))
        v = v[:self.conv or len(v)]
        return int(np.where(v <= v.min() * (1 + REL_SELECT))[0].max()) + 1


def predict(model, d, index, st, fold):
    _, out = evaluate(model, d, index, st, keep=True)
    return pd.DataFrame({
        "SITE_ID": d["sites"]["SITE_ID"].to_numpy()[d["site"][index]],
        "DATE": (np.datetime64("1970-01-01") + d["date"][index].astype("timedelta64[D]")).astype(str),
        "LE_OBS": d["le"][index], "LE_PRED": out["le"], "A_PRED": out["a"], "GA": out["ga"], "GS": out["gs"],
        "GA_OBS": d["ga_obs"][index], "GROUP": fold})


def run_name(fold):
    return f"fold{fold:02d}" if fold else "production"


def train_fold(d, fold, max_epochs, device):
    name = run_name(fold)
    idx, norm, st = split_and_stats(d, fold)
    d["builder"].set_stats(norm["mean"], norm["std"], norm["p_mean"], norm["p_std"])

    seed = 1000 + fold
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = LSTMPM(hidden=HIDDEN, layers=LAYERS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    weight = torch.tensor([1.0, A_WEIGHT, GA_WEIGHT], device=device)

    log_file = f"{OUT_DIR}/training_log_{name}.csv"
    ckpt_dir = f"{MODEL_DIR}/{name}_epochs"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    os.makedirs(ckpt_dir)
    stopper = Stopper(LR)
    rows = []
    for epoch in range(1, max_epochs + 1):
        lr = stopper.lr
        for pg in opt.param_groups:
            pg["lr"] = lr
        model.train()
        ep_t = torch.as_tensor(rng.permutation(idx["train"]), device=device)
        for i in range(0, len(ep_t), BATCH):
            g = ep_t[i:i + BATCH]
            s, w = losses(forward(model, d, g, st), d, g, st)
            loss = (weight * s / w.clamp(min=1e-6)).sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
        row = {"fold": fold, "epoch": epoch, "lr": lr}
        for r in ("train", "val"):
            row.update({f"{r}_{k}": x for k, x in evaluate(model, d, idx[r], st).items()})
        rows.append(row)
        stop = stopper.step(epoch, [r["train_le"] for r in rows], row["val_le"])
        row.update(stopper.status())

        torch.save({k: x.detach().cpu() for k, x in model.state_dict().items()}, f"{ckpt_dir}/e{epoch:04d}.pt")
        if stopper.last_new == epoch:
            for f in glob.glob(f"{ckpt_dir}/e*.pt"):
                if int(os.path.basename(f)[1:5]) < epoch:
                    os.remove(f)
        pd.DataFrame(rows).to_csv(log_file, index=False, float_format="%.6g")
        if epoch % SAVE_EVERY == 0:
            print(f"    {name} epoch {epoch}: " + ", ".join(f"{r} total {row[f'{r}_total']:.4f} LE {row[f'{r}_le']:.4f}" for r in ("train", "val"))
                  + f", learning rate {lr:g}", flush=True)
        if stop:
            break

    b = rows[stopper.taken([r["val_le"] for r in rows]) - 1]
    best_state = torch.load(f"{ckpt_dir}/e{b['epoch']:04d}.pt", map_location=device)
    model.load_state_dict(best_state)
    predict(model, d, idx["val"], st, fold).to_csv(f"{OUT_DIR}/predictions_validation_{name}.csv", index=False, float_format="%.5g")
    if fold:
        predict(model, d, idx["test"], st, fold).to_csv(f"{OUT_DIR}/predictions_{name}.csv", index=False, float_format="%.5g")
    torch.save({"state_dict": best_state, **norm, "stats": st, "fold": fold, "epoch": b["epoch"]}, f"{MODEL_DIR}/{name}.pt")
    print(f"{name}: epoch {b['epoch']} selected ({len(rows)} epochs), LE loss train {b['train_le']:.4f} validation {b['val_le']:.4f}"
          + (f" test {evaluate(model, d, idx['test'], st)['le']:.4f}" if fold else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=[1])
    ap.add_argument("--production", action="store_true")
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = False, True
    device = torch.device("cuda")
    d = load_data(device)
    torch.use_deterministic_algorithms(True)
    for fold in [0] if args.production else args.folds:
        if os.path.exists(f"{MODEL_DIR}/{run_name(fold)}.pt"):
            print(f"{run_name(fold)} already done, skipped")
            continue
        train_fold(d, fold, args.epochs, device)


if __name__ == "__main__":
    main()

import torch
import torch.nn as nn

DYNAMIC_INPUTS = ["TA", "TD", "VPD", "WS", "PA", "P", "NDVI", "LSWI", "NIRv", "RA", "TMAX", "TMIN", "DTR"]
IGBP_TYPES = ["ENF", "EBF", "DNF", "DBF", "MF", "CSH", "OSH", "WSA", "SAV", "GRA", "WET", "CRO", "CVM"]
SHORT_LEN = 30
SEG_LEN = 7
N_SEG = 26

CP = 1013.0
RD = 287.05
EPS = 0.622
GS0 = 0.005
LOG_RANGE = 6.0


def pm_terms(ta, pa):
    es = 0.6108 * torch.exp(17.27 * ta / (ta + 237.3))
    delta = 4098.0 * es / (ta + 237.3) ** 2
    lam = (2.501 - 0.002361 * ta) * 1e6
    gamma = CP * pa / (EPS * lam)
    rho_cp = pa * 1000.0 / (RD * (ta + 273.15)) * CP
    return delta, gamma, rho_cp


def penman_monteith(a, ga, gs, ta, pa, vpd):
    delta, gamma, rho_cp = pm_terms(ta, pa)
    le = (delta * a + rho_cp * vpd * ga) / (delta + gamma * (1.0 + ga / gs))
    return le, a - le


class LSTMPM(nn.Module):

    def __init__(self, n_dynamic=len(DYNAMIC_INPUTS), n_static_num=2, n_types=len(IGBP_TYPES), hidden=32, layers=2, static_dim=32, emb_dim=4):
        super().__init__()
        self.hidden, self.layers = hidden, layers
        n_in = 2 * n_dynamic
        self.emb = nn.Embedding(n_types, emb_dim)
        self.static = nn.Sequential(nn.Linear(n_static_num + emb_dim, static_dim), nn.ReLU(), nn.Linear(static_dim, static_dim))
        self.h0_s, self.c0_s = nn.Linear(static_dim, hidden * layers), nn.Linear(static_dim, hidden * layers)
        self.h0_l, self.c0_l = nn.Linear(static_dim, hidden * layers), nn.Linear(static_dim, hidden * layers)
        self.lstm_s = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True)
        self.lstm_l = nn.LSTM(n_in, hidden, num_layers=layers, batch_first=True)
        self.fuse = nn.Sequential(nn.Linear(2 * hidden + static_dim, 64), nn.ReLU())
        nn.Linear(64, 1)  # unused and not trained, kept only to reproduce the paper's parameter initialization
        self.out = nn.Linear(64, 3)

    def _init_state(self, lin, e):
        return lin(e).view(len(e), self.layers, self.hidden).transpose(0, 1).contiguous()

    def forward(self, x_short, x_long, static_num, igbp):
        e = self.static(torch.cat([static_num, self.emb(igbp)], dim=1))
        _, (hs, _) = self.lstm_s(x_short, (self._init_state(self.h0_s, e), self._init_state(self.c0_s, e)))
        _, (hl, _) = self.lstm_l(x_long, (self._init_state(self.h0_l, e), self._init_state(self.c0_l, e)))
        return self.out(self.fuse(torch.cat([hs[-1], e, hl[-1]], dim=1)))


def fluxes(raw, stats, ta, pa, vpd):
    a = raw[:, 0] * stats["a_std"] + stats["a_mean"]
    ga = stats["ga0"] * torch.exp(raw[:, 1].clamp(-LOG_RANGE, LOG_RANGE))
    gs = GS0 * torch.exp(raw[:, 2].clamp(-LOG_RANGE, LOG_RANGE))
    le, h = penman_monteith(a, ga, gs, ta, pa, vpd)
    return {"le": le, "h": h, "a": a, "ga": ga, "gs": gs}


if __name__ == "__main__":
    model = LSTMPM()
    n = 4
    x_short = torch.randn(n, SHORT_LEN, 2 * len(DYNAMIC_INPUTS))
    x_long = torch.randn(n, N_SEG, 2 * len(DYNAMIC_INPUTS))
    static_num = torch.tensor([[39.3, 285.0], [51.1, 120.0], [-2.6, 90.0], [35.0, 1500.0]]) / torch.tensor([90.0, 1000.0])
    igbp = torch.tensor([3, 11, 1, 9])
    stats = {"a_mean": 80.0, "a_std": 60.0, "ga0": 0.03}
    ta = torch.tensor([20.0, 15.0, 26.0, 8.0])
    pa = torch.tensor([98.0, 100.0, 100.5, 85.0])
    vpd = torch.tensor([1.2, 0.6, 0.9, 0.4])
    out = fluxes(model(x_short, x_long, static_num, igbp), stats, ta, pa, vpd)
    for k, v in out.items():
        print(k, v.detach().numpy().round(4))
    print("parameters", sum(p.numel() for p in model.parameters()))

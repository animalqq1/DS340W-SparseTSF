"""
NumPy copy of SparseTSF and SparseTSF-R (CPU only, no PyTorch). DS 340W, Andrew Sim.

Every number in the paper's Tables III-VII was produced with this file (see numpy_cpu/README.md); the PyTorch
model in models/SparseTSF_R.py is the same model for GPU / Colab runs. Before the experiments, this copy was
checked against the PyTorch SparseTSF baseline run in Colab (ETTh1, H = 96: test MSE 0.3530 here vs 0.3539).

It follows the PyTorch code path of SparseTSF (commit f5cb175) step by step:
  * data: same borders as data_provider/data_loader.py (ETT: 12 / 4 / 4 months), StandardScaler fitted on the
    training split only, features='M' (every variable forecast separately with shared weights)
  * model: SparseTSF = subtract the window mean -> Conv1d(kernel 2*(24//2)+1 = 25, no bias) + residual
    -> reshape into 30 days x 24 hours -> shared Linear(30 -> H/24, no bias) -> add the mean back.
    SparseTSF-R adds Branch 2 exactly as in models/SparseTSF_R.py (typical day, last 48 h deviation,
    E: 48 -> 2, D: 2 -> H, D starts at zero), plus the R-TiDE, R-Decay, R-NoDeseason and two-stage options.
  * init: PyTorch defaults (U(-1/sqrt(fan_in), 1/sqrt(fan_in))); the Branch 2 decoder starts at 0
  * training: Adam, MSE, batch size 256, shuffled training windows, lradj='type3',
    early stopping (patience 5) on the validation loss, best epoch restored
  * testing: scored once on the unseen test split, both on every test window (used in the paper) and with
    the original loader that drops the last incomplete batch
  * --res_scale, --res_wd and --res_lr_mult are extra options tried during development; they are off by
    default and are not used in the paper.

Usage (from the repo root):
  python numpy_cpu/np_sparsetsf.py --data ETTh1 --pred_len 96 --use_residual 1 --seed 2023 --tag SparseTSF-R
Appends one JSON line per run to --out. numpy_cpu/run_paper_experiments.sh runs every experiment in the paper.
"""
import argparse, json, os, time
import numpy as np
import pandas as pd

F = np.float32


# ----------------------------------------------------------------------------------- data
def load_splits(name, root, seq_len):
    if name in ("ETTh1", "ETTh2"):
        df = pd.read_csv(os.path.join(root, f"{name}.csv"))
        b1 = [0, 12 * 30 * 24 - seq_len, 12 * 30 * 24 + 4 * 30 * 24 - seq_len]
        b2 = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        vals = df[df.columns[1:]].values
    else:  # custom (Electricity)
        df = pd.read_csv(os.path.join(root, f"{name.lower()}.csv"))
        cols = [c for c in df.columns if c not in ("date", "OT")] + ["OT"]
        vals = df[cols].values
        n = len(df)
        n_tr, n_te = int(n * 0.7), int(n * 0.2)
        n_va = n - n_tr - n_te
        b1 = [0, n_tr - seq_len, n - n_te - seq_len]
        b2 = [n_tr, n_tr + n_va, n]
    tr = vals[b1[0]:b2[0]]
    mu, sd = tr.mean(0), tr.std(0)  # sklearn StandardScaler uses the population std
    sd = np.where(sd == 0, 1.0, sd)
    z = ((vals - mu) / sd).astype(F)
    return [z[b1[i]:b2[i]] for i in range(3)]


class Windows:
    def __init__(self, arr, L, H):
        self.a, self.L, self.H = arr, L, H
        self.n = len(arr) - L - H + 1
        self.offL = np.arange(L)
        self.offH = np.arange(L, L + H)

    def batch(self, idx):
        x = self.a[idx[:, None] + self.offL]  # B, L, C
        y = self.a[idx[:, None] + self.offH]  # B, H, C
        return x, y


# ----------------------------------------------------------------------------------- model
BRANCH = ("E", "D", "A1", "a1", "A2", "a2", "S", "s", "e", "theta")


class Adam:
    def __init__(self, params, lr, mult=None, wd=None, frozen=()):
        self.p, self.lr, self.t = params, lr, 0
        self.mult, self.wd, self.frozen = mult or {}, wd or {}, set(frozen)
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, grads, b1=0.95, b2=0.999, eps=1e-8):
        self.t += 1
        c1, c2 = 1 - b1 ** self.t, 1 - b2 ** self.t
        for k, g in grads.items():
            if k in self.frozen:
                continue
            if self.wd.get(k, 0):
                g = g + self.wd[k] * self.p[k]  # L2 penalty, like torch Adam(weight_decay=...)
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh, vh = self.m[k] / c1, self.v[k] / c2
            self.p[k] -= (self.lr * self.mult.get(k, 1.0) * mh / (np.sqrt(vh) + eps)).astype(F)


def u(rng, shape, fan_in):
    b = 1.0 / np.sqrt(fan_in)
    return rng.uniform(-b, b, size=shape).astype(F)


class Model:
    """SparseTSF (use_residual=0) or SparseTSF-R (use_residual=1).
    res_hidden>0 -> TiDE-style residual MLP encoder.  deseason=0 -> ablation: Branch 2 sees the raw
    (mean-centred) recent hours instead of their deviation from the window's typical day.
    trend=1 -> extra variant: Branch 2 also gets the last-day minus first-day level difference."""

    def __init__(self, L, H, w, use_residual, res_len, res_rank, res_hidden, deseason, rng, res_scale=0, res_mode="lowrank"):
        self.L, self.H, self.w = L, H, w
        self.n, self.m = L // w, H // w
        self.K = 2 * (w // 2) + 1
        self.pad = w // 2
        self.use_residual, self.res_len, self.res_rank, self.res_hidden = use_residual, res_len, res_rank, res_hidden
        self.deseason = deseason
        self.res_scale = res_scale
        self.res_mode = res_mode
        p = {"conv": u(rng, (self.K,), self.K), "lin": u(rng, (self.m, self.n), self.n)}
        if use_residual and res_mode == "decay":
            # exponential-decay correction (first-order thermal response): corr_h = (e . r) * phi^(h+1)
            p["e"] = np.zeros((res_len,), dtype=F)
            p["theta"] = np.array([np.log(0.95 / 0.05)], dtype=F)  # phi = sigmoid(theta) starts at 0.95
        elif use_residual:
            if res_hidden > 0:
                p["A1"] = u(rng, (res_hidden, res_len), res_len); p["a1"] = u(rng, (res_hidden,), res_len)
                p["A2"] = u(rng, (res_rank, res_hidden), res_hidden); p["a2"] = u(rng, (res_rank,), res_hidden)
                p["S"] = u(rng, (res_rank, res_len), res_len); p["s"] = u(rng, (res_rank,), res_len)
            else:
                p["E"] = u(rng, (res_rank, res_len), res_len)
            p["D"] = np.zeros((H, res_rank), dtype=F)
        self.p = p

    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    # x: (N, L) mean-centred series (N = B*C)
    def forward(self, xc, cache=False):
        p, L, K, pad = self.p, self.L, self.K, self.pad
        N = xc.shape[0]
        xp = np.zeros((N, L + 2 * pad), dtype=F); xp[:, pad:pad + L] = xc
        z = xc.copy()
        for j in range(K):
            z += p["conv"][j] * xp[:, j:j + L]
        zs = z.reshape(N, self.n, self.w).transpose(0, 2, 1)          # N, w, n
        ys = zs @ p["lin"].T                                           # N, w, m
        y = ys.transpose(0, 2, 1).reshape(N, self.H)                   # N, H
        c = {"xp": xp, "zs": zs}
        if self.use_residual:
            if self.deseason:
                prof = xc.reshape(N, self.n, self.w).mean(1)               # N, w
                ds = xc - np.tile(prof, self.n)
            else:
                ds = xc
            r_in = np.ascontiguousarray(ds[:, -self.res_len:])         # N, K
            if self.res_scale:  # RevIN-style: branch sees deviations in units of the window's std
                sig = (xc.std(1, keepdims=True) + 1e-5).astype(F)
                r_in = r_in / sig
                c["sig"] = sig
            if self.res_mode == "decay":
                sc = r_in @ p["e"]                                          # N
                phi = 1.0 / (1.0 + np.exp(-p["theta"][0]))
                pw = (phi ** np.arange(1, self.H + 1)).astype(F)            # H
                corr = sc[:, None] * pw[None, :]
                if self.res_scale:
                    corr = corr * c["sig"]
                c.update(r_in=r_in, sc=sc, phi=phi, pw=pw)
                return ((y + corr), c) if cache else (y + corr)
            if self.res_hidden > 0:
                h1 = r_in @ p["A1"].T + p["a1"]
                a = np.maximum(h1, 0)
                r = a @ p["A2"].T + p["a2"] + r_in @ p["S"].T + p["s"]
                c.update(h1=h1, a=a)
            else:
                r = r_in @ p["E"].T
            corr = r @ p["D"].T
            if self.res_scale:
                corr = corr * c["sig"]
            y = y + corr
            c.update(r_in=r_in, r=r)
        return (y, c) if cache else y

    def backward(self, dy, c):
        p, L, K = self.p, self.L, self.K
        N = dy.shape[0]
        g = {}
        dys = dy.reshape(N, self.m, self.w).transpose(0, 2, 1)         # N, w, m
        g["lin"] = np.einsum("nwm,nwk->mk", dys, c["zs"], optimize=True).astype(F)
        dzs = dys @ p["lin"]                                            # N, w, n
        dz = dzs.transpose(0, 2, 1).reshape(N, L)
        xp = c["xp"]
        g["conv"] = np.array([np.vdot(dz, xp[:, j:j + L]) for j in range(K)], dtype=F)
        if self.use_residual and self.res_mode == "decay":
            dyb = dy * c["sig"] if self.res_scale else dy
            pw, phi, sc = c["pw"], c["phi"], c["sc"]
            dsc = dyb @ pw                                                  # N
            g["e"] = c["r_in"].T @ dsc
            hh = np.arange(1, self.H + 1)
            dphi = float(np.sum((dyb * sc[:, None]) * (hh * phi ** (hh - 1))[None, :]))
            g["theta"] = np.array([dphi * phi * (1 - phi)])
        elif self.use_residual:
            dyb = dy * c["sig"] if self.res_scale else dy
            g["D"] = (dyb.T @ c["r"]).astype(F)
            dr = dyb @ p["D"]                                           # N, rank
            if self.res_hidden > 0:
                g["A2"] = dr.T @ c["a"]; g["a2"] = dr.sum(0)
                g["S"] = dr.T @ c["r_in"]; g["s"] = dr.sum(0)
                da = dr @ p["A2"]
                dh1 = da * (c["h1"] > 0)
                g["A1"] = dh1.T @ c["r_in"]; g["a1"] = dh1.sum(0)
            else:
                g["E"] = dr.T @ c["r_in"]
        return {k: v.astype(F) for k, v in g.items()}


def predict(model, x):
    """x: (B, L, C) -> (B, H, C)"""
    B, L, C = x.shape
    mean = x.mean(1, keepdims=True)
    xc = (x - mean).transpose(0, 2, 1).reshape(B * C, L)
    y = model.forward(xc)
    return y.reshape(B, C, model.H).transpose(0, 2, 1) + mean


def loss_and_grad(model, x, y):
    B, L, C = x.shape
    mean = x.mean(1, keepdims=True)
    xc = (x - mean).transpose(0, 2, 1).reshape(B * C, L)
    yh, cache = model.forward(xc, cache=True)
    tgt = (y - mean).transpose(0, 2, 1).reshape(B * C, model.H)
    diff = yh - tgt
    loss = float(np.mean(diff * diff))
    dy = (2.0 / diff.size) * diff
    return loss, model.backward(dy.astype(F), cache)


def eval_loader(model, win, bs, shuffle, drop_last, rng=None):
    idx = np.arange(win.n)
    if shuffle:
        idx = rng.permutation(win.n)
    nb = win.n // bs if drop_last else int(np.ceil(win.n / bs))
    se = ae = cnt = 0.0
    losses = []
    ch_se = 0.0
    for b in range(nb):
        bi = idx[b * bs:(b + 1) * bs]
        x, y = win.batch(bi)
        d = predict(model, x) - y
        se += float(np.sum(d.astype(np.float64) ** 2)); ae += float(np.sum(np.abs(d.astype(np.float64)))); cnt += d.size
        losses.append(float(np.mean(d * d)))
        ch_se = ch_se + np.sum(d.astype(np.float64) ** 2, axis=(0, 1))
    eval_loader.last_channel_mse = (ch_se / (cnt / d.shape[2])).tolist()
    return se / cnt, ae / cnt, float(np.mean(losses)), nb * bs if drop_last else win.n


def train_loop(a, model, W, rng, frozen=()):
    bkeys = [k for k in model.p if k in BRANCH]
    opt = Adam(model.p, a.learning_rate / 25.0, mult={k: a.res_lr_mult for k in bkeys},
               wd={k: a.res_wd for k in bkeys}, frozen=frozen)
    best, best_p, bad, ep_times, epochs_run = None, None, 0, [], 0
    for ep in range(a.train_epochs):
        t0 = time.time()
        idx = rng.permutation(W[0].n)
        for b in range(W[0].n // a.batch_size):  # drop_last=True
            x, y = W[0].batch(idx[b * a.batch_size:(b + 1) * a.batch_size])
            _, g = loss_and_grad(model, x, y)
            opt.step(g)
        ep_times.append(time.time() - t0)
        epochs_run = ep + 1
        vloss = eval_loader(model, W[1], a.batch_size, True, True, rng)[2]
        if best is None or vloss < best:
            best, bad = vloss, 0
            best_p = {k: v.copy() for k, v in model.p.items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
        e = ep + 1  # adjust_learning_rate(..., epoch + 1) with lradj type3
        opt.lr = a.learning_rate if e < 3 else a.learning_rate * (0.8 ** (e - 3))
    model.p.update(best_p)
    return best, epochs_run, ep_times


def run(a):
    rng = np.random.default_rng(a.seed)
    tr, va, te = load_splits(a.data, a.root, a.seq_len)
    W = [Windows(s, a.seq_len, a.pred_len) for s in (tr, va, te)]
    model = Model(a.seq_len, a.pred_len, a.period_len, a.use_residual, a.res_len, a.res_rank, a.res_hidden,
                  a.deseason, rng, res_scale=a.res_scale, res_mode=a.res_mode)
    if a.two_stage and a.use_residual:
        # stage 1: plain SparseTSF (branch output is exactly 0 because D starts at 0 and is frozen)
        bkeys = [k for k in model.p if k in BRANCH]
        _, e1, t1 = train_loop(a, model, W, rng, frozen=bkeys)
        # stage 2: freeze SparseTSF, fit only the branch
        best, e2, t2 = train_loop(a, model, W, rng, frozen=("conv", "lin"))
        epochs_run, ep_times = e1 + e2, t1 + t2
    else:
        best, epochs_run, ep_times = train_loop(a, model, W, rng)
    mse_p, mae_p, _, n_p = eval_loader(model, W[2], a.batch_size, False, True)
    mse_f, mae_f, _, n_f = eval_loader(model, W[2], a.batch_size, False, False)
    ch_full = eval_loader.last_channel_mse
    rec = dict(ch_mse_full=ch_full if a.data != "Electricity" else None, data=a.data, pred_len=a.pred_len, model=a.tag or ("SparseTSF_R" if a.use_residual else "SparseTSF"),
               use_residual=a.use_residual, res_len=a.res_len, res_rank=a.res_rank, res_hidden=a.res_hidden,
               deseason=a.deseason, res_scale=a.res_scale, res_wd=a.res_wd, res_lr_mult=a.res_lr_mult,
               two_stage=a.two_stage, res_mode=a.res_mode, seed=a.seed, lr=a.learning_rate, params=model.n_params(),
               mse_paper=mse_p, mae_paper=mae_p, n_paper=n_p, mse_full=mse_f, mae_full=mae_f, n_full=n_f,
               best_val=best, epochs=epochs_run, sec_per_epoch=float(np.mean(ep_times)))
    with open(a.out, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="ETTh1"); ap.add_argument("--root", default="./dataset")
    ap.add_argument("--seq_len", type=int, default=720); ap.add_argument("--pred_len", type=int, default=96)
    ap.add_argument("--period_len", type=int, default=24)
    ap.add_argument("--use_residual", type=int, default=0); ap.add_argument("--res_len", type=int, default=48)
    ap.add_argument("--res_rank", type=int, default=2); ap.add_argument("--res_hidden", type=int, default=0)
    ap.add_argument("--deseason", type=int, default=1)
    ap.add_argument("--res_scale", type=int, default=0); ap.add_argument("--res_wd", type=float, default=0.0)
    ap.add_argument("--res_lr_mult", type=float, default=1.0); ap.add_argument("--two_stage", type=int, default=0)
    ap.add_argument("--res_mode", default="lowrank", choices=["lowrank", "decay"])
    ap.add_argument("--train_epochs", type=int, default=30); ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=256); ap.add_argument("--learning_rate", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=2023); ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="results.jsonl")
    run(ap.parse_args())

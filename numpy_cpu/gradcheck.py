"""Finite-difference check of the hand-written gradients in np_sparsetsf.py.

Run from this folder:  python gradcheck.py
Every line should print a max relative error around 1e-6 or smaller.
"""
import numpy as np
import np_sparsetsf as M

M.F = np.float64
rng = np.random.default_rng(0)
cases = [  # (res_hidden, deseason, res_scale, res_mode)
    (0, 1, 0, "lowrank"), (64, 1, 0, "lowrank"), (0, 0, 0, "lowrank"),
    (0, 1, 1, "lowrank"), (0, 1, 0, "decay"), (0, 1, 1, "decay"),
]
for hid, des, sc, mode in cases:
    m = M.Model(96, 48, 24, 1, 48, 2, hid, des, rng, res_scale=sc, res_mode=mode)
    for k in m.p:
        m.p[k] = m.p[k].astype(np.float64)
    for k in ("D", "e"):  # zero-initialised weights: move them off zero so every path is exercised
        if k in m.p:
            m.p[k] = rng.normal(size=m.p[k].shape) * 0.1
    x = rng.normal(size=(3, 96, 2)); y = rng.normal(size=(3, 48, 2))
    loss, g = M.loss_and_grad(m, x, y)
    worst = 0.0
    for k in m.p:
        flat = m.p[k].reshape(-1)
        for i in rng.choice(flat.size, min(5, flat.size), replace=False):
            old = flat[i]; eps = 1e-6
            flat[i] = old + eps; lp = M.loss_and_grad(m, x, y)[0]
            flat[i] = old - eps; lm = M.loss_and_grad(m, x, y)[0]
            flat[i] = old
            num = (lp - lm) / (2 * eps); ana = g[k].reshape(-1)[i]
            worst = max(worst, abs(num - ana) / (abs(num) + abs(ana) + 1e-12))
    print(f"hidden={hid:<3} deseason={des} res_scale={sc} mode={mode:<8} max rel err {worst:.2e}")

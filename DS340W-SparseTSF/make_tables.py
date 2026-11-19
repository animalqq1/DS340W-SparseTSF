"""DS 340W: turn result.txt into the comparison tables for the paper.

Usage (repo root):  python make_tables.py              # full test set (every test window)
                    python make_tables.py --paper      # original protocol (last incomplete test batch dropped)
Prints Markdown tables (mean +- std over the seeds) and saves them to tables.md.

Table A: SparseTSF vs SparseTSF-R, all horizons, MSE and MAE (all 7 variables)
Table B: every technique at H = 96 and 336, MSE (all 7 variables)
Table C: every technique at H = 96 and 336, MSE on the oil temperature column (OT) only
"""
import re
import sys
from collections import defaultdict

import numpy as np

USE_PAPER = "--paper" in sys.argv
ORDER = ["SparseTSF", "SparseTSF-R", "R-TiDE", "R-Decay", "R-TwoStage", "R-NoDeseason"]

# ---- read result.txt (a setting line followed by one or two metric lines) ----
lines = [l.strip() for l in open("result.txt") if l.strip()]
runs = {}
for i, line in enumerate(lines):
    m = re.match(r"^(ETTh1|ETTh2|Electricity)_(\d+)_([A-Za-z-]+)_.*_(smoke|exp)_\d+_seed(\d+)$", line)
    if not m or m.group(4) == "smoke":
        continue
    vals = {}
    for nxt in lines[i + 1:i + 3]:
        if re.match(r"^(mse|full_mse):", nxt):
            vals.update({k: float(v) for k, v in re.findall(r"(\w+):([-\d.eE+]+|nan)", nxt)})
    data, H, variant, _, seed = m.groups()
    runs[(data, int(H), variant, int(seed))] = vals          # a re-run of the same seed replaces the old one

res = defaultdict(lambda: defaultdict(list))
for (data, H, variant, seed), v in runs.items():
    mse = v.get("mse") if USE_PAPER else v.get("full_mse", np.nan)
    mae = v.get("mae") if USE_PAPER else v.get("full_mae", np.nan)
    for k, x in (("mse", mse), ("mae", mae), ("ot", v.get("ot_mse", np.nan)), ("params", v.get("params", np.nan))):
        res[(data, H, variant)][k].append(x)


def cell(key, k, std=True):
    xs = res.get(key, {}).get(k, [])
    if not xs:
        return "-"
    s = f"{np.mean(xs):.4f}"
    if std and len(xs) > 1:
        s += f" ± {np.std(xs):.4f}"
    return s


out = []
proto = "original protocol (last incomplete test batch dropped)" if USE_PAPER else "full test set"
n_seeds = max((len(d["mse"]) for d in res.values()), default=0)
out.append(f"Test errors on the {proto}; mean ± std over {n_seeds} seed(s).\n")

datasets = [d for d in ("ETTh1", "ETTh2", "Electricity") if any(k[0] == d for k in res)]

# Table A
out.append("**Table A - SparseTSF vs SparseTSF-R (all variables)**\n")
out.append("| Dataset | H | SparseTSF MSE | SparseTSF MAE | SparseTSF-R MSE | SparseTSF-R MAE | Change in MSE |")
out.append("|---|---|---|---|---|---|---|")
for d in datasets:
    for H in (96, 192, 336, 720):
        a, b = (d, H, "SparseTSF"), (d, H, "SparseTSF-R")
        if a not in res and b not in res:
            continue
        ch = "-"
        if a in res and b in res:
            ma, mb = np.mean(res[a]["mse"]), np.mean(res[b]["mse"])
            ch = f"{100 * (mb - ma) / ma:+.1f}%"
        out.append(f"| {d} | {H} | {cell(a, 'mse')} | {cell(a, 'mae', False)} | {cell(b, 'mse')} | "
                   f"{cell(b, 'mae', False)} | {ch} |")

# Tables B and C
cols = [(d, H) for d in ("ETTh1", "ETTh2") for H in (96, 336)]
for title, k in (("Table B - all techniques, MSE (all variables)", "mse"),
                 ("Table C - all techniques, MSE on oil temperature (OT) only, full test set", "ot")):
    out.append(f"\n**{title}**\n")
    out.append("| Model | Params (H=96) | " + " | ".join(f"{d} {H}" for d, H in cols) + " |")
    out.append("|---|---|" + "---|" * len(cols))
    for v in ORDER:
        p = res.get(("ETTh1", 96, v), {}).get("params", [])
        p = f"{int(p[0]):,}" if p and not np.isnan(p[0]) else "-"
        out.append(f"| {v} | {p} | " + " | ".join(cell((d, H, v), k) for d, H in cols) + " |")

text = "\n".join(out)
print(text)
open("tables.md", "w").write(text + "\n")
print("\nsaved tables.md")

"""DS 340W: turn result.txt (PyTorch runs) into the paper's tables.

Usage (repo root):  python make_tables.py              # full test set (every test window), as in the paper
                    python make_tables.py --paper      # original protocol (last incomplete test batch dropped)
Prints Markdown tables (mean over the seeds, ± std in Table III) and saves them to tables.md.

Table III: test MSE on all seven variables, every version, H = 96 ... 720   (bash scripts/SparseTSF_R/run_experiments.sh main)
Table IV : test MAE on all seven variables
Table V  : test MSE on the oil temperature column (OT) only
Table VI : test MSE for different branch sizes, H = 96 and 336           (bash scripts/SparseTSF_R/run_experiments.sh sizes)

The numbers printed in the paper come from the NumPy copy of the model: python numpy_cpu/make_paper_tables.py
"""
import re
import sys
from collections import defaultdict

import numpy as np

USE_PAPER = "--paper" in sys.argv
ORDER = ["SparseTSF", "SparseTSF-R", "R-TiDE", "R-Decay", "R-TwoStage", "R-NoDeseason"]
SIZES = [("SparseTSF (no branch)", "SparseTSF"), ("Rank 1", "R-Rank1"), ("Rank 2, 48 h (proposed)", "SparseTSF-R"),
         ("Rank 4", "R-Rank4"), ("Rank 8", "R-Rank8"), ("Last 24 h", "R-Last24h"), ("Last 96 h", "R-Last96h")]
HORIZONS = (96, 192, 336, 720)

# ---- read result.txt (a setting line followed by one or two metric lines) ----
lines = [l.strip() for l in open("result.txt") if l.strip()]
runs = {}
for i, line in enumerate(lines):
    m = re.match(r"^(ETTh1|ETTh2|Electricity)_(\d+)_([A-Za-z0-9-]+)_.*_(smoke|exp)_\d+_seed(\d+)$", line)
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


def cell(key, k, std=False):
    xs = res.get(key, {}).get(k, [])
    if not xs:
        return "-"
    s = f"{np.mean(xs):.3f}"
    if std and len(xs) > 1:
        sd = np.std(xs, ddof=1)
        s += " ± " + ("<0.001" if sd < 0.0005 else f"{sd:.3f}")
    return s


def params(variant, H=96):
    for d in ("ETTh1", "ETTh2", "Electricity"):
        p = res.get((d, H, variant), {}).get("params", [])
        if p and not np.isnan(p[0]):
            return f"{int(p[0]):,}"
    return "-"


out = []
proto = "original protocol (last incomplete test batch dropped)" if USE_PAPER else "full test set (every test window)"
n_seeds = max((len(d["mse"]) for d in res.values()), default=0)
out.append(f"Test errors on the {proto}; mean over up to {n_seeds} seed(s).\n")
datasets = [d for d in ("ETTh1", "ETTh2", "Electricity") if any(k[0] == d for k in res)]

out.append("**Table II - parameters at H = 96**\n")
out.append("| " + " | ".join(ORDER) + " |")
out.append("|" + "---|" * len(ORDER))
out.append("| " + " | ".join(params(v) for v in ORDER) + " |")

for title, k, std in (("Table III - test MSE on all seven variables (mean ± std)", "mse", True),
                      ("Table IV - test MAE on all seven variables", "mae", False),
                      ("Table V - test MSE on the oil temperature column (OT) only, full test set", "ot", False)):
    out.append(f"\n**{title}**\n")
    out.append("| Dataset | H | " + " | ".join(ORDER) + " |")
    out.append("|---|---|" + "---|" * len(ORDER))
    for d in datasets:
        for H in HORIZONS:
            if not any((d, H, v) in res for v in ORDER):
                continue
            out.append(f"| {d} | {H} | " + " | ".join(cell((d, H, v), k, std) for v in ORDER) + " |")

cols = [(d, H) for d in ("ETTh1", "ETTh2") for H in (96, 336)]
out.append("\n**Table VI - test MSE for different branch sizes**\n")
out.append("| Branch | Params (H=96) | " + " | ".join(f"{d} {H}" for d, H in cols) + " |")
out.append("|---|---|" + "---|" * len(cols))
for label, v in SIZES:
    out.append(f"| {label} | {params(v)} | " + " | ".join(cell((d, H, v), "mse") for d, H in cols) + " |")

text = "\n".join(out)
print(text)
open("tables.md", "w").write(text + "\n")
print("\nsaved tables.md")

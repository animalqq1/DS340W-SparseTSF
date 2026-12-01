"""Rebuild Tables III-VII of the paper from the raw runs in results/paper_runs.jsonl.

Usage (from the repo root or from this folder):
    python numpy_cpu/make_paper_tables.py                       # uses numpy_cpu/results/paper_runs.jsonl
    python numpy_cpu/make_paper_tables.py --runs my_runs.jsonl  # your own runs from run_paper_experiments.sh
Prints the tables as Markdown and saves them to results/paper_tables.md (next to the runs file).

All errors are on the full test set (every test window), mean over the seeds (2023, 2024, 2025).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = ["SparseTSF", "SparseTSF-R", "R-TiDE", "R-Decay", "R-TwoStage", "R-NoDeseason"]
SIZES = [("SparseTSF (no branch)", "SparseTSF"), ("Rank 1", "R-Rank1"), ("Rank 2, 48 h (proposed)", "SparseTSF-R"),
         ("Rank 4", "R-Rank4"), ("Rank 8", "R-Rank8"), ("Last 24 h", "R-Last24h"), ("Last 96 h", "R-Last96h")]
H_ALL = [96, 192, 336, 720]
# Published test MSE (full test set) as listed in Table VII: PatchTST, DLinear and FITS from the SparseTSF paper,
# TiDE from the TiDE paper. Parameter counts at H = 720.
PUBLISHED = {
    "PatchTST": {"ETTh1": [0.385, 0.413, 0.440, 0.456], "ETTh2": [0.274, 0.338, 0.367, 0.391], "params": "6.31M"},
    "DLinear": {"ETTh1": [0.384, 0.443, 0.446, 0.504], "ETTh2": [0.282, 0.350, 0.414, 0.588], "params": "485K"},
    "FITS": {"ETTh1": [0.382, 0.417, 0.436, 0.433], "ETTh2": [0.272, 0.333, 0.355, 0.378], "params": "10.5K"},
    "TiDE": {"ETTh1": [0.375, 0.412, 0.435, 0.454], "ETTh2": [0.270, 0.332, 0.360, 0.419], "params": "–"},
}


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "results", "paper_runs.jsonl"))
    a = ap.parse_args()
    runs = pd.read_json(a.runs, lines=True)
    runs["ot"] = runs["ch_mse_full"].map(lambda v: v[-1])  # the oil temperature (OT) is the last ETT column
    g = runs.groupby(["data", "pred_len", "model"])
    agg = g.agg(n=("seed", "nunique"), mse=("mse_full", "mean"), mse_sd=("mse_full", "std"), mae=("mae_full", "mean"),
                ot=("ot", "mean"), params=("params", "first"))

    def v(d, h, m, k):
        return agg.loc[(d, h, m), k] if (d, h, m) in agg.index else np.nan

    def f3(x):
        return "-" if np.isnan(x) else f"{x:.3f}"

    def pm(d, h, m):
        mu, sd = v(d, h, m, "mse"), v(d, h, m, "mse_sd")
        if np.isnan(mu):
            return "-"
        return f"{mu:.3f} ± " + ("<0.001" if sd < 0.0005 else f"{sd:.3f}")

    blocks = [f"Runs: {len(runs)} from `{os.path.relpath(a.runs)}`; seeds per cell: "
              f"{int(agg['n'].min())}-{int(agg['n'].max())}. Full test set, mean over seeds.\n"]
    head = ["Dataset", "H"] + MAIN
    for title, fn in (("Table III - test MSE on all seven variables (mean ± std over 3 seeds)", pm),
                      ("Table IV - test MAE on all seven variables (mean over 3 seeds)",
                       lambda d, h, m: f3(v(d, h, m, "mae"))),
                      ("Table V - test MSE on the oil temperature column (OT) only (mean over 3 seeds)",
                       lambda d, h, m: f3(v(d, h, m, "ot")))):
        rows = [[d if i == 0 else "", h] + [fn(d, h, m) for m in MAIN]
                for d in ("ETTh1", "ETTh2") for i, h in enumerate(H_ALL)]
        blocks.append(f"**{title}**\n\n" + table(head, rows))

    rows = [["Parameters (H = 96)", ""] + [f"{int(v('ETTh1', 96, m, 'params')):,}" for m in MAIN]]
    blocks.append("**Table II - parameter count of each version at H = 96**\n\n" + table(["", ""] + MAIN, rows))

    cols = [("ETTh1", 96), ("ETTh1", 336), ("ETTh2", 96), ("ETTh2", 336)]
    rows = [[label, f"{int(v('ETTh1', 96, m, 'params')):,}"] + [f3(v(d, h, m, "mse")) for d, h in cols]
            for label, m in SIZES]
    blocks.append("**Table VI - test MSE for different branch sizes**\n\n"
                  + table(["Branch", "Params"] + [f"{d} {h}" for d, h in cols], rows))

    ours = ["SparseTSF", "SparseTSF-R", "R-TwoStage"]
    names = list(PUBLISHED) + [m + "*" for m in ours]
    rows = []
    for d in ("ETTh1", "ETTh2"):
        for i, h in enumerate(H_ALL):
            vals = [PUBLISHED[p][d][i] for p in PUBLISHED] + [round(v(d, h, m, "mse"), 3) for m in ours]
            best = min(vals)
            rows.append([d if i == 0 else "", h] + [f"**{x:.3f}**" if x == best else f"{x:.3f}" for x in vals])
    rows.append(["Params", 720] + [PUBLISHED[p]["params"] for p in PUBLISHED]
                + [f"{int(v('ETTh1', 720, m, 'params')):,}" for m in ours])
    blocks.append("**Table VII - comparison with published results (test MSE, bold = best in the row)**\n\n"
                  + table(["Data", "H"] + names, rows)
                  + "\n\n\\* this work (mean of 3 seeds). PatchTST, DLinear, FITS: SparseTSF paper (every test window); "
                    "TiDE: TiDE paper.")

    text = "\n\n".join(blocks) + "\n"
    print(text)
    out = os.path.join(os.path.dirname(os.path.abspath(a.runs)), "paper_tables.md")
    open(out, "w").write(text)
    print(f"saved {out}")


if __name__ == "__main__":
    main()

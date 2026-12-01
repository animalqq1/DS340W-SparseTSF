"""Quick demo for a brand-new machine: re-train a few models from the paper and check the results.

Usage (from the repo root; needs only Python 3 with numpy and pandas):
    python numpy_cpu/demo.py              # 4 runs, a few minutes on a laptop: SparseTSF and SparseTSF-R, ETTh1 and ETTh2, H = 96
    python numpy_cpu/demo.py --tables     # then also rebuild Tables II-VII of the paper from all 204 runs

What it does:
  1. downloads ETTh1.csv and ETTh2.csv into ./dataset/ if they are not there yet (from github.com/zhouhaoyi/ETDataset)
  2. trains each model from scratch with numpy_cpu/np_sparsetsf.py (same settings as the paper, seed 2023)
  3. prints the new test errors next to the numbers stored in numpy_cpu/results/paper_runs.jsonl for the same run,
     and the paper's 3-seed mean for that cell of Table III / Table V
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "dataset")
URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{}.csv"
RUNS = [("ETTh1", 96, "SparseTSF", ["--use_residual", "0"]),
        ("ETTh1", 96, "SparseTSF-R", ["--use_residual", "1"]),
        ("ETTh2", 96, "SparseTSF", ["--use_residual", "0"]),
        ("ETTh2", 96, "SparseTSF-R", ["--use_residual", "1"])]
SEED = 2023


def get_data():
    os.makedirs(DATA, exist_ok=True)
    for name in ("ETTh1", "ETTh2"):
        path = os.path.join(DATA, name + ".csv")
        if os.path.exists(path):
            print(f"  {name}.csv already in ./dataset/")
            continue
        print(f"  downloading {name}.csv from {URL.format(name)}")
        try:
            urllib.request.urlretrieve(URL.format(name), path)
        except Exception as e:  # e.g. no internet or missing SSL certificates
            if os.path.exists(path):
                os.remove(path)
            sys.exit(f"\nCould not download {name}.csv ({e}).\nOpen the link above in a browser, save the file as "
                     f"dataset/{name}.csv in the repo folder, and run this script again.")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", action="store_true", help="also rebuild Tables II-VII from all 204 paper runs")
    a = ap.parse_args()

    print("Step 1: datasets")
    get_data()

    out = os.path.join(HERE, "results", "demo_runs.jsonl")
    if os.path.exists(out):
        os.remove(out)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    print(f"Step 2: train {len(RUNS)} models from scratch (seed {SEED}, same settings as the paper)")
    for data, H, tag, flags in RUNS:
        lr = "0.02" if data == "ETTh1" else "0.03"
        cmd = [sys.executable, os.path.join(HERE, "np_sparsetsf.py"), "--root", DATA, "--data", data,
               "--pred_len", str(H), "--seed", str(SEED), "--learning_rate", lr, "--train_epochs", "30",
               "--patience", "5", "--batch_size", "256", *flags, "--tag", tag, "--out", out]
        t = time.time()
        print(f"  training {tag:12s} on {data}, H = {H} ...", end=" ", flush=True)
        subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
        print(f"done in {time.time() - t:.0f} s")
    print()

    new = [json.loads(l) for l in open(out)]
    paper = [json.loads(l) for l in open(os.path.join(HERE, "results", "paper_runs.jsonl"))]

    def stored(r):
        return next(p for p in paper if (p["data"], p["pred_len"], p["model"], p["seed"]) ==
                    (r["data"], r["pred_len"], r["model"], r["seed"]))

    def mean(r, k):
        xs = [p[k] for p in paper if (p["data"], p["pred_len"], p["model"]) == (r["data"], r["pred_len"], r["model"])]
        return sum(xs) / len(xs)

    print("Step 3: compare with the paper (test set = the unseen last 4 months; MSE on standardized data)")
    head = (f"{'data':6} {'H':>4} {'model':12} {'params':>6} | {'MSE now':>8} {'stored':>8} | "
            f"{'OT MSE now':>10} {'stored':>8} | {'paper Table III':>15} {'Table V':>8}")
    print(head)
    print("-" * len(head))
    ok = True
    for r in new:
        p = stored(r)
        same = abs(r["mse_full"] - p["mse_full"]) < 5e-4 and abs(r["ch_mse_full"][-1] - p["ch_mse_full"][-1]) < 5e-4
        ok &= same
        print(f"{r['data']:6} {r['pred_len']:>4} {r['model']:12} {r['params']:>6} | {r['mse_full']:8.4f} "
              f"{p['mse_full']:8.4f} | {r['ch_mse_full'][-1]:10.4f} {p['ch_mse_full'][-1]:8.4f} | "
              f"{mean(r, 'mse_full'):15.3f} {sum(q['ch_mse_full'][-1] for q in paper if (q['data'], q['pred_len'], q['model']) == (r['data'], r['pred_len'], r['model'])) / 3:8.3f}"
              f"   {'same' if same else 'differs'}")
    print()
    for data in ("ETTh1", "ETTh2"):
        b = next(r for r in new if r["data"] == data and r["model"] == "SparseTSF")
        s = next(r for r in new if r["data"] == data and r["model"] == "SparseTSF-R")
        print(f"  {data}: SparseTSF-R vs SparseTSF on this seed: all 7 variables "
              f"{100 * (s['mse_full'] / b['mse_full'] - 1):+.1f}%, oil temperature "
              f"{100 * (s['ch_mse_full'][-1] / b['ch_mse_full'][-1] - 1):+.1f}%")
    print()
    print("All runs match the stored paper runs." if ok else
          "Some runs differ from the stored ones by more than 0.0005 (a different CPU or NumPy build can change "
          "the last digits).")
    print("'stored' = the same run (same seed) in numpy_cpu/results/paper_runs.jsonl; "
          "'paper Table III / V' = mean of the 3 seeds printed in the paper.")

    if a.tables:
        print("\nStep 4: rebuild Tables II-VII from all 204 runs behind the paper\n")
        subprocess.run([sys.executable, os.path.join(HERE, "make_paper_tables.py")], check=True)


if __name__ == "__main__":
    main()

"""DS 340W: divide each dataset into three separate datasets (train / validation / unseen test).

Usage (repo root):  python split_dataset.py                 # every dataset found in ./dataset
                    python split_dataset.py --data ETTh1
Writes  dataset/splits/<name>_train.csv, <name>_val.csv, <name>_test_unseen.csv  and prints a summary.

The split is in time order (no shuffling), so the model never trains on hours that come after the hours it
is tested on. The borders are exactly the ones used by data_provider/data_loader.py:
  ETTh1 / ETTh2 : 12 / 4 / 4 months  = 60% / 20% / 20%  (the standard ETT benchmark split; the last ~4 months
                  of the file are not part of the benchmark and are not used)
  Electricity   : 70% / 10% / 20%
Using the standard splits keeps the results comparable with the numbers published in the SparseTSF paper.

Roles of the three datasets (course names in brackets):
  train       [Training]             : the model learns from it
  val         [Test]                 : checked after every epoch to decide when to stop training; used while developing
  test_unseen [Validation (unseen)]  : never touched during training or debugging; scored once at the very end
"""
import argparse
import os

import pandas as pd

FILES = {"ETTh1": "ETTh1.csv", "ETTh2": "ETTh2.csv", "Electricity": "electricity.csv"}


def borders(name, n_rows):
    if name.startswith("ETTh"):
        month = 30 * 24
        return [(0, 12 * month), (12 * month, 16 * month), (16 * month, 20 * month)]
    n_train, n_test = int(n_rows * 0.7), int(n_rows * 0.2)  # same arithmetic as Dataset_Custom
    n_val = n_rows - n_train - n_test
    return [(0, n_train), (n_train, n_train + n_val), (n_rows - n_test, n_rows)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=list(FILES), nargs="*", default=None)
    ap.add_argument("--root", default="./dataset")
    a = ap.parse_args()
    names = a.data or [n for n, f in FILES.items() if os.path.exists(os.path.join(a.root, f))]
    out_dir = os.path.join(a.root, "splits")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for name in names:
        df = pd.read_csv(os.path.join(a.root, FILES[name]))
        parts = borders(name, len(df))
        used = parts[-1][1] - parts[0][0]
        for (start, end), split, course in zip(parts, ("train", "val", "test_unseen"),
                                               ("Training", "Test", "Validation (unseen)")):
            part = df.iloc[start:end]
            part.to_csv(os.path.join(out_dir, f"{name}_{split}.csv"), index=False)
            rows.append([name, split, course, len(part), f"{100 * len(part) / used:.0f}%",
                         str(part["date"].iloc[0]), str(part["date"].iloc[-1])])
        if used < len(df):
            rows.append([name, "(not used)", "-", len(df) - used, "-", str(df["date"].iloc[used]), str(df["date"].iloc[-1])])
    table = pd.DataFrame(rows, columns=["dataset", "split", "course name", "rows (hours)", "share", "first hour", "last hour"])
    print(table.to_string(index=False))
    print(f"\nsaved the splits in {out_dir}/")
    print("Note: the validation and test windows also look back 720 hours into the split before them, but only as "
          "model input; every hour that is predicted and scored belongs to its own split.")


if __name__ == "__main__":
    main()

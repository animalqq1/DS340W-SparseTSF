# NumPy copy of the model (used for the paper's results)

Every number in Tables III–VII of the paper was produced with this folder. It is a plain NumPy copy of
SparseTSF and SparseTSF-R (forward pass and hand-written gradients), so the multi-seed experiments could run on
a CPU machine without PyTorch. The PyTorch model in `models/SparseTSF_R.py` is the same model for GPU and Colab
runs (`scripts/SparseTSF_R/run_experiments.sh`).

The copy follows the PyTorch training setup of SparseTSF (commit f5cb175) exactly:

* input 720 hours, period 24, every one of the 7 ETT variables forecast separately with shared weights (`features=M`)
* Adam, MSE loss, batch size 256, at most 30 epochs, early stopping after 5 epochs without improvement on the
  validation loss
* learning rate 0.02 (ETTh1) and 0.03 (ETTh2), `lradj=type3`
* the side effects of the `OneCycleLR` object that `exp_main.py` creates but never steps: Adam's beta1 is 0.95
  and the first epoch runs at lr/25
* the ETT split in time order: training 12 months, validation 4 months, unseen test 4 months, with a
  StandardScaler fitted on the training months only

**Check against PyTorch.** For SparseTSF on ETTh1 at H = 96 (seed 2023), this copy gives a test MSE of 0.3530
with the original test loader, against 0.3539 from the PyTorch code run in Colab. On the full test set it gives
0.361 (mean of 3 seeds: 0.362), the same as the corrected number published by the SparseTSF authors (0.362).

## Files

| File | What it is |
|---|---|
| `demo.py` | quick check for a new machine: re-trains 4 models from the paper (about 3 minutes) and compares them with the stored runs; `--tables` also rebuilds Tables II–VII |
| `np_sparsetsf.py` | SparseTSF, SparseTSF-R and every version in the paper; training loop and evaluation |
| `gradcheck.py` | finite-difference check of all hand-written gradients (each line should print an error around 1e-6 or smaller) |
| `run_paper_experiments.sh` | runs every experiment in the paper (`main` = Tables III–V and VII, `sizes` = Table VI) |
| `make_paper_tables.py` | rebuilds Tables II–VII from a results file |
| `results/paper_runs.jsonl` | the 204 runs used in the paper (one JSON line per run) |
| `results/paper_tables.md` | Tables II–VII as made by `make_paper_tables.py` from those runs |

## Running

```bash
pip install numpy pandas
# from the repo root, with ETTh1.csv and ETTh2.csv in ./dataset/
python numpy_cpu/gradcheck.py                         # run from anywhere; checks the gradients
python numpy_cpu/make_paper_tables.py                 # rebuild the paper's tables from results/paper_runs.jsonl
bash numpy_cpu/run_paper_experiments.sh main          # re-run Tables III-V (144 runs; JOBS=4 runs 4 at a time)
bash numpy_cpu/run_paper_experiments.sh sizes         # re-run Table VI (60 runs)
python numpy_cpu/make_paper_tables.py --runs numpy_cpu/results/my_runs.jsonl
```

One ETTh run takes about 30 seconds (H = 96) to a few minutes (H = 720) on one CPU core. Re-running a setting
with the same seed gives the same numbers as `results/paper_runs.jsonl`.

## Flags

| Flag | Meaning | Version in the paper |
|---|---|---|
| `--use_residual 0` | plain SparseTSF | SparseTSF |
| `--use_residual 1` | add Branch 2 (last 48 h minus the typical day, 48 → 2 → H) | SparseTSF-R |
| `--res_hidden 64` | summary is a TiDE residual block with 64 hidden units | R-TiDE |
| `--res_mode decay` | one deviation score that fades over the horizon: `corr_h = (e · r) · φ^h` | R-Decay |
| `--two_stage 1` | train SparseTSF first, freeze it, then train only the branch | R-TwoStage |
| `--deseason 0` | skip the typical-day step | R-NoDeseason |
| `--res_rank` (default 2) | number of summary values | Table VI |
| `--res_len` (default 48) | number of recent hours the branch sees | Table VI |
| `--res_scale`, `--res_wd`, `--res_lr_mult` | extra options tried during development; off by default | not used |

Each run writes the test MSE and MAE on every test window (`mse_full`, `mae_full`, used in the paper), the same
errors with the original loader that drops the last incomplete batch (`mse_paper`, `mae_paper`), the MSE of each
of the 7 variables (`ch_mse_full`; the last one is the oil temperature, OT), the best validation loss, the
parameter count and the time per epoch.

# Tiny Models, Long Forecasts: SparseTSF-R

**DS 340W project, Andrew Sim.** Code for the paper *Tiny Models, Long Forecasts: Extending SparseTSF to Forecast
Oil Temperature and Electricity Load*.

This repository is a fork of [SparseTSF](https://github.com/lss-1138/SparseTSF). The `sparsetsf-r` branch starts
from the SparseTSF commit used in `notebooks/Reproducing_First_Parent_Paper.ipynb` (commit `f5cb175`) and changes
its **model block**. The original SparseTSF README is kept at the bottom of this page.

**Open in Colab:** [`notebooks/Implementation_SparseTSF_R.ipynb`](https://colab.research.google.com/github/animalqq1/DS340W-SparseTSF/blob/sparsetsf-r/notebooks/Implementation_SparseTSF_R.ipynb)

## The problem

SparseTSF forecasts each hour of the day only from the same hour on the previous 30 days, with fewer than 1,000
parameters. Because of that, it barely reacts when the last few hours move away from the normal daily pattern.
Around May 23, 2017, the ETTh1 oil temperature runs far below its typical day, and SparseTSF keeps predicting a
normal day:

<p align="center"><img src="Figures/SparseTSF_R/fig1_recent_deviation.png" width="560"></p>

## SparseTSF-R

SparseTSF-R keeps SparseTSF unchanged as **Branch 1** and adds a small recent-residual branch, **Branch 2**:

<p align="center"><img src="Figures/SparseTSF_R/fig2_sparsetsf_r.png" width="820"></p>

For every variable separately, Branch 2 works in four steps:

1. **Typical day:** the average of the 30 values in the 720-hour window at each of the 24 hours of the day.
2. **Deviation:** the last 48 hours minus the typical day, which shows how unusual the recent hours are.
3. **Summary:** a linear layer E (2 × 48) turns the 48 deviations into 2 numbers.
4. **Correction:** a linear layer D (H × 2) turns the 2 numbers into one correction for each of the H future hours.

```
forecast = SparseTSF(x) + D · E · (last 48 hours − typical day)
```

D starts at zero, so before training SparseTSF-R gives exactly the SparseTSF forecast. The model has 433
parameters at H = 96 (SparseTSF: 145) and 2,461 at H = 720 (SparseTSF: 925).

## Modified block: what changed in the code

SparseTSF's code has a data block (`data_provider/`), a model block (`models/`), an experiment block
(`exp/exp_main.py`) and shell scripts (`scripts/`). The change is in the **model block**; the other files only get
what is needed to train and test the new model.

| File | Change |
|---|---|
| `models/SparseTSF_R.py` | **new model**: Branch 1 = SparseTSF (same layers as `models/SparseTSF.py`, which is unchanged), Branch 2 = correction. `python -m models.SparseTSF_R` runs a self-test |
| `exp/exp_main.py` | registers the model; two-stage training (`--two_stage 1`); the unseen test set is no longer evaluated during training; test errors are added up batch by batch (no out-of-memory on Electricity) and reported on every test window, with the original loader, and on the oil temperature column alone |
| `run_longExp.py` | new flags for the branch and `--eval_split`; `num_workers` default 0 (avoids the Colab shared-memory crash) |
| `data_provider/data_factory.py` | the test loader keeps its last incomplete batch, so every test window is scored |
| `split_dataset.py` | writes the training / validation / unseen test datasets and prints their sizes and dates |
| `scripts/SparseTSF_R/run_experiments.sh` | every PyTorch run for the paper's tables (`smoke`, `main`, `sizes`, `electricity`) |
| `make_tables.py` | turns `result.txt` into Tables II–VI (`tables.md`) |
| `notebooks/Implementation_SparseTSF_R.ipynb` | Colab notebook that runs everything step by step |
| `numpy_cpu/` | NumPy copy of the model that produced the paper's numbers, with the raw runs (see below) |

## Versions compared (Table II)

| Version | What is different | Flags (with `--model SparseTSF_R`) | Params (H = 96) |
|---|---|---|---|
| SparseTSF | parent model, unchanged | `--model SparseTSF` | 145 |
| **SparseTSF-R** | + recent-residual branch (proposed) | `--use_residual 1` | 433 |
| R-TiDE | the summary is a TiDE residual block (64 hidden units, ReLU, linear skip) | `--use_residual 1 --res_hidden 64` | 3,701 |
| R-Decay | one deviation score that fades as φ^h over the horizon | `--use_residual 1 --res_mode decay` | 194 |
| R-TwoStage | SparseTSF trained first and frozen, then only the branch | `--use_residual 1 --two_stage 1` | 433 |
| R-NoDeseason | no typical-day step (ablation) | `--use_residual 1 --res_deseason 0` | 433 |

`--res_rank` (number of summary values, default 2) and `--res_len` (recent hours, default 48) set the branch size
for Table VI.

## Data split and evaluation

ETTh1 and ETTh2 (7 hourly variables each; the last one, OT, is the oil temperature) are split in time order, with
no shuffling:

| Part | Dates | Hours | Share | Used for |
|---|---|---|---|---|
| Training | Jul 2016 – Jun 25, 2017 | 8,640 | 60% | learning the weights |
| Validation | Jun 26 – Oct 23, 2017 | 2,880 | 20% | early stopping, checked after every epoch |
| Test (unseen) | Oct 24, 2017 – Feb 20, 2018 | 2,880 | 20% | scored once, after each model is fully trained |

The last four months of the files are not part of the standard ETT benchmark and are not used. Electricity uses a
70/10/20 split and is left for future work.

Every model sees L = 720 past hours and forecasts H = 96, 192, 336 or 720 hours, with the settings of the
SparseTSF scripts: Adam, MSE loss, batch size 256, learning rate 0.02 (ETTh1) and 0.03 (ETTh2), at most 30 epochs,
early stopping after 5 epochs without improvement. Errors are MSE and MAE on standardized data, on **every** test
window (the original code skipped the last incomplete test batch, 225 of 2,785 windows at H = 96), as the mean of
three seeds (2023, 2024, 2025).

## Results

All numbers below are from the paper. [`numpy_cpu/results/paper_tables.md`](numpy_cpu/results/paper_tables.md)
has every table with standard deviations, the MAE (Table IV) and the branch sizes (Table VI).

**Test MSE on all seven variables (Table III, mean of 3 seeds; bold = best in the row)**

| Data | H | SparseTSF | SparseTSF-R | R-TiDE | R-Decay | R-TwoStage | R-NoDeseason |
|---|---|---|---|---|---|---|---|
| ETTh1 | 96 | 0.362 | 0.367 | 0.367 | 0.361 | **0.359** | 0.367 |
| | 192 | 0.402 | 0.407 | 0.407 | **0.398** | 0.400 | 0.407 |
| | 336 | 0.431 | 0.444 | 0.438 | 0.433 | **0.430** | 0.445 |
| | 720 | 0.425 | 0.432 | 0.451 | 0.430 | **0.424** | 0.431 |
| ETTh2 | 96 | 0.285 | **0.267** | 0.274 | 0.268 | 0.270 | 0.269 |
| | 192 | 0.339 | **0.331** | 0.338 | 0.333 | 0.333 | 0.332 |
| | 336 | 0.361 | 0.359 | 0.367 | **0.356** | 0.359 | 0.359 |
| | 720 | 0.380 | 0.384 | 0.399 | 0.379 | **0.378** | 0.382 |

R-TwoStage is better than SparseTSF in all 8 settings (by 0.1% to 5.1%). The plain SparseTSF-R is best on ETTh2 at
H = 96 (−6.5%) but 1.4% to 3.1% worse than SparseTSF on ETTh1.

**Test MSE on the oil temperature column only (Table V, mean of 3 seeds)**

| Data | H | SparseTSF | SparseTSF-R | R-TiDE | R-Decay | R-TwoStage | R-NoDeseason |
|---|---|---|---|---|---|---|---|
| ETTh1 | 96 | 0.057 | 0.053 | **0.052** | 0.053 | 0.053 | 0.053 |
| | 192 | 0.071 | 0.068 | **0.066** | 0.069 | 0.068 | 0.068 |
| | 336 | 0.083 | 0.081 | **0.073** | 0.082 | 0.082 | 0.081 |
| | 720 | 0.106 | 0.106 | **0.075** | 0.109 | 0.105 | 0.105 |
| ETTh2 | 96 | 0.133 | **0.125** | 0.126 | **0.125** | 0.127 | 0.126 |
| | 192 | 0.164 | **0.160** | 0.161 | 0.161 | 0.162 | 0.161 |
| | 336 | 0.194 | 0.193 | **0.180** | 0.193 | 0.194 | 0.194 |
| | 720 | 0.276 | 0.275 | **0.211** | 0.277 | 0.274 | 0.274 |

For oil temperature, SparseTSF-R and R-TwoStage are better than SparseTSF in all 8 settings. R-TiDE helps most at
long horizons: −29.1% on ETTh1 and −23.7% on ETTh2 at H = 720.

<p align="center"><img src="Figures/SparseTSF_R/fig4_ot_change.png" width="520"></p>

**Why ETTh1 is harder.** On ETTh1, SparseTSF-R has a 2.0–6.5% lower validation loss than SparseTSF at every
horizon but a higher test error. The validation months are summer and early fall; the test months are late fall
and winter. The branch likely learns summer patterns that do not carry over to winter, and early stopping cannot
see this because it only looks at the validation months.

<p align="center"><img src="Figures/SparseTSF_R/fig5_val_vs_test.png" width="520"></p>

**Compared with published models (Table VII, test MSE)**

| Data | H | PatchTST | DLinear | FITS | TiDE | SparseTSF* | SparseTSF-R* | R-TwoStage* |
|---|---|---|---|---|---|---|---|---|
| ETTh1 | 96 | 0.385 | 0.384 | 0.382 | 0.375 | 0.362 | 0.367 | **0.359** |
| | 192 | 0.413 | 0.443 | 0.417 | 0.412 | 0.402 | 0.407 | **0.400** |
| | 336 | 0.440 | 0.446 | 0.436 | 0.435 | 0.431 | 0.444 | **0.430** |
| | 720 | 0.456 | 0.504 | 0.433 | 0.454 | 0.425 | 0.432 | **0.424** |
| ETTh2 | 96 | 0.274 | 0.282 | 0.272 | 0.270 | 0.285 | **0.267** | 0.270 |
| | 192 | 0.338 | 0.350 | 0.333 | 0.332 | 0.339 | **0.331** | 0.333 |
| | 336 | 0.367 | 0.414 | **0.355** | 0.360 | 0.361 | 0.359 | 0.359 |
| | 720 | 0.391 | 0.588 | **0.378** | 0.419 | 0.380 | 0.384 | **0.378** |
| Params | 720 | 6.31M | 485K | 10.5K | – | 925 | 2,461 | 2,461 |

\* This work, mean of 3 seeds. PatchTST, DLinear and FITS: the numbers reported in the SparseTSF paper after its
authors also scored every test window. TiDE: the TiDE paper.

## How the results were produced

The paper's numbers come from [`numpy_cpu/`](numpy_cpu/README.md), a NumPy copy of the same model (forward pass
and hand-written gradients) that follows the PyTorch training setup step by step. It was used so the 204 runs
(6 versions × 2 datasets × 4 horizons × 3 seeds, plus the branch sizes) could run on a CPU. Before the
experiments it was checked against the PyTorch SparseTSF run in Colab: ETTh1, H = 96, test MSE 0.3530 vs 0.3539.
The raw runs are in `numpy_cpu/results/paper_runs.jsonl`.

## How to run

**Full code demo (Colab, about 8 minutes, no install).** [`notebooks/Full_Code_SparseTSF_R.ipynb`](https://colab.research.google.com/github/animalqq1/DS340W-SparseTSF/blob/sparsetsf-r/notebooks/Full_Code_SparseTSF_R.ipynb)
has all of the code written out cell by cell: the data split, SparseTSF (Branch 1), the new correction branch
(Branch 2), the hand-written gradients with a gradient check, Adam, early stopping, two-stage training and the
evaluation. *Runtime → Run all* trains SparseTSF and SparseTSF-R from scratch on ETTh1 and ETTh2 (H = 96, 3 seeds)
and builds the results tables (MSE ± std, MAE, oil temperature MSE, change vs. SparseTSF) from those runs. Other
versions and horizons can be switched on in section 7.

**Quick demo (any computer with Python 3, about 3 minutes).** Re-trains SparseTSF and SparseTSF-R on ETTh1 and
ETTh2 (H = 96, seed 2023), checks the test errors against the paper, and rebuilds the paper's tables:

```bash
git clone https://github.com/animalqq1/DS340W-SparseTSF.git && cd DS340W-SparseTSF && git checkout sparsetsf-r
pip install numpy pandas
python numpy_cpu/demo.py --tables          # downloads ETTh1/ETTh2 into ./dataset/ if they are missing
```

**PyTorch (Colab, GPU).** Open the notebook above, or:

```bash
git clone https://github.com/animalqq1/DS340W-SparseTSF.git && cd DS340W-SparseTSF && git checkout sparsetsf-r
pip install "numpy<2" -r requirements.txt
# put ETTh1.csv and ETTh2.csv in ./dataset/
python split_dataset.py                                  # training / validation / unseen test
python -m models.SparseTSF_R                             # self-test of the new model
bash scripts/SparseTSF_R/run_experiments.sh smoke        # 1 epoch of every version
bash scripts/SparseTSF_R/run_experiments.sh main         # Tables III-V
bash scripts/SparseTSF_R/run_experiments.sh sizes        # Table VI
python make_tables.py                                    # writes tables.md
```

**NumPy (CPU, the paper's numbers).**

```bash
pip install numpy pandas
python numpy_cpu/make_paper_tables.py                    # rebuild Tables II-VII from the 204 runs
bash numpy_cpu/run_paper_experiments.sh all              # or re-run them (JOBS=4 runs 4 at a time)
```

## Limitations and future work

* The results come from 3 seeds, 2 datasets and the NumPy copy of the model.
* R-Decay and R-TwoStage were extended to all horizons after seeing their results at H = 96 and 336, so the test
  set was not fully unseen for them.
* Electricity was not tested because it is slow to train; it is future work, together with training on the oil
  temperature alone (so the branch does not share its weights with the load variables) and combining two-stage
  training with the TiDE and decay versions.

## Papers this project builds on

* S. Lin et al., *SparseTSF: Modeling Long-term Time Series Forecasting with 1k Parameters*, ICML 2024
  ([paper](https://arxiv.org/abs/2405.00946), [code](https://github.com/lss-1138/SparseTSF)): the parent model, Branch 1.
* A. Das et al., *Long-term Forecasting with TiDE: Time-series Dense Encoder*, Google Research
  ([paper](https://arxiv.org/abs/2304.08424)): the prediction-plus-correction idea and the residual block of R-TiDE.
* *A new deep learning architecture with inductive bias balance for transformer oil temperature forecasting*
  (SRCNet), Journal of Big Data: oil temperature as the target; a regular part plus leftovers.

---

# Original SparseTSF README


Welcome to the official repository of the SparseTSF paper: "[SparseTSF: Modeling Long-term Time Series Forecasting with *1k* Parameters](https://arxiv.org/pdf/2405.00946)"

## Updates
🚩 **News** (2024.06) SparseTSF paper has been selected for an **_Oral_ presentation at ICML 2024**.

🚩 **News** (2024.05) SparseTSF has been accepted as a paper at **_ICML 2024_**, receiving an **average rating of 7 with confidence of 4.5**.

## Introduction
SparseTSF is a novel, extremely lightweight model for Long-term Time Series Forecasting (LTSF).
At the heart of SparseTSF lies the **Cross-Period Sparse Forecasting** technique, which simplifies the forecasting task by decoupling the periodicity and trend in time series data.

Technically, it first downsamples the original sequences with constant periodicity into subsequences, then performs predictions on each downsampled subsequence, simplifying the original time series forecasting task into a cross-period trend prediction task. 

![image](Figures/Figure2.png)

Intuitively, SparseTSF can be perceived as a sparsely connected linear layer performing sliding prediction across periods

![image](Figures/Figure5.png)

This approach yields two benefits: (i) effective decoupling of data periodicity and trend, enabling the model to stably identify and extract periodic features while focusing on predicting trend changes, and (ii) extreme compression of the model's parameter size, significantly reducing the demand for computational resources.

![img.png](Figures/Table2.png)

SparseTSF achieves near state-of-the-art prediction performance with less than **_1k_** trainable parameters, which makes it **_1 ~ 4_** orders of magnitude smaller than its counterparts.

![img.png](Figures/Table3.png)

Additionally, SparseTSF showcases remarkable generalization capabilities (cross-domain), making it well-suited for scenarios with limited computational resources, small samples, or low-quality data.

![img.png](Figures/Table7.png)

## Getting Started

### Environment Requirements

To get started, ensure you have Conda installed on your system and follow these steps to set up the environment:

```
conda create -n SparseTSF python=3.8
conda activate SparseTSF
pip install -r requirements.txt
```

### Data Preparation

All the datasets needed for SparseTSF can be obtained from the [Google Drive](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy) provided in Autoformer. 
Create a separate folder named ```./dataset``` and place all the CSV files in this directory.
**Note**: Place the CSV files directly into this directory, such as "./dataset/ETTh1.csv"

### Training Example

You can easily reproduce the results from the paper by running the provided script command. For instance, to reproduce the main results, execute the following command:

```
sh run_all.sh
```

Similarly, you can specify separate scripts to run independent tasks, such as obtaining results on etth1:

```
sh scripts/SparseTSF/etth1.sh
```

## Usage on Your Data

SparseTSF relies on the inherent periodicity in the data. If you intend to use SparseTSF on your data, please first ascertain **whether your data exhibits periodicity**, which can be determined through ACF analysis. 

We provide an example in the [ACF_ETTh1.ipynb](https://github.com/lss-1138/SparseTSF/blob/main/ACF_ETTh1.ipynb) notebook to determine the primary period of the ETTh1 dataset. You can utilize it to ascertain the periodicity of your dataset and set the `period_len` parameter accordingly.

It is important to note a special case where the dataset's period is excessively large. For instance, in ETTm1, due to dense sampling, its period is 144. Resampling with too large a period results in very short subsequences with sparse connections, leading to underutilization of information. In such cases, setting `period_len` to [2-6], i.e., adopting a denser sparse strategy, can be beneficial. For more details, refer to the discussion in Appendix C.2.
## Further Reading

The objective of this work is to explore an **ultra-lightweight** yet sufficiently powerful method to be applicable in edge scenarios with limited resources and small datasets for transfer learning and generalization. 

If you seek higher predictive performance, we recommend our alternative work, **[SegRNN](https://github.com/lss-1138/SegRNN)**, which is an innovative RNN-based model specifically designed for LTSF. By integrating Segment-wise Iterations and Parallel Multi-step Forecasting (PMF) strategies, SegRNN achieves state-of-the-art results with just a single layer of GRU, making it extremely lightweight and efficient.

## Citation
If you find this repo useful, please cite our paper.
```
@article{lin2024sparsetsf,
  title={SparseTSF: Modeling Long-term Time Series Forecasting with 1k Parameters},
  author={Lin, Shengsheng and Lin, Weiwei and Wu, Wentai and Chen, Haojun and Yang, Junjie},
  journal={arXiv preprint arXiv:2405.00946},
  year={2024}
}
```


## Contact
If you have any questions or suggestions, feel free to contact:
- Shengsheng Lin ([linss2000@foxmail.com]())
- Weiwei Lin ([linww@scut.edu.cn]())
- Wentai Wu ([wentaiwu@jnu.edu.cn]())

## Acknowledgement

We extend our heartfelt appreciation to the following GitHub repositories for providing valuable code bases and datasets:

https://github.com/lss-1138/SegRNN

https://github.com/VEWOXIC/FITS

https://github.com/yuqinie98/patchtst

https://github.com/cure-lab/LTSF-Linear

https://github.com/zhouhaoyi/Informer2020

https://github.com/thuml/Autoformer

https://github.com/MAZiqing/FEDformer

https://github.com/alipay/Pyraformer

https://github.com/ts-kim/RevIN

https://github.com/timeseriesAI/tsai



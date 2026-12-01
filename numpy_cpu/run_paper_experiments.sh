#!/bin/bash
# Re-run every experiment in the paper with the NumPy copy of the model (CPU only, no PyTorch).
#
# Usage (from the repo root, ETTh1.csv and ETTh2.csv in ./dataset/):
#   bash numpy_cpu/run_paper_experiments.sh main    # Tables III-V and VII: 6 versions x 2 datasets x 4 horizons x 3 seeds = 144 runs
#   bash numpy_cpu/run_paper_experiments.sh sizes   # Table VI: 5 branch sizes x 2 datasets x H = 96, 336 x 3 seeds   =  60 runs
#   bash numpy_cpu/run_paper_experiments.sh all
#   python numpy_cpu/make_paper_tables.py --runs numpy_cpu/results/my_runs.jsonl
#
# One run takes about 30 seconds to a few minutes on one CPU core. Set JOBS=4 to run 4 at a time.
# Every run appends one JSON line to $OUT (default numpy_cpu/results/my_runs.jsonl). The runs used in the paper
# are in numpy_cpu/results/paper_runs.jsonl.
PART=${1:-main}
OUT=${OUT:-numpy_cpu/results/my_runs.jsonl}
JOBS=${JOBS:-1}
SEEDS="2023 2024 2025"

cmd () {  # cmd <dataset> <horizon> <version name> <flags...>
  local data=$1 H=$2 tag=$3; shift 3
  local lr=0.02; [ "$data" = ETTh2 ] && lr=0.03          # learning rates of the SparseTSF scripts
  for seed in $SEEDS; do
    echo "python numpy_cpu/np_sparsetsf.py --root ./dataset --data $data --pred_len $H --seed $seed" \
         "--learning_rate $lr --train_epochs 30 --patience 5 --batch_size 256 $* --tag $tag --out $OUT"
  done
}

main_runs () {
  for data in ETTh1 ETTh2; do for H in 96 192 336 720; do
    cmd $data $H SparseTSF    --use_residual 0                       # parent model
    cmd $data $H SparseTSF-R  --use_residual 1                       # proposed: 48 h, 2 summary numbers
    cmd $data $H R-TiDE       --use_residual 1 --res_hidden 64       # TiDE residual block as the summary
    cmd $data $H R-Decay      --use_residual 1 --res_mode decay      # one score that fades as phi^h
    cmd $data $H R-TwoStage   --use_residual 1 --two_stage 1         # SparseTSF first, then only the branch
    cmd $data $H R-NoDeseason --use_residual 1 --deseason 0          # ablation: no typical-day step
  done; done
}

size_runs () {
  for data in ETTh1 ETTh2; do for H in 96 336; do
    cmd $data $H R-Rank1   --use_residual 1 --res_rank 1
    cmd $data $H R-Rank4   --use_residual 1 --res_rank 4
    cmd $data $H R-Rank8   --use_residual 1 --res_rank 8
    cmd $data $H R-Last24h --use_residual 1 --res_len 24
    cmd $data $H R-Last96h --use_residual 1 --res_len 96
  done; done
}

case $PART in
  main)  list=$(main_runs) ;;
  sizes) list=$(size_runs) ;;
  all)   list=$(main_runs; size_runs) ;;
  *) echo "unknown part: $PART (use main, sizes or all)"; exit 1 ;;
esac

mkdir -p "$(dirname "$OUT")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$list" | xargs -P "$JOBS" -I CMD bash -c "CMD > /dev/null"
echo "done: results in $OUT"

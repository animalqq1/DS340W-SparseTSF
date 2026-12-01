#!/bin/bash
# DS 340W - SparseTSF (parent) vs SparseTSF-R and the other versions of its branch (PyTorch, e.g. in Colab).
#
# Usage (from the repo root, datasets in ./dataset/):
#   bash scripts/SparseTSF_R/run_experiments.sh smoke        # ~2 min : 1 epoch of every version, checks that nothing crashes
#   bash scripts/SparseTSF_R/run_experiments.sh main         # Tables III-V: 6 versions x ETTh1/ETTh2 x H = 96, 192, 336, 720
#   bash scripts/SparseTSF_R/run_experiments.sh sizes        # Table VI: branch sizes at H = 96 and 336
#   bash scripts/SparseTSF_R/run_experiments.sh electricity  # future work in the paper (slow): SparseTSF vs SparseTSF-R, H = 96
# Then:  python make_tables.py
#
# Every run appends its test errors to result.txt. Seeds: ITR=3 -> 2023, 2024, 2025 (ITR=1 for a quick try).
# The paper's numbers were produced with the NumPy copy of the same model: bash numpy_cpu/run_paper_experiments.sh
PART=${1:-main}
ITR=${ITR:-3}
seq_len=720

run () {  # run <dataset> <horizon> <variant name> <extra flags...>
  local name=$1 H=$2 variant=$3; shift 3
  case $name in
    ETTh1)       data=ETTh1;  file=ETTh1.csv;       enc=7;   lr=0.02; bs=256 ;;
    ETTh2)       data=ETTh2;  file=ETTh2.csv;       enc=7;   lr=0.03; bs=256 ;;
    Electricity) data=custom; file=electricity.csv; enc=321; lr=0.02; bs=128 ;;
  esac
  python -u run_longExp.py --is_training 1 --root_path ./dataset/ --data_path $file --data $data --features M \
    --seq_len $seq_len --pred_len $H --period_len 24 --enc_in $enc \
    --train_epochs ${EPOCHS:-30} --patience 5 --itr $ITR --batch_size $bs --learning_rate $lr \
    --model_id ${name}_${H}_${variant} --des ${DES:-exp} "$@"
}

# the models of the comparison table (variant name + flags); extra flags after <horizon> are passed on
parent()      { run "$1" "$2" SparseTSF    --model SparseTSF "${@:3}"; }                                   # original model file
proposed()    { run "$1" "$2" SparseTSF-R  --model SparseTSF_R --use_residual 1 "${@:3}"; }                 # proposed
tide()        { run "$1" "$2" R-TiDE       --model SparseTSF_R --use_residual 1 --res_hidden 64 "${@:3}"; } # TiDE encoder
decay()       { run "$1" "$2" R-Decay      --model SparseTSF_R --use_residual 1 --res_mode decay "${@:3}"; } # exponential decay
twostage()    { run "$1" "$2" R-TwoStage   --model SparseTSF_R --use_residual 1 --two_stage 1 "${@:3}"; }   # two-stage training
nodeseason()  { run "$1" "$2" R-NoDeseason --model SparseTSF_R --use_residual 1 --res_deseason 0 "${@:3}"; } # ablation

case $PART in
  smoke)
    ITR=1 EPOCHS=1 DES=smoke   # scored on the validation split, so the unseen test split stays untouched
    for m in parent proposed tide decay twostage nodeseason; do $m ETTh1 96 --eval_split val; done ;;
  main)
    for ds in ETTh1 ETTh2; do for H in 96 192 336 720; do
      parent $ds $H; proposed $ds $H; tide $ds $H; decay $ds $H; twostage $ds $H; nodeseason $ds $H
    done; done ;;
  sizes)
    for ds in ETTh1 ETTh2; do for H in 96 336; do
      run $ds $H R-Rank1   --model SparseTSF_R --use_residual 1 --res_rank 1
      run $ds $H R-Rank4   --model SparseTSF_R --use_residual 1 --res_rank 4
      run $ds $H R-Rank8   --model SparseTSF_R --use_residual 1 --res_rank 8
      run $ds $H R-Last24h --model SparseTSF_R --use_residual 1 --res_len 24
      run $ds $H R-Last96h --model SparseTSF_R --use_residual 1 --res_len 96
    done; done ;;
  techniques)   # kept for older notes: same as "main"
    exec bash "$0" main ;;
  electricity)
    ITR=${ITR_ELEC:-1}
    parent Electricity 96; proposed Electricity 96 ;;
  *) echo "unknown part: $PART (use smoke, main, sizes or electricity)"; exit 1 ;;
esac

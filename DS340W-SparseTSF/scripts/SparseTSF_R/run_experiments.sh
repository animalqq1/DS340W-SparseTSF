#!/bin/bash
# DS 340W - Step 1 experiments: SparseTSF (parent) vs SparseTSF-R and the techniques tried on its branch.
#
# Usage (from the repo root, datasets in ./dataset/):
#   bash scripts/SparseTSF_R/run_experiments.sh smoke        # ~2 min : 1 epoch of every model, checks that nothing crashes
#   bash scripts/SparseTSF_R/run_experiments.sh main         # ~25 min: Table A  (SparseTSF vs SparseTSF-R, 4 horizons)
#   bash scripts/SparseTSF_R/run_experiments.sh techniques   # ~30 min: Table B  (4 more techniques, H = 96 and 336)
#   bash scripts/SparseTSF_R/run_experiments.sh electricity  # optional, slow   (SparseTSF vs SparseTSF-R, H = 96)
# Then:  python make_tables.py
#
# Every run appends its test errors to result.txt. Seeds: ITR=3 -> 2023, 2024, 2025 (ITR=1 for a quick try).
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

# the models of the comparison table (variant name + flags)
parent()      { run "$1" "$2" SparseTSF    --model SparseTSF; }                                   # original model file
proposed()    { run "$1" "$2" SparseTSF-R  --model SparseTSF_R --use_residual 1; }                 # proposed
tide()        { run "$1" "$2" R-TiDE       --model SparseTSF_R --use_residual 1 --res_hidden 64; } # TiDE encoder
decay()       { run "$1" "$2" R-Decay      --model SparseTSF_R --use_residual 1 --res_mode decay; } # exponential decay
twostage()    { run "$1" "$2" R-TwoStage   --model SparseTSF_R --use_residual 1 --two_stage 1; }   # two-stage training
nodeseason()  { run "$1" "$2" R-NoDeseason --model SparseTSF_R --use_residual 1 --res_deseason 0; } # ablation

case $PART in
  smoke)
    ITR=1 EPOCHS=1 DES=smoke
    for m in parent proposed tide decay twostage nodeseason; do $m ETTh1 96; done ;;
  main)
    for ds in ETTh1 ETTh2; do for H in 96 192 336 720; do
      parent $ds $H; proposed $ds $H
    done; done ;;
  techniques)
    for ds in ETTh1 ETTh2; do for H in 96 336; do
      tide $ds $H; decay $ds $H; twostage $ds $H; nodeseason $ds $H
    done; done ;;
  electricity)
    ITR=${ITR_ELEC:-1}
    parent Electricity 96; proposed Electricity 96 ;;
  *) echo "unknown part: $PART (use smoke, main, techniques or electricity)"; exit 1 ;;
esac

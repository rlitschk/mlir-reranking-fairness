#!/usr/bin/env bash
# Language steering via activation steering (Casola et al., 2026, §3.1) for one listwise or pairwise model:
# vectors from FLORES+, a grid of layers and sigmas on the main setting, layer and sigma selected by 5-fold
# cross-validation (select_steering.py), the selected configurations on the all-non-relevant setting, report.
# Usage (from the repository root):
#   bash scripts/run_steering.sh --model first_qwen3_8b --gpus 0
#   bash scripts/run_steering.sh --model qwen3_8b --gpus 0 --passes 20
#   bash scripts/run_steering.sh --model first_qwen3_8b --gpus 0 --depths "0.5" --sigmas "5"   # one configuration

set -e

MODEL=first_qwen3_8b
GPUS=0
MAIN=fusion3_top100_seed42
PARITY=fusion3_allnonrel_seed42
# SteerEval's grid (last quarter, sigma -5..5) had no effect for FIRST Qwen3 8B (dev runs, 15/12/2026); only
# earlier layers with sigma >= 5 towards English did. So: layers from 1/4 to 3/4 of the depth, positive sigmas.
DEPTHS="0.25 0.375 0.5 0.625 0.75"
SIGMAS="2 3 4 5 6 8"
PASSES=20   # pairwise only, as in the main runs

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --model) MODEL="$2"; shift ;;
    --gpus) GPUS="$2"; shift ;;
    --depths) DEPTHS="$2"; shift ;;
    --sigmas) SIGMAS="$2"; shift ;;
    --passes) PASSES="$2"; shift ;;
    *) echo "Unknown parameter: $1"; exit 1 ;;
  esac
  shift
done

if [[ "$MODEL" == "qwen3_8b" || "$MODEL" == "llama31_8b" ]]; then
  RERANK="python rerank_pairwise_steering.py --passes $PASSES"
else
  RERANK="python rerank_steering.py"
fi

CUDA_VISIBLE_DEVICES=$GPUS python compute_language_vectors.py --model "$MODEL"
for SETTING in $MAIN $PARITY; do
  python processing_listwise.py --setting "$SETTING" --model "$MODEL"
done

# grid on the main setting (sigma 0 = the unsteered run <model>_hf)
CUDA_VISIBLE_DEVICES=$GPUS $RERANK --model "$MODEL" --setting "$MAIN" --depths $DEPTHS --sigmas 0 $SIGMAS

# the configurations selected in the 5 folds, on the all-non-relevant setting
for CONFIG in $(python select_steering.py --model "$MODEL" --configs); do
  CUDA_VISIBLE_DEVICES=$GPUS $RERANK --model "$MODEL" --setting "$PARITY" --layers "${CONFIG%%:*}" --sigmas 0 "${CONFIG##*:}"
done
# the unsteered run (also needed when a fold selects no steering run)
CUDA_VISIBLE_DEVICES=$GPUS $RERANK --model "$MODEL" --setting "$PARITY" --layers -1 --sigmas 0

python select_steering.py --model "$MODEL"

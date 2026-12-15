#!/usr/bin/env bash
# Language steering via activation steering (Casola et al., 2026, §3.1): vectors from FLORES+, layer and sigma
# selected on the development setting, then the all-non-relevant test setting and the main setting.
# Once before: python build_dev_setting.py && python fetch_docs.py --setting fusion3_allnonrel_dev_seed42
# Usage (from the repository root):
#   bash scripts/run_steering.sh --model first_qwen3_8b --gpus 0
#   bash scripts/run_steering.sh --model first_qwen3_8b --gpus 0 --dev_queries 30   # quick selection

set -e

MODEL=first_qwen3_8b
GPUS=0
DEV=fusion3_allnonrel_dev_seed42
TEST="fusion3_allnonrel_seed42 fusion3_top100_seed42"
DEV_QUERIES=""

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --model) MODEL="$2"; shift ;;
    --gpus) GPUS="$2"; shift ;;
    --dev_queries) DEV_QUERIES="$2"; shift ;;
    *) echo "Unknown parameter: $1"; exit 1 ;;
  esac
  shift
done

CUDA_VISIBLE_DEVICES=$GPUS python compute_language_vectors.py --model "$MODEL"
python processing_listwise.py --setting "$DEV" --model "$MODEL"
CUDA_VISIBLE_DEVICES=$GPUS python rerank_steering.py --model "$MODEL" --setting "$DEV" \
  ${DEV_QUERIES:+--max_queries $DEV_QUERIES}
python evaluate_parity.py --setting "$DEV" --model "$MODEL"
BEST=$(python evaluate_parity.py --setting "$DEV" --model "$MODEL" --select "${MODEL}_steer-lang-eng" | tail -1)
LAYER=${BEST##*_L}; LAYER=${LAYER%%_s*}; SIGMA=${BEST##*_s}
echo "Selected on $DEV: layer $LAYER, sigma $SIGMA"

CUDA_VISIBLE_DEVICES=$GPUS python probe_language.py --model "$MODEL" --layer "$LAYER" --sigma "$SIGMA"
for SETTING in $TEST; do
  python processing_listwise.py --setting "$SETTING" --model "$MODEL"
  CUDA_VISIBLE_DEVICES=$GPUS python rerank_steering.py --model "$MODEL" --setting "$SETTING" \
    --layers "$LAYER" --sigmas 0 "$SIGMA"
  CUDA_VISIBLE_DEVICES=$GPUS python rerank_steering.py --model "$MODEL" --setting "$SETTING" \
    --vector avg --layers -1 --sigmas -2.5
  python evaluate_parity.py --setting "$SETTING" --model "$MODEL"
done

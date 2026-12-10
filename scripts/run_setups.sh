#!/usr/bin/env bash
# Rerank and evaluate the all-relevant and all-non-relevant settings (build_setups.py) on one GPU.
# Build the pools and fetch their documents once before (not in parallel runs):
#   python build_setups.py && python fetch_docs.py --setting fusion3_allrel_seed42 fusion3_allnonrel_seed42
# Usage (from the repository root):
#   bash scripts/run_setups.sh --gpus 0 --models "rankzephyr first_mistral first_qwen3_8b"
#   bash scripts/run_setups.sh --gpus 1 --models "qwen3_8b"

set -e

GPUS=0
MODELS="rankzephyr first_mistral first_qwen3_8b llama31_8b qwen3_8b"

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --gpus) GPUS="$2"; shift ;;
    --models) MODELS="$2"; shift ;;
    *) echo "Unknown parameter: $1"; exit 1 ;;
  esac
  shift
done

for SETTING in fusion3_allrel_seed42 fusion3_allnonrel_seed42; do
  for MODEL in $MODELS; do
    python processing_listwise.py --setting "$SETTING" --model "$MODEL"
    RERANK=$(python -c "from common import PAIRWISE_MODELS; print('rerank_pairwise.py' if '$MODEL' in PAIRWISE_MODELS else 'rerank_listwise.py')")
    CUDA_VISIBLE_DEVICES=$GPUS python $RERANK --model "$MODEL" --setting "$SETTING"
  done
  python evaluate_per_language.py --setting "$SETTING"
done

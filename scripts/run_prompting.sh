#!/usr/bin/env bash
# Language steering via prompting: rerank the all-non-relevant test setting and the main setting with one prompt
# (default: prompt 0, Robert's formulation; meeting 11/12: one prompt first).
# --select_on_dev: select the prompt per model on the development setting instead (Litschko et al., 2025, §4.2);
# once before: python build_dev_setting.py && python fetch_docs.py --setting fusion3_allnonrel_dev_seed42
# Usage (from the repository root):
#   bash scripts/run_prompting.sh --model first_qwen3_8b --gpus 0
#   bash scripts/run_prompting.sh --model first_qwen3_8b --gpus 0 --select_on_dev

set -e

MODEL=first_qwen3_8b
GPUS=0
DEV=fusion3_allnonrel_dev_seed42
TEST="fusion3_allnonrel_seed42 fusion3_top100_seed42"
PROMPT=0
SELECT_ON_DEV=""

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --model) MODEL="$2"; shift ;;
    --gpus) GPUS="$2"; shift ;;
    --prompt) PROMPT="$2"; shift ;;
    --select_on_dev) SELECT_ON_DEV=1 ;;
    *) echo "Unknown parameter: $1"; exit 1 ;;
  esac
  shift
done

if [[ -n "$SELECT_ON_DEV" ]]; then
  python processing_listwise.py --setting "$DEV" --model "$MODEL"
  CUDA_VISIBLE_DEVICES=$GPUS python rerank_listwise.py --model "$MODEL" --setting "$DEV"
  for P in $(python -c "from prompts import INSTRUCTIONS; print(*range(len(INSTRUCTIONS)))"); do
    CUDA_VISIBLE_DEVICES=$GPUS python rerank_listwise.py --model "$MODEL" --setting "$DEV" --prompt "$P"
  done
  python evaluate_parity.py --setting "$DEV" --model "$MODEL"
  BEST=$(python evaluate_parity.py --setting "$DEV" --model "$MODEL" --select "${MODEL}_prompt" | tail -1)
  PROMPT=${BEST##*_prompt}
  echo "Selected on $DEV: prompt $PROMPT"
fi

for SETTING in $TEST; do
  python processing_listwise.py --setting "$SETTING" --model "$MODEL"
  CUDA_VISIBLE_DEVICES=$GPUS python rerank_listwise.py --model "$MODEL" --setting "$SETTING" --prompt "$PROMPT"
  python evaluate_parity.py --setting "$SETTING" --model "$MODEL"
done

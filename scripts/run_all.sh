#!/usr/bin/env bash
# Full pipeline for one reranker (listwise or pairwise, see common.py): data -> candidate pools -> input JSONL -> reranking -> evaluation.
# Usage (from the repository root):
#   bash scripts/run_all.sh --model first_qwen3_8b --gpus 0 --max_queries 20   # quick test
#   bash scripts/run_all.sh --model rankqwen_32b --gpus 0,1                     # all queries, 2 GPUs

set -e

MODEL=rankzephyr
GPUS=0
RUN_HANDLE=fusion3
N_CANDIDATES=100
SEED=42
MAX_TOKENS=128
MAX_QUERIES=""

while [[ "$#" -gt 0 ]]; do
  case $1 in
    --model) MODEL="$2"; shift ;;
    --gpus) GPUS="$2"; shift ;;
    --run_handle) RUN_HANDLE="$2"; shift ;;
    --n_candidates) N_CANDIDATES="$2"; shift ;;
    --seed) SEED="$2"; shift ;;
    --max_tokens) MAX_TOKENS="$2"; shift ;;
    --max_queries) MAX_QUERIES="$2"; shift ;;
    *) echo "Unknown parameter: $1"; exit 1 ;;
  esac
  shift
done

SETTING="${RUN_HANDLE}_top${N_CANDIDATES}_seed${SEED}${MAX_QUERIES:+_q${MAX_QUERIES}}"

python download_data.py --run_handle "$RUN_HANDLE"
python build_candidates.py --run_handle "$RUN_HANDLE" --n_candidates "$N_CANDIDATES" --seed "$SEED" \
  ${MAX_QUERIES:+--max_queries $MAX_QUERIES}
python fetch_docs.py --setting "$SETTING"
python processing_listwise.py --setting "$SETTING" --model "$MODEL" --max_tokens "$MAX_TOKENS"
RERANK=$(python -c "from common import PAIRWISE_MODELS; print('rerank_pairwise.py' if '$MODEL' in PAIRWISE_MODELS else 'rerank_listwise.py')")
CUDA_VISIBLE_DEVICES=$GPUS python $RERANK --model "$MODEL" --setting "$SETTING" --max_tokens "$MAX_TOKENS"
python evaluate.py --setting "$SETTING" --model "$MODEL" --max_tokens "$MAX_TOKENS"

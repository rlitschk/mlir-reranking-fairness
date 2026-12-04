# Language fairness in LLM listwise reranking: NeuCLIR MLIR

Multilingual retrieval on NeuCLIRBench (English queries, original documents in Persian, Russian
and Chinese): language-balanced top-100 candidate pools, listwise LLM reranking, evaluation with
PEER (Yang et al., 2024) and nDCG@20.

Code style and reranking setup follow [mainlp/llm-clir](https://github.com/mainlp/llm-clir)
(Zuo et al., 2025).

## Pipeline

| Step | Script |
|---|---|
| 1. Queries, qrels, first-stage runs | `download_data.py` |
| 2. Language-balanced, shuffled top-100 pools | `build_candidates.py` |
| 3. Candidate documents from NeuCLIR-1 | `fetch_docs.py` |
| 4. Input JSONL with truncation | `processing_listwise.py` |
| 5. Listwise / pairwise reranking | `rerank_listwise.py` / `rerank_pairwise.py` |
| 6. PEER@100, PEER@20, nDCG@20, mean rank per language | `evaluate.py` |
| All steps for one model | `scripts/run_all.sh` |

`check_qrels.py` is a sanity check of the qrels, not part of the pipeline.
`analyze_pairwise.py` (no GPU) measures language bias per comparison in `comparisons.jsonl`: same-label
cross-language win rates and cross-language error rates per direction (both stratified by label), and
candidate biased/unbiased instances for steering; `--show N` writes example instances with their texts.
`evaluate_public_runs.py` (supplementary, no GPU) evaluates the public NeuCLIRBench MLIR reranking
runs on the same queries: realistic setting, reranking the fusion3 top 100 in fusion order.

## Setup

- **First stage**: per-language CLIR runs of the NeuCLIRBench fusion baseline, so the language of
  every candidate is known.
- **Pools**: queries with at least one relevant document in every language (89 of 232). Top 100 =
  34/33/33 per language, with at least one relevant document per language; shuffled input order.
- **Documents**: original text, no title, first 128 tokens of each reranker's own tokenizer
  (rank_llm truncates by whitespace-separated words, which does not work for Chinese;
  128 tokens was best for RankZephyr in Zuo et al., 2025).
- **Reranking**: rank_llm defaults for all models: window 20, stride 10, context 4096, greedy decoding
  (as in llm-clir and NeuCLIRBench).
- **Evaluation**: qrels restricted to the pool (unjudged = 0); the shuffled input is evaluated as
  reference. PEER weights `0:0,1:0.5,3:0.5` (NeuCLIR gains 0/1/3).

## Models

| `--model` | Checkpoint | rank_llm |
|---|---|---|
| `rankzephyr` | `castorini/rank_zephyr_7b_v1_full` | `ZephyrReranker()` |
| `first_mistral` | `castorini/first_mistral` | `RankListwiseOSLLM`, first-token logits (`use_logits`, `use_alpha`) |
| `first_qwen3_8b` | `castorini/first_qwen3_8b` | as `first_mistral` |
| `rankqwen_32b` | `Qwen/Qwen3-32B` | `RankListwiseOSLLM`, `is_thinking=False` |

RankZephyr and FirstMistral share the training data and a Mistral 7B base, and differ in decoding;
FirstMistral and FIRST Qwen3 8B differ in the base model. RankQwen-32B follows NeuCLIRBench:
zero-shot Qwen3-32B without reasoning (prompt not specified there; we use rank_llm's default
listwise template). It needs two 48 GB GPUs.

### Pairwise

| `--model` | Checkpoint |
|---|---|
| `llama31_8b` | `meta-llama/Llama-3.1-8B-Instruct` (gated: accept the license on Hugging Face, `huggingface-cli login`) |
| `qwen3_8b` | `Qwen/Qwen3-8B` (no thinking) |

PRP with a sliding window as in llm-clir (Qin et al., 2024; prompt of Zhuang et al., 2024), 20 bubble-sort
passes from the bottom (top 20 sorted). Instead of generating "Passage A/B" we read P(" A") vs P(" B") after
the answer prefix "Passage", and compare each pair in both orders (average > 0.5 wins), which removes
position bias. Every comparison is saved in `comparisons.jsonl` next to the ranking.
Qwen3-8B shares its base model with FIRST Qwen3 8B, so the two paradigms can be compared on one base model.

## Running

```
cp .env.example .env      # set PROJECT_ROOT, DATA_LOCATION, RERANKING_BASE
pip install -r requirements.txt

bash scripts/run_all.sh --model first_qwen3_8b --gpus 0 --max_queries 20   # quick test (setting suffix _q20)
bash scripts/run_all.sh --model first_qwen3_8b --gpus 0
bash scripts/run_all.sh --model rankqwen_32b --gpus 0,1
bash scripts/run_all.sh --model llama31_8b --gpus 0         # pairwise
```

`peer_measure` needs `ir_measures==0.3.4` (newer versions removed a function it calls).
Every step skips outputs that already exist.

## Outputs

- `data/candidates/<setting>/`: input ranking, language mapping, pool qrels, `stats.json`
  (selected queries, relevant docs per language).
- `reranking/processed_listwise/neuclir/<setting>_tok128_<model>/`: reranker input and
  `truncation.json` (tokens and characters per language).
- `reranking/rankings/listwise/neuclir/<setting>_tok128_<model>/<model>/`: output ranking
  `mlir.trec` and the window-level prompts and outputs `invocations.json`
  (pairwise: `rankings/pairwise/...`, with `comparisons.jsonl`).
- `data/results/results.tsv`: one row for the shuffled input and one for each reranked run.

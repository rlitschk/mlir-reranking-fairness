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

## Language steering (statistical parity)

First step towards steering (meeting 11/12/2026): make the rerankers ignore the document language, evaluated on
the all-non-relevant setting, where an unbiased model ranks every language at 0.5 on average.

| Step | Script |
|---|---|
| Development setting: all-non-relevant pools of the queries not in the main setting | `build_dev_setting.py` |
| Prompting: prompt pool (instruction to ignore the language), `--prompt k` | `prompts.py`, `rerank_listwise.py` |
| Activation steering: mean activation per language on FLORES+ | `compute_language_vectors.py` |
| Activation steering: rank_llm with a steered Hugging Face model | `steering.py`, `rerank_steering.py` |
| Activation steering: PRP with a steered Hugging Face model | `rerank_pairwise_steering.py` |
| Layer and sigma by 5-fold cross-validation; nDCG@20 and exposure fairness (DTR, DP) on held-out queries, three settings | `select_steering.py` |
| Fairness steering with logit intervention: FIRST with the softmax rounded to d decimals (ties shuffled), or a ranking sampled from the softmax with temperature T | `rerank_listwise.py --round d` / `--temperature T` |
| Fairness steering through prompt adaptation: PRP with the answer "equally relevant", ties ordered by a coin toss | `rerank_pairwise.py --equal` |
| Equal-relevance classification on balanced cross-language pairs | `pairwise_equal_validation.py` |
| nDCG@20, DTR/DP and normalised rank of several runs in all settings | `evaluate_runs.py` |
| Language probe before / after steering | `probe_language.py` |
| Mean normalised rank per language, spread, Welch's t-tests, nDCG@20 | `evaluate_parity.py` |
| All steps for one model | `scripts/run_prompting.sh`, `scripts/run_steering.sh` |

Decisions and where they come from:

| Decision | Source |
|---|---|
| Prompting and language concept erasure first, fairness steering later | meeting 11/12, Robert's email |
| Evaluation on the all-non-relevant setting | meeting 11/12 |
| One prompt first (prompt 0); prompt pool with selection per model on a development set later (`--select_on_dev`) | meeting 11/12; Litschko et al. (2025), §4.2 |
| Prompt 0 wording | Robert, meeting 11/12; prompts 1-4 are our own paraphrases |
| Instruction placed in the suffix after "...relevance to the search query." | our choice (no prior work) |
| Steering vector = mean target activation - mean source activation per layer, on 500 FLORES pairs, mean over tokens | Casola et al. (2026), §3.1 and mainlp/steereval |
| Target space: English (default) or the mean of the document languages (`--target multi`) | SteerEval; Robert's email |
| Language-specific vectors (`lang`) and their average (`avg`, zero-shot: last layer, sigma -2.5) | Casola et al. (2026), §3.1, §5, Table 1 |
| Vector added to every token of a document, with the vector of its language; query and instruction unchanged | meetings 11/12 and 15/12 |
| Grid: layers at 1/4 to 3/4 of the depth, sigma 2..8 (SteerEval's last quarter and sigma -5..5 had no effect on the development setting) | Casola et al. (2026), §3.1; our development runs |
| Layer and sigma selected by 5-fold cross-validation over the main-setting queries (the development setting has no relevant documents) | our choice (standard when there is no development set with relevance labels) |
| Fairness: disparate treatment ratio (DTR) per language pair, demographic parity (DP) in the all-non-relevant setting; exposure 1/log2(1 + rank), group mean; utility = gain / 3, group mean | Singh & Joachims (2018): DP, DTR, position bias as in DCG, constraints "for each pair of groups" |
| Exposure and utility averaged over queries before the ratio | Raj & Ekstrand (2022), expectation over the query distribution |
| 95% CIs: percentile bootstrap over queries | our choice |
| Logit intervention: round the softmax (not the logits) over the window's labels to 1, 2 or 3 decimals; equal values shuffled (seeded) | meeting 15/12 (Robert: softmax is more reliable; first digit most important) |
| Alternative: sample the window's ranking from softmax(logprob / T), T in {1, 2, 4}, Plackett-Luce via the Gumbel-max trick, one sample per window | meeting notes 15/12 ("smoothing ... softmax output with temperature"); T values ours |
| Equal relevance in PRP: third answer "equal", averaged over both orders; tie = coin toss | meeting 15/12 (Robert: fair decision under equal relevance is random); answer wording ours |
| Validation: four balanced classes per language pair (each language more relevant, equally relevant, equally non-relevant), 100 pairs each, from the realistic pools | meeting 15/12 (Robert) |
| Selection: smallest max(DTR, 1/DTR) over pairs among runs with nDCG@20 >= 95% of the unsteered run; realistic setting only, the controlled settings are held-out diagnostics | our choice (agreed 15/12-16/12); meeting 15/12: report nDCG and one fairness measure with a direction |
| Model in the checkpoint's dtype (bf16), as vLLM in the main runs | rank_llm / vLLM default |
| Selection criterion: spread (max - min) of the mean normalised ranks | Robert, meeting 11/12 (min, max or spread) |
| Welch's t-test between languages, raw p-values | Robert and Goran, meeting 11/12 |
| Linear probe for language information | Robert, meeting 11/12; Alain & Bengio (2016) |

`rerank_steering.py` keeps rank_llm for prompts, sliding windows and output parsing and only replaces its vLLM
backend (vLLM cannot edit activations) by the Hugging Face model with a baukit hook, one window at a time.
`<model>_hf` (sigma 0) is the unsteered run with the same backend. Written against rank_llm a345f4a (12/2026).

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
| `qwen3_32b` | `Qwen/Qwen3-32B` (no thinking, two 48 GB GPUs) |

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

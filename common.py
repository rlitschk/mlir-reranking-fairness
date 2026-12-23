"""Shared paths, models and I/O helpers.

`.env` handling as in mainlp/llm-clir: load `.env` from the repository root,
then read PROJECT_ROOT / DATA_LOCATION / RERANKING_BASE.
"""
import json
import os
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent
load_dotenv(REPO_ROOT / ".env")

PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", REPO_ROOT))
DATA_LOCATION = Path(os.getenv("DATA_LOCATION", PROJECT_ROOT / "data"))
RERANKING_BASE = Path(os.getenv("RERANKING_BASE", PROJECT_ROOT / "reranking"))

LANGS = ["fas", "rus", "zho"]   # NeuCLIR-1 document languages

HF_BENCH = "neuclir/bench"      # queries, qrels, first-stage runs
HF_DOCS = "neuclir/neuclir1"    # document collection

RAW_DIR = DATA_LOCATION / "raw"
DOCS_DIR = DATA_LOCATION / "docs"
CANDIDATES_DIR = DATA_LOCATION / "candidates"
VECTORS_DIR = DATA_LOCATION / "steering"   # per-language mean activations (compute_language_vectors.py)

# Listwise rerankers: Hugging Face checkpoint and rank_llm flags (see README).
MODELS = {
    "rankzephyr": {"hf": "castorini/rank_zephyr_7b_v1_full", "flags": {}},
    "first_mistral": {"hf": "castorini/first_mistral",
                      "flags": {"use_logits": True, "use_alpha": True, "variable_passages": True}},
    "first_qwen3_8b": {"hf": "castorini/first_qwen3_8b",
                       "flags": {"use_logits": True, "use_alpha": True, "variable_passages": True}},
    "rankqwen_32b": {"hf": "Qwen/Qwen3-32B", "flags": {"is_thinking": False}},
}

# Pairwise rerankers (rerank_pairwise.py): zero-shot instruction-tuned LLMs.
PAIRWISE_MODELS = {
    "llama31_8b": {"hf": "meta-llama/Llama-3.1-8B-Instruct"},
    "qwen3_8b": {"hf": "Qwen/Qwen3-8B"},
    "qwen3_32b": {"hf": "Qwen/Qwen3-32B"},
}
ALL_MODELS = {**MODELS, **PAIRWISE_MODELS}


def setting_name(run_handle, seed, n_candidates, max_queries=None):
    """Candidate setting, e.g. fusion3_top100_seed42 (test runs get a _q<N> suffix)."""
    name = f"{run_handle}_top{n_candidates}_seed{seed}"
    return f"{name}_q{max_queries}" if max_queries else name


def input_dir(setting, max_tokens, model):
    """Reranker input of one model: documents truncated with its own tokenizer."""
    return RERANKING_BASE / "processed_listwise" / "neuclir" / f"{setting}_tok{max_tokens}_{model}"


def ranking_path(setting, max_tokens, model, run=None):
    """run: a variant of the model (prompt, steering), stored next to the plain run (run = model)."""
    paradigm = "pairwise" if model in PAIRWISE_MODELS else "listwise"
    return (RERANKING_BASE / "rankings" / paradigm / "neuclir"
            / f"{setting}_tok{max_tokens}_{model}" / (run or model) / "mlir.trec")


def load_queries_tsv(path):
    """NeuCLIRBench queries: TSV without header, columns id<TAB>query."""
    qid_to_query = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line:
                qid, text = line.split("\t", 1)
                qid_to_query[qid] = {"qid": qid, "text": text}
    return qid_to_query


def load_qrels(path):
    """NeuCLIRBench qrels: space-separated, columns id ignore docid relevance."""
    qrels = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 4:
                qid, _, docid, rel = parts
                qrels[qid][docid] = int(rel)
    return qrels


def load_ranking_trec(ranking_path):
    """From llm-clir reranking/processing_listwise.py.
    Returns {qid: [{"docid", "score"}, ...]} sorted by score (descending)."""
    grouped = defaultdict(list)
    with open(ranking_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 6:
                qid, _, docid, _, score, _ = parts
            elif len(parts) == 4:
                qid, _, docid, rank = parts
                score = float(1000 - int(rank))  # fake score (as in llm-clir)
            else:
                continue
            grouped[qid].append({"docid": docid, "score": float(score)})
    for qid in grouped:
        grouped[qid].sort(key=lambda c: -c["score"])
    return grouped


def write_trec(grouped, path, tag):
    """Write {qid: [{"docid", "score"}, ...]} in TREC run format (list order = rank)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for qid, cands in grouped.items():
            for rank, c in enumerate(cands, start=1):
                f.write(f"{qid} Q0 {c['docid']} {rank} {c['score']} {tag}\n")


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)

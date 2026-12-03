"""Prepare the rank_llm input JSONL (used for listwise and pairwise reranking).

Adapted from llm-clir reranking/processing_listwise.py (same input format and
generate_jsonl structure, document text without title). Changed: documents are truncated
here to the first --max_tokens tokens of the reranker's own tokenizer, because rank_llm
truncates by whitespace-separated words, which does not work for Chinese.

Usage:
    python processing_listwise.py --setting fusion3_top100_seed42 --model rankzephyr --max_tokens 128
"""
import argparse
import json
import os

import numpy as np
from transformers import AutoTokenizer

from common import (ALL_MODELS, CANDIDATES_DIR, DOCS_DIR, LANGS, input_dir, load_queries_tsv,
                    load_ranking_trec, read_json, write_json)


def load_doc_texts(doc_path):
    """As in llm-clir: docid -> {"content": text}."""
    doc_texts = {}
    with open(doc_path, "r", encoding="utf-8") as f:
        for line in f:
            doc = json.loads(line)
            doc_texts[doc["docid"]] = {"content": doc["text"]}
    return doc_texts


def truncate(text, tokenizer, max_tokens):
    text = " ".join(text.split())
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= max_tokens:
        return text, len(ids), False
    cut = tokenizer.decode(ids[:max_tokens], skip_special_tokens=True)
    return cut.replace("�", "").strip(), max_tokens, True  # drop a multi-byte char split at the cut


def generate_jsonl(ranking_path, doc_texts, query_path, lang_mapping, tokenizer, max_tokens,
                   output_path):
    grouped = load_ranking_trec(ranking_path)
    qid_to_query = load_queries_tsv(query_path)
    stats = {lang: {"tokens": [], "chars": [], "truncated": 0} for lang in LANGS}
    cache = {}

    with open(output_path, "w", encoding="utf-8") as f:
        for qid, candidates in grouped.items():
            for c in candidates:
                docid = c["docid"]
                if docid not in cache:
                    cache[docid] = truncate(doc_texts[docid]["content"], tokenizer, max_tokens)
                    text, n_tok, was_cut = cache[docid]
                    s = stats[lang_mapping[docid]]
                    s["tokens"].append(n_tok)
                    s["chars"].append(len(text))
                    s["truncated"] += int(was_cut)
                c["doc"] = {"content": cache[docid][0]}
            record = {"query": qid_to_query[qid], "candidates": candidates}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {lang: {"n_docs": len(s["tokens"]),
                   "avg_tokens": round(float(np.mean(s["tokens"])), 1),
                   "avg_chars_after_truncation": round(float(np.mean(s["chars"])), 1),
                   "share_truncated": round(s["truncated"] / len(s["tokens"]), 3)}
            for lang, s in stats.items()}


def main():
    parser = argparse.ArgumentParser(description="Prepare input JSONL format for listwise reranking.")
    parser.add_argument("--setting", type=str, required=True, help="e.g. fusion3_top100_seed42")
    parser.add_argument("--model", type=str, required=True, choices=list(ALL_MODELS),
                        help="Reranker whose tokenizer is used for truncation")
    parser.add_argument("--max_tokens", type=int, default=128)
    args = parser.parse_args()

    cand_dir = CANDIDATES_DIR / args.setting
    output_dir = input_dir(args.setting, args.max_tokens, args.model)
    output_path = output_dir / "mlir.jsonl"
    if os.path.exists(output_path):
        print(f"Skipping, file exists {output_path}")
        return
    os.makedirs(output_dir, exist_ok=True)

    doc_texts = {}
    for lang in LANGS:
        doc_texts.update(load_doc_texts(DOCS_DIR / f"{lang}.jsonl"))

    summary = generate_jsonl(ranking_path=cand_dir / "candidates.trec",
                             doc_texts=doc_texts,
                             query_path=cand_dir / "queries.tsv",
                             lang_mapping=read_json(cand_dir / "lang_mapping.json"),
                             tokenizer=AutoTokenizer.from_pretrained(ALL_MODELS[args.model]["hf"]),
                             max_tokens=args.max_tokens,
                             output_path=output_path)
    write_json(summary, output_dir / "truncation.json")
    print(json.dumps(summary, indent=2))
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()

"""Dataset statistics of the realistic MLIR setup: the 105 NeuCLIRBench MLIR queries with the top 100 of the
official first-stage fusion run (reranker input in Lawrie et al., 2025).

Per query: documents per language and relevance label, and cross-language document pairs with the same label,
in the pool (pool_*) and among the comparisons of PRP sliding (prp_*). The PRP comparisons are simulated with
a ranker that answers by the labels (ties: coin toss). In pairs, unjudged documents count as 0.

Outputs in results/dataset_statistics/: per_query.csv, summary.md

Usage (from the repository root):
    python -m data_preparation.dataset_statistics
"""
import csv
import random
import statistics
from itertools import combinations

from huggingface_hub import hf_hub_download

from common import HF_BENCH, LANGS, RAW_DIR, REPO_ROOT, load_qrels, load_ranking_trec

OUT_DIR = REPO_ROOT / "results" / "dataset_statistics"
LABELS = [3, 1, 0]
PASSES = 20   # as rerank_pairwise.py
SEED = 42


def load_languages():
    """docid -> language, from the MLIR qrels (second column) and the per-language CLIR runs."""
    with open(RAW_DIR / "data" / "qrels.mlir.gains.txt", encoding="utf-8") as f:
        lang = {docid: l for _, l, docid, _ in map(str.split, f)}
    for l in LANGS:
        for docs in load_ranking_trec(RAW_DIR / "runs" / f"fusion3_clir_{l}.trec").values():
            lang.update({d["docid"]: l for d in docs})
    return lang


def prp_comparisons(docs, rel, rng):
    """Document pairs compared by PRP sliding (rerank_pairwise.py) if every answer follows the labels."""
    docs, pairs = list(docs), []
    for p in range(PASSES):
        for i in range(len(docs) - 2, p - 1, -1):
            a, b = docs[i], docs[i + 1]
            pairs.append((a, b))
            if rel[b] > rel[a] or (rel[a] == rel[b] and rng.random() < 0.5):
                docs[i], docs[i + 1] = b, a
    return pairs


def count_documents(docs, qrels, lang):
    row = {}
    for label in LABELS + ["unjudged"]:
        for l in LANGS:
            row[f"{l}_{label}"] = sum(lang[d] == l and qrels.get(d, "unjudged") == label for d in docs)
        row[f"all_{label}"] = sum(row[f"{l}_{label}"] for l in LANGS)
    return row


def count_pairs(pairs, rel, lang, name):
    cross = [(a, b) for a, b in pairs if lang[a] != lang[b]]
    row = {f"{name}_{label}-{label}": sum(rel[a] == rel[b] == label for a, b in cross) for label in LABELS}
    return {**row, f"{name}_cross-language": len(cross)}


def main():
    run = load_ranking_trec(hf_hub_download(HF_BENCH, "runs/fusion3_mlir_na.trec", repo_type="dataset"))
    qrels = load_qrels(RAW_DIR / "data" / "qrels.mlir.gains.txt")
    lang = load_languages()
    rng = random.Random(SEED)

    rows = []
    for qid in qrels:
        docs = [d["docid"] for d in run[qid][:100]]
        rel = {d: qrels[qid].get(d, 0) for d in docs}
        rows.append({"qid": qid, **count_documents(docs, qrels[qid], lang),
                     **count_pairs(combinations(docs, 2), rel, lang, "pool"),
                     **count_pairs(prp_comparisons(docs, rel, rng), rel, lang, "prp")})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "per_query.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)

    lines = [f"{len(rows)} queries", "", "| per query | mean | median | min-max | total | queries with >= 1 |",
             "|---|---|---|---|---|---|"]
    for column in list(rows[0])[1:]:
        v = [row[column] for row in rows]
        lines.append(f"| {column} | {statistics.mean(v):.2f} | {statistics.median(v):g} | {min(v)}-{max(v)} "
                     f"| {sum(v)} | {sum(x > 0 for x in v)} |")
    (OUT_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

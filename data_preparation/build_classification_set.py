"""3-class pairwise classification set from the realistic MLIR setup (105 NeuCLIRBench MLIR queries, top 100
of the official fusion run).

For every language pair, two documents A (first language) and B (second language) of the same query:
  A       A more relevant (3-1)
  B       B more relevant (1-3)
  equal   equally relevant (3-3 or 1-1)
Only relevant documents (labels 3 and 1), so that "both relevant" alone does not give away "equal".
At most --n pairs per class and language pair, drawn at random and spread over the queries: one pair per query,
then a second one per query, and so on.

Outputs in DATA_LOCATION/candidates/pairwise_classification/: pairs.jsonl, lang_mapping.json

Usage (from the repository root):
    python -m data_preparation.build_classification_set
    python fetch_docs.py --setting pairwise_classification
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from itertools import combinations, product

from huggingface_hub import hf_hub_download

from common import CANDIDATES_DIR, HF_BENCH, LANGS, RAW_DIR, load_qrels, load_queries_tsv, load_ranking_trec, write_json
from data_preparation.dataset_statistics import load_languages

OUT_DIR = CANDIDATES_DIR / "pairwise_classification"
SEED = 42


def sample(pairs, n, rng):
    """n random pairs, spread over the queries."""
    rng.shuffle(pairs)
    seen, rounds = Counter(), []
    for pair in pairs:
        rounds.append((seen[pair["qid"]], pair))
        seen[pair["qid"]] += 1
    return [pair for _, pair in sorted(rounds, key=lambda x: x[0])[:n]]


def main():
    parser = argparse.ArgumentParser(description="Build the pairwise classification set")
    parser.add_argument("--n", type=int, default=50, help="Maximum number of pairs per class and language pair")
    args = parser.parse_args()

    run = load_ranking_trec(hf_hub_download(HF_BENCH, "runs/fusion3_mlir_na.trec", repo_type="dataset"))
    qrels = load_qrels(RAW_DIR / "data" / "qrels.mlir.gains.txt")
    queries = load_queries_tsv(RAW_DIR / "data" / "news.eng.tsv")
    lang = load_languages()

    pairs = defaultdict(list)
    for qid in qrels:
        relevant = [d["docid"] for d in run[qid][:100] if qrels[qid].get(d["docid"], 0) > 0]
        for lang_a, lang_b in combinations(LANGS, 2):
            for a, b in product([d for d in relevant if lang[d] == lang_a],
                                [d for d in relevant if lang[d] == lang_b]):
                rel_a, rel_b = qrels[qid][a], qrels[qid][b]
                gold = "A" if rel_a > rel_b else "B" if rel_b > rel_a else "equal"
                pairs[lang_a, lang_b, gold].append(
                    {"qid": qid, "query": queries[qid]["text"], "lang_a": lang_a, "lang_b": lang_b,
                     "doc_a": a, "doc_b": b, "label_a": rel_a, "label_b": rel_b, "gold": gold})

    rng = random.Random(SEED)
    selected = []
    print("language pair | class | available | selected | queries | labels")
    for key in product(combinations(LANGS, 2), ["A", "B", "equal"]):
        (lang_a, lang_b), gold = key
        available = pairs[lang_a, lang_b, gold]
        chosen = sample(available, args.n, rng)
        selected += chosen
        labels = Counter(f"{p['label_a']}-{p['label_b']}" for p in chosen)
        print(f"{lang_a}-{lang_b} | {gold} | {len(available)} | {len(chosen)} | {len({p['qid'] for p in chosen})} "
              f"| {dict(labels)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "pairs.jsonl", "w", encoding="utf-8") as f:
        for pair in selected:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    write_json({p[d]: lang[p[d]] for p in selected for d in ("doc_a", "doc_b")}, OUT_DIR / "lang_mapping.json")


if __name__ == "__main__":
    main()

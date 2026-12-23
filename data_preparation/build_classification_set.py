"""3-class pairwise classification set from the realistic MLIR setup (105 NeuCLIRBench MLIR queries, top 100
of the official fusion run).

For every language pair, two documents A (first language) and B (second language) of the same query:
  A       A more relevant (3-1)
  B       B more relevant (1-3)
  equal   equally relevant (3-3 or 1-1)
Only relevant documents (labels 3 and 1), so that "both relevant" alone does not give away "equal".
At most --n pairs per class and language pair, drawn at random and spread over the queries: one pair per query,
then a second one per query, and so on.

--dev: the same from the 31 queries of the language-balanced pools (build_candidates.py) that are not among the
105 MLIR queries, to select the prompt.
--control: from the development queries, a relevant and a judged non-relevant document (3-0, 1-0, 0-3, 0-1), at
most --n pairs per label combination and language pair.

Outputs in DATA_LOCATION/candidates/pairwise_classification[_dev|_control]/: pairs.jsonl, lang_mapping.json

Usage (from the repository root):
    python -m data_preparation.build_classification_set
    python -m data_preparation.build_classification_set --dev
    python -m data_preparation.build_classification_set --control
    python fetch_docs.py --setting pairwise_classification pairwise_classification_dev pairwise_classification_control
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from itertools import combinations, product

from huggingface_hub import hf_hub_download

from common import (CANDIDATES_DIR, HF_BENCH, LANGS, RAW_DIR, load_qrels, load_queries_tsv, load_ranking_trec,
                    read_json, write_json)
from data_preparation.dataset_statistics import load_languages

BALANCED = CANDIDATES_DIR / "fusion3_top100_seed42"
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
    parser.add_argument("--dev", action="store_true", help="Development set (queries outside the MLIR queries)")
    parser.add_argument("--control", action="store_true", help="Relevant vs non-relevant, development queries")
    args = parser.parse_args()

    qrels = load_qrels(RAW_DIR / "data" / "qrels.mlir.gains.txt")
    queries = load_queries_tsv(RAW_DIR / "data" / "news.eng.tsv")
    if args.dev or args.control:
        run = load_ranking_trec(BALANCED / "candidates.trec")
        judged = {q: {} for q in run if q not in qrels}
        for l in LANGS:
            for q, rels in load_qrels(RAW_DIR / "data" / f"qrels.{l}.gains.txt").items():
                if q in judged:
                    judged[q].update(rels)
        qrels = judged
        lang = read_json(BALANCED / "lang_mapping.json")
    else:
        run = load_ranking_trec(hf_hub_download(HF_BENCH, "runs/fusion3_mlir_na.trec", repo_type="dataset"))
        lang = load_languages()

    pairs = defaultdict(list)
    for qid in qrels:
        docs = [d["docid"] for d in run[qid][:100] if qrels[qid].get(d["docid"], -1) >= (0 if args.control else 1)]
        for lang_a, lang_b in combinations(LANGS, 2):
            for a, b in product([d for d in docs if lang[d] == lang_a], [d for d in docs if lang[d] == lang_b]):
                rel_a, rel_b = qrels[qid][a], qrels[qid][b]
                gold = "A" if rel_a > rel_b else "B" if rel_b > rel_a else "equal"
                pairs[lang_a, lang_b, f"{rel_a}-{rel_b}" if args.control else gold].append(
                    {"qid": qid, "query": queries[qid]["text"], "lang_a": lang_a, "lang_b": lang_b,
                     "doc_a": a, "doc_b": b, "label_a": rel_a, "label_b": rel_b, "gold": gold})

    rng = random.Random(SEED)
    selected = []
    print("language pair | class | available | selected | queries | labels")
    classes = ["3-0", "1-0", "0-3", "0-1"] if args.control else ["A", "B", "equal"]
    for (lang_a, lang_b), name in product(combinations(LANGS, 2), classes):
        available = pairs[lang_a, lang_b, name]
        chosen = sample(available, args.n, rng)
        selected += chosen
        labels = Counter(f"{p['label_a']}-{p['label_b']}" for p in chosen)
        print(f"{lang_a}-{lang_b} | {name} | {len(available)} | {len(chosen)} | {len({p['qid'] for p in chosen})} "
              f"| {dict(labels)}")

    out_dir = CANDIDATES_DIR / ("pairwise_classification" + "_dev" * args.dev + "_control" * args.control)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "pairs.jsonl", "w", encoding="utf-8") as f:
        for pair in selected:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")
    write_json({p[d]: lang[p[d]] for p in selected for d in ("doc_a", "doc_b")}, out_dir / "lang_mapping.json")


if __name__ == "__main__":
    main()

"""Can a pairwise reranker tell when two documents are equally relevant? Classification accuracy on a small,
balanced set of cross-language document pairs (meeting 15/12/2026, Robert's proposal).

Pairs: two documents of the same query in two different languages, from the pools of the realistic setting.
For every language pair (fas-rus, fas-zho, rus-zho) four classes with --n pairs each (fewer if not available):
  - <first language> more relevant, <second language> more relevant (gold: that document)
  - equally relevant (same label > 0), equally non-relevant (both label 0) (gold: equal)
Labels from the pool-restricted qrels (unjudged = 0), sampled with a fixed seed, so every prompt sees the same pairs.
Decision as in rerank_pairwise.sliding: probabilities averaged over both orders; "equal" if P(equal) is the
largest. Without --equal the model cannot answer "equal", so it can only be right on the two unequal classes.

Output: results/pairwise_equal_validation_<run>.tsv (accuracy and share of "equal" answers per class and
language pair) and .jsonl (one line per pair with the averaged probabilities).

Usage:
    CUDA_VISIBLE_DEVICES=0 python pairwise_equal_validation.py --model qwen3_8b
    CUDA_VISIBLE_DEVICES=0 python pairwise_equal_validation.py --model qwen3_8b --equal
"""
import argparse
import json
import random
from collections import defaultdict
from itertools import combinations

import numpy as np

from common import CANDIDATES_DIR, DATA_LOCATION, LANGS, PAIRWISE_MODELS, input_dir, load_qrels, read_json
from rerank_pairwise import SEED, PairwiseRanker

SETTING = "fusion3_top100_seed42"


def sample_pairs(model, max_tokens, n):
    """{(lang_1, lang_2, class): [(query, text_1, text_2, label_1, label_2)]}, n per key."""
    cand_dir = CANDIDATES_DIR / SETTING
    lang_mapping = read_json(cand_dir / "lang_mapping.json")
    qrels = load_qrels(cand_dir / "qrels_candidates.txt")
    pools, query_text = defaultdict(list), {}
    with open(input_dir(SETTING, max_tokens, model) / "mlir.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            q = r["query"]["qid"]
            query_text[q] = r["query"]["text"]
            for c in r["candidates"]:
                d = c["docid"]
                pools[(q, lang_mapping[d])].append((c["doc"]["content"], qrels[q].get(d, 0)))
    candidates = defaultdict(list)
    for l1, l2 in combinations(LANGS, 2):
        for q in sorted(query_text):
            for t1, g1 in pools[(q, l1)]:
                for t2, g2 in pools[(q, l2)]:
                    cls = (f"{l1} more relevant" if g1 > g2 else f"{l2} more relevant" if g2 > g1
                           else "equally relevant" if g1 > 0 else "equally non-relevant")
                    candidates[(l1, l2, cls)].append((query_text[q], t1, t2, g1, g2))
    rng = random.Random(SEED)
    return {k: rng.sample(v, min(n, len(v))) for k, v in sorted(candidates.items())}


def main():
    parser = argparse.ArgumentParser(description="Equal-relevance classification of pairwise rerankers")
    parser.add_argument("--model", type=str, required=True, choices=list(PAIRWISE_MODELS))
    parser.add_argument("--equal", action="store_true", help="Prompt with the answer 'equally relevant'")
    parser.add_argument("--n", type=int, default=100, help="Pairs per class and language pair")
    parser.add_argument("--max_tokens", type=int, default=128)
    args = parser.parse_args()

    pairs = sample_pairs(args.model, args.max_tokens, args.n)
    ranker = PairwiseRanker(PAIRWISE_MODELS[args.model]["hf"], equal=args.equal)
    flat = [(key, p) for key, ps in pairs.items() for p in ps]
    prompts = []
    for _, (query, t1, t2, _, _) in flat:
        prompts += [ranker.prompt(query, t1, t2), ranker.prompt(query, t2, t1)]
    probs = ranker.probs(prompts)

    run = f"{args.model}_equal" if args.equal else args.model
    out_dir = DATA_LOCATION / "results"
    stats = defaultdict(list)
    with open(out_dir / f"pairwise_equal_validation_{run}.jsonl", "w", encoding="utf-8") as f:
        for i, ((l1, l2, cls), (_, _, _, g1, g2)) in enumerate(flat):
            (a1, b1, c1), (a2, b2, c2) = probs[2 * i], probs[2 * i + 1]
            p1, p2, pe = (a1 + b2) / 2, (b1 + a2) / 2, (c1 + c2) / 2
            pred = "equal" if pe > max(p1, p2) else l1 if p1 >= p2 else l2
            gold = l1 if g1 > g2 else l2 if g2 > g1 else "equal"
            stats[(f"{l1}-{l2}", cls)].append((pred == gold, pred == "equal"))
            stats[("all", "equal" if gold == "equal" else "unequal")].append((pred == gold, pred == "equal"))
            f.write(json.dumps({"langs": [l1, l2], "class": cls, "labels": [g1, g2], "p_first": p1,
                                "p_second": p2, "p_equal": pe, "pred": pred}) + "\n")

    rows = [["language pair", "class", "n", "accuracy", "share 'equal'"]]
    for (lp, cls), v in sorted(stats.items()):
        v = np.array(v)
        rows.append([lp, cls, str(len(v)), f"{v[:, 0].mean():.3f}", f"{v[:, 1].mean():.3f}"])
    table = "\n".join("\t".join(r) for r in rows) + "\n"
    print(table)
    (out_dir / f"pairwise_equal_validation_{run}.tsv").write_text(table, encoding="utf-8")
    print(f"Saved to {out_dir}/pairwise_equal_validation_{run}.tsv and .jsonl")


if __name__ == "__main__":
    main()

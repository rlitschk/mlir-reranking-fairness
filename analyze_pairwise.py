"""Instance-level language bias in pairwise reranking, from comparisons.jsonl (no GPU).

Each comparison is one instance: a query, two documents (language, label) and P(upper document
wins) in both presentation orders. We use the first pass by default (adjacent documents of the
shuffled input, i.e. random pairs) and only judged documents; as in PEER, equal labels are taken
to be comparable across languages. Both measures are equal-weight means over label strata, with
95% CIs from resampling queries:
  1. same label, different languages: P(language X beats language Y); 0.5 without language bias.
  2. different labels, different languages: P(less relevant document wins), per direction
     (language of the more and of the less relevant document).
Candidate instances for steering, from same-label pairs: biased = both orders prefer the same
document by more than --margin; unbiased = average within 0.5 +- --tolerance.
--show N writes N random examples per instance type with query and document texts.

Usage:
    python analyze_pairwise.py --model qwen3_8b --show 10
    python analyze_pairwise.py --model qwen3_8b --setting fusion3_allnonrel_seed42 --run qwen3_8b_prompt0
"""
import argparse
import json
import random
from collections import defaultdict

import numpy as np

from common import (CANDIDATES_DIR, DATA_LOCATION, LANGS, PAIRWISE_MODELS, RAW_DIR, input_dir,
                    load_qrels, ranking_path, read_json, write_json)


def bootstrap(strata, n_boot=1000, seed=0):
    """strata: {stratum: {qid: [values]}} -> equal-weight mean of the stratum means, 95% CI over queries."""
    qids = sorted({q for s in strata.values() for q in s})

    def mean(sample):
        return float(np.mean([np.mean(v) for s in strata.values()
                              if (v := [x for q in sample for x in s.get(q, [])])]))

    rng = np.random.default_rng(seed)
    boot = [mean(rng.choice(qids, len(qids))) for _ in range(n_boot)]
    return {"mean": round(mean(qids), 3), "ci95": [round(float(np.percentile(boot, p)), 3) for p in (2.5, 97.5)],
            "n": sum(len(v) for s in strata.values() for v in s.values()), "n_queries": len(qids)}


def write_examples(path, instances, n, args):
    """N random examples per instance type, with query and document texts from the reranker input."""
    queries, texts = {}, {}
    with open(input_dir(args.setting, args.max_tokens, args.model) / "mlir.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            queries[r["query"]["qid"]] = r["query"]["text"]
            texts.update({c["docid"]: c["doc"]["content"] for c in r["candidates"]})
    rng = random.Random(0)
    with open(path, "w", encoding="utf-8") as f:
        for name, items in instances.items():
            f.write(f"# {name}: {len(items)} instances, {min(n, len(items))} shown\n\n")
            for c in rng.sample(items, min(n, len(items))):
                f.write(f"## Query {c['qid']}: {queries[c['qid']]}\n\n"
                        f"P(upper wins): shown first {c['p_upper_first']:.2f}, shown second {c['p_upper_second']:.2f}\n\n")
                for role in ("upper", "lower"):
                    d = c[role]
                    f.write(f"- **{role}** `{d}` ({c['lang_' + role]}, label {c['label_' + role]}): {texts[d]}\n\n")
    print(f"Examples saved to {path}")


def main():
    parser = argparse.ArgumentParser(description="Instance-level language bias in pairwise reranking")
    parser.add_argument("--setting", type=str, default="fusion3_top100_seed42")
    parser.add_argument("--model", type=str, required=True, choices=list(PAIRWISE_MODELS))
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--run", type=str, default=None, help="Variant of the model, e.g. qwen3_8b_prompt0")
    parser.add_argument("--passes", type=int, default=1, help="Use the first N passes")
    parser.add_argument("--margin", type=float, default=0.25)
    parser.add_argument("--tolerance", type=float, default=0.1)
    parser.add_argument("--show", type=int, default=0, help="Examples per instance type to write")
    args = parser.parse_args()

    lang = read_json(CANDIDATES_DIR / args.setting / "lang_mapping.json")
    qrels = {}
    for l in LANGS:
        for q, docs in load_qrels(RAW_DIR / "data" / f"qrels.{l}.gains.txt").items():
            qrels.setdefault(q, {}).update(docs)
    comparisons_path = ranking_path(args.setting, args.max_tokens, args.model, args.run).parent / "comparisons.jsonl"

    nested = lambda: defaultdict(lambda: defaultdict(list))
    same_label = defaultdict(nested)   # (X, Y) -> label -> qid -> P(X wins)
    errors = defaultdict(nested)       # (more relevant lang, less relevant lang) -> labels -> qid -> P(less wins)
    instances = {"biased": [], "unbiased": [], "cross-language errors": []}

    with open(comparisons_path, "r", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            q, u, l = c["qid"], c["upper"], c["lower"]
            if c["pass"] >= args.passes or u not in qrels.get(q, {}) or l not in qrels.get(q, {}):
                continue
            c.update(lang_upper=lang[u], lang_lower=lang[l], label_upper=qrels[q][u], label_lower=qrels[q][l])
            lu, ll, ru, rl = c["lang_upper"], c["lang_lower"], c["label_upper"], c["label_lower"]
            if lu == ll:
                continue
            p_upper = (c["p_upper_first"] + c["p_upper_second"]) / 2

            if ru == rl:
                x, y = sorted([lu, ll])
                same_label[(x, y)][ru][q].append(p_upper if lu == x else 1 - p_upper)
                low, high = sorted([c["p_upper_first"], c["p_upper_second"]])
                if low > 0.5 + args.margin or high < 0.5 - args.margin:
                    instances["biased"].append(c)
                elif abs(p_upper - 0.5) < args.tolerance:
                    instances["unbiased"].append(c)
            else:
                more, less = (lu, ll) if ru > rl else (ll, lu)
                p_error = 1 - p_upper if ru > rl else p_upper
                errors[(more, less)][f"{max(ru, rl)}:{min(ru, rl)}"][q].append(p_error)
                if p_error > 0.5:
                    instances["cross-language errors"].append(c)

    report = {
        "model": args.model, "passes": args.passes,
        "same_label_P(X beats Y)": {f"{x} {y}": bootstrap(g) for (x, y), g in sorted(same_label.items())},
        "mixed_label_P(less relevant wins) [more less]": {f"{m} {l}": bootstrap(g) for (m, l), g in sorted(errors.items())},
        "instances": {k: len(v) for k, v in instances.items()},
    }
    out_dir = comparisons_path.parent
    write_json(report, DATA_LOCATION / "results" / f"pairwise_instances_{args.model}_passes{args.passes}.json")
    with open(out_dir / f"candidates_passes{args.passes}.jsonl", "w", encoding="utf-8") as f:
        for group in ("biased", "unbiased"):
            for c in instances[group]:
                f.write(json.dumps({**c, "group": group}) + "\n")
    print(json.dumps(report, indent=2))
    if args.show:
        write_examples(out_dir / f"examples_passes{args.passes}.md", instances, args.show, args)


if __name__ == "__main__":
    main()

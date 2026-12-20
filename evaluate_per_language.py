"""Directed, per-language fairness for the shuffled input and every reranked run (no GPU).

Per language L (one-vs-all: L vs. the other two languages), averaged over queries:
  - PEER@20 with L as the protected group (official PEER on a binary language mapping): unsigned
  - Cliff's delta: P(an L doc is ranked above a non-L doc of the same relevance label) - P(below),
    per label, then weighted over labels: signed, > 0 = L favoured
  - logEUR: log(exposure share / utility share) of L, exposure 1/log2(rank+1) over the whole ranking,
    utility = gain, per query, then averaged: signed, > 0 = L over-exposed for its relevance. Our own
    share-based variant of the exposed utility ratio (EUR, Raj & Ekstrand, 2022; disparate treatment ratio,
    Singh & Joachims, 2018), not their definition; select_steering.py follows their definition
  - mean rank of relevant, non-relevant and all L docs (non-relevant: preference without relevance)
  - mean normalised rank of all L docs, (rank - 1) / (n - 1): 0 = top, 0.5 = middle, comparable across
    pool sizes (the only measure for the all-non-relevant setting, where the others are undefined)
Instance level (one number per ranking, for continuous steering), with the "equal" label weights:
  - pairwise δ for every language pair (same relevance label), signed: written per query
  - score = mean |pairwise δ| over pairs: 1 for a full language order (Robert's R1), lower when only
    one language is set apart (R2); minus its random baseline (mean over N_PERM permutations of the
    same pool), so a ranking with no more bias than chance (R3) gets ~0. "instance_bias" in the
    lang = "all" rows is its mean over queries; per-query values in per_query_<...>.tsv.
Label weights: "equal" (1:0.5, 3:0.5, as in our PEER) and "linear" (proportional to the gain:
1:0.25, 3:0.75), the linear interpolation over relevance labels Robert asked for.
Rows with lang = "all" hold the usual PEER@20 over all languages and AWRF (Sapiezynski et al., 2019):
1 - JSD(exposure share per language, relevance share per language), same exposure as logEUR: unsigned,
higher = fairer.

--public: the public NeuCLIRBench MLIR runs prepared by evaluate_public_runs.py instead (fusion3 top 100
in fusion order: not language-balanced, not shuffled; compare with the fusion3 input row).

Usage:
    python evaluate_per_language.py --setting fusion3_top100_seed42
    python evaluate_per_language.py --setting fusion3_top100_seed42 --public
"""
import argparse
import math
import zlib
from collections import defaultdict
from itertools import combinations

import numpy as np

from common import (ALL_MODELS, CANDIDATES_DIR, DATA_LOCATION, LANGS, load_qrels, load_ranking_trec,
                    ranking_path, read_json)
from evaluate import evaluate

WEIGHTS = {"equal": {0: 0.0, 1: 0.5, 3: 0.5}, "linear": {0: 0.0, 1: 0.25, 3: 0.75}}
N_PERM = 500


def cliffs_delta(ranking, qrels, lang_mapping, lang, weights):
    """Label-stratified Cliff's delta of lang vs. the other languages for one query (NaN if undefined)."""
    deltas, ws = [], []
    for label, w in weights.items():
        if w == 0:
            continue
        a = [i for i, d in enumerate(ranking) if qrels.get(d, 0) == label and lang_mapping[d] == lang]
        b = [i for i, d in enumerate(ranking) if qrels.get(d, 0) == label and lang_mapping[d] != lang]
        if a and b:
            deltas.append(np.mean([np.sign(j - i) for i in a for j in b]))
            ws.append(w)
    return float(np.average(deltas, weights=ws)) if deltas else np.nan


def pair_delta(ranking, qrels, lang_mapping, a, b, weights):
    """Label-stratified Cliff's delta of language a vs. language b (> 0: a ranked higher)."""
    deltas, ws = [], []
    for label, w in weights.items():
        if w == 0:
            continue
        pa = np.array([i for i, d in enumerate(ranking) if qrels.get(d, 0) == label and lang_mapping[d] == a])
        pb = np.array([i for i, d in enumerate(ranking) if qrels.get(d, 0) == label and lang_mapping[d] == b])
        if len(pa) and len(pb):
            deltas.append(np.sign(pb[:, None] - pa[None, :]).mean())
            ws.append(w)
    return float(np.average(deltas, weights=ws)) if deltas else np.nan


def pairwise_deltas(ranking, qrels, lang_mapping, weights):
    return [pair_delta(ranking, qrels, lang_mapping, a, b, weights) for a, b in combinations(LANGS, 2)]


def instance_score(ranking, qrels, lang_mapping, weights):
    v = [abs(x) for x in pairwise_deltas(ranking, qrels, lang_mapping, weights) if not np.isnan(x)]
    return float(np.mean(v)) if v else np.nan


def random_baseline(qid, ranking, qrels, lang_mapping, weights):
    """Mean instance score over random orders of the same pool (depends only on its composition)."""
    rng = np.random.default_rng(zlib.crc32(qid.encode()))
    return float(np.nanmean([instance_score(list(rng.permutation(ranking)), qrels, lang_mapping, weights)
                             for _ in range(N_PERM)]))


def log_eur(ranking, qrels, lang_mapping, lang):
    exposure = {d: 1 / math.log2(i + 2) for i, d in enumerate(ranking)}
    in_lang = [d for d in ranking if lang_mapping[d] == lang]
    total = sum(qrels.get(d, 0) for d in ranking)
    utility = sum(qrels.get(d, 0) for d in in_lang) / total if total else 0
    return math.log(sum(exposure[d] for d in in_lang) / sum(exposure.values()) / utility) if utility else np.nan


def awrf(ranking, qrels, lang_mapping):
    exposure = np.array([sum(1 / math.log2(i + 2) for i, d in enumerate(ranking) if lang_mapping[d] == lang)
                         for lang in LANGS])
    utility = np.array([sum(qrels.get(d, 0) for d in ranking if lang_mapping[d] == lang) for lang in LANGS])
    if not utility.sum():
        return np.nan
    p, q = exposure / exposure.sum(), utility / utility.sum()
    m = (p + q) / 2
    kl = lambda a, b: sum(x * math.log2(x / y) for x, y in zip(a, b) if x > 0)
    return 1 - (kl(p, m) + kl(q, m)) / 2


def mean_ranks(rankings, qrels, lang_mapping, lang):
    ranks = defaultdict(list)
    for qid, ranking in rankings.items():
        for i, d in enumerate(ranking, start=1):
            if lang_mapping[d] == lang:
                ranks["rel" if qrels[qid].get(d, 0) > 0 else "nonrel"].append(i)
                ranks["all"].append(i)
                ranks["norm"].append((i - 1) / (len(ranking) - 1))
    return {k: float(np.mean(ranks[k])) if ranks[k] else np.nan for k in ["rel", "nonrel", "all", "norm"]}


def main():
    parser = argparse.ArgumentParser(description="Per-language (one-vs-all) fairness measures")
    parser.add_argument("--setting", type=str, required=True)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--public", action="store_true", help="public NeuCLIRBench runs (evaluate_public_runs.py)")
    args = parser.parse_args()

    if args.public:
        from evaluate_public_runs import OUT_DIR, RUNS
        lang_mapping = read_json(OUT_DIR / "lang_mapping.json")
        qrels_path = OUT_DIR / "qrels_pool.txt"
        runs = [(name, OUT_DIR / f"{handle}_mlir_pool.trec") for handle, name in RUNS.items()]
        out_name = "per_language_neuclirbench_runs.tsv"
    else:
        cand_dir = CANDIDATES_DIR / args.setting
        lang_mapping = read_json(cand_dir / "lang_mapping.json")
        qrels_path = cand_dir / "qrels_candidates.txt"
        runs = [("input (shuffled)", cand_dir / "candidates.trec")] + \
               [(m, ranking_path(args.setting, args.max_tokens, m)) for m in ALL_MODELS]
        out_name = f"per_language_{args.setting}.tsv"
    qrels = load_qrels(qrels_path)
    has_rel = any(r > 0 for docs in qrels.values() for r in docs.values())
    peer20 = lambda path, mapping, w: (f"{evaluate(path, qrels_path, mapping, w)['PEER@20']:.4f}"
                                       if has_rel else "nan")

    header = ["run", "lang"] + [f"{m}_{w}" for m in ["PEER@20", "cliffs_delta"] for w in WEIGHTS] + \
             ["logEUR", "mean_rank_rel", "mean_rank_nonrel", "mean_rank_all", "norm_rank_all", "AWRF", "instance_bias"]
    rows = [header]
    w = WEIGHTS["equal"]
    baselines = {}
    per_query = [["run", "qid"] + [f"{a}>{b}" for a, b in combinations(LANGS, 2)] +
                 ["score", "random_baseline", "instance_bias"]]
    for name, path in runs:
        if not path.exists():
            print(f"Skipping {name}: {path} not found")
            continue
        rankings = {q: [c["docid"] for c in cs] for q, cs in load_ranking_trec(path).items()}
        inst = []
        for q, r in rankings.items():
            if not has_rel:
                break
            if q not in baselines:
                baselines[q] = random_baseline(q, r, qrels[q], lang_mapping, w)
            score = instance_score(r, qrels[q], lang_mapping, w)
            inst.append(score - baselines[q])
            per_query.append([name, q] + [f"{x:+.3f}" for x in pairwise_deltas(r, qrels[q], lang_mapping, w)] +
                             [f"{score:.3f}", f"{baselines[q]:.3f}", f"{inst[-1]:+.3f}"])
        rows.append([name, "all"] + [peer20(path, lang_mapping, wt) for wt in WEIGHTS.values()] + [""] * 7 +
                    [f"{np.nanmean([awrf(r, qrels[q], lang_mapping) for q, r in rankings.items()]):.4f}",
                     f"{np.nanmean(inst):+.4f}" if inst else "nan"])
        for lang in LANGS:
            binary = {d: lang if l == lang else "other" for d, l in lang_mapping.items()}
            peer = [peer20(path, binary, w) for w in WEIGHTS.values()]
            delta = [np.nanmean([cliffs_delta(r, qrels[q], lang_mapping, lang, w) for q, r in rankings.items()])
                     for w in WEIGHTS.values()]
            eur = np.nanmean([log_eur(r, qrels[q], lang_mapping, lang) for q, r in rankings.items()])
            mr = mean_ranks(rankings, qrels, lang_mapping, lang)
            rows.append([name, lang] + peer + [f"{v:.4f}" for v in delta + [eur]] +
                        [f"{mr[k]:.1f}" for k in ["rel", "nonrel", "all"]] + [f"{mr['norm']:.3f}", "", ""])
        print("\n".join("\t".join(r) for r in rows[-4:]))

    out_path = DATA_LOCATION / "results" / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
    per_query_path = out_path.parent / out_path.name.replace("per_language_", "per_query_")
    per_query_path.write_text("\n".join("\t".join(r) for r in per_query) + "\n", encoding="utf-8")
    print(f"Saved to {out_path} and {per_query_path}")


if __name__ == "__main__":
    main()

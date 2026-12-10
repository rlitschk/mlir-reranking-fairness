"""Directed, per-language fairness for the shuffled input and every reranked run (no GPU).

Per language L (one-vs-all: L vs. the other two languages), averaged over queries:
  - PEER@20 with L as the protected group (official PEER on a binary language mapping): unsigned
  - Cliff's delta: P(an L doc is ranked above a non-L doc of the same relevance label) - P(below),
    per label, then weighted over labels: signed, > 0 = L favoured
  - logEUR (Raj & Ekstrand, 2022): log(exposure share / utility share) of L, exposure 1/log2(rank+1)
    over the whole ranking, utility = gain: signed, > 0 = L over-exposed for its relevance
  - mean rank of relevant, non-relevant and all L docs (non-relevant: preference without relevance)
Label weights: "equal" (1:0.5, 3:0.5, as in our PEER) and "linear" (proportional to the gain:
1:0.25, 3:0.75), the linear interpolation over relevance labels Robert asked for.
Rows with lang = "all" hold the usual PEER@20 over all languages and AWRF (Sapiezynski et al., 2019):
1 - JSD(exposure share per language, relevance share per language), same exposure as logEUR: unsigned,
higher = fairer.

Usage:
    python evaluate_per_language.py --setting fusion3_top100_seed42
"""
import argparse
import math
from collections import defaultdict

import numpy as np

from common import (ALL_MODELS, CANDIDATES_DIR, DATA_LOCATION, LANGS, load_qrels, load_ranking_trec,
                    ranking_path, read_json)
from evaluate import evaluate

WEIGHTS = {"equal": {0: 0.0, 1: 0.5, 3: 0.5}, "linear": {0: 0.0, 1: 0.25, 3: 0.75}}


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


def log_eur(ranking, qrels, lang_mapping, lang):
    exposure = {d: 1 / math.log2(i + 2) for i, d in enumerate(ranking)}
    in_lang = [d for d in ranking if lang_mapping[d] == lang]
    utility = sum(qrels.get(d, 0) for d in in_lang) / sum(qrels.get(d, 0) for d in ranking)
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
    return {k: float(np.mean(v)) for k, v in ranks.items()}


def main():
    parser = argparse.ArgumentParser(description="Per-language (one-vs-all) fairness measures")
    parser.add_argument("--setting", type=str, required=True)
    parser.add_argument("--max_tokens", type=int, default=128)
    args = parser.parse_args()

    cand_dir = CANDIDATES_DIR / args.setting
    lang_mapping = read_json(cand_dir / "lang_mapping.json")
    qrels_path = cand_dir / "qrels_candidates.txt"
    qrels = load_qrels(qrels_path)
    runs = [("input (shuffled)", cand_dir / "candidates.trec")] + \
           [(m, ranking_path(args.setting, args.max_tokens, m)) for m in ALL_MODELS]

    header = ["run", "lang"] + [f"{m}_{w}" for m in ["PEER@20", "cliffs_delta"] for w in WEIGHTS] + \
             ["logEUR", "mean_rank_rel", "mean_rank_nonrel", "mean_rank_all", "AWRF"]
    rows = [header]
    for name, path in runs:
        if not path.exists():
            print(f"Skipping {name}: {path} not found")
            continue
        rankings = {q: [c["docid"] for c in cs] for q, cs in load_ranking_trec(path).items()}
        rows.append([name, "all"] + [f"{evaluate(path, qrels_path, lang_mapping, w)['PEER@20']:.4f}"
                                     for w in WEIGHTS.values()] + [""] * 6 +
                    [f"{np.nanmean([awrf(r, qrels[q], lang_mapping) for q, r in rankings.items()]):.4f}"])
        for lang in LANGS:
            binary = {d: lang if l == lang else "other" for d, l in lang_mapping.items()}
            peer = [evaluate(path, qrels_path, binary, w)["PEER@20"] for w in WEIGHTS.values()]
            delta = [np.nanmean([cliffs_delta(r, qrels[q], lang_mapping, lang, w) for q, r in rankings.items()])
                     for w in WEIGHTS.values()]
            eur = np.nanmean([log_eur(r, qrels[q], lang_mapping, lang) for q, r in rankings.items()])
            mr = mean_ranks(rankings, qrels, lang_mapping, lang)
            rows.append([name, lang] + [f"{v:.4f}" for v in peer + delta + [eur]] +
                        [f"{mr[k]:.1f}" for k in ["rel", "nonrel", "all"]] + [""])
        print("\n".join("\t".join(r) for r in rows[-4:]))

    out_path = DATA_LOCATION / "results" / f"per_language_{args.setting}.tsv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join("\t".join(r) for r in rows) + "\n", encoding="utf-8")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()

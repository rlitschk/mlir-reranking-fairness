"""Evaluate the shuffled input and a reranked run: PEER@100, PEER@20 (official
hltcoe/peer_measure), nDCG@20 and the mean rank of relevant docs per language.
Rows are appended to DATA_LOCATION/results/results.tsv.

qrels_candidates.txt restricts the qrels to the candidate pool (unjudged = 0): the reranker
can only reorder the pool, so relevant docs outside it must not count as unretrieved.

Usage:
    python evaluate.py --setting fusion3_top100_seed42 --model first_qwen3_8b
"""
import argparse
from collections import defaultdict

import ir_measures
import numpy as np
from ir_measures import nDCG
from peer_measure import PEER

from common import (ALL_MODELS, CANDIDATES_DIR, DATA_LOCATION, LANGS, load_qrels, load_ranking_trec,
                    ranking_path, read_json)


def parse_weights(s):
    weights = {}
    for item in s.split(","):
        level, w = item.split(":")
        weights[int(level)] = float(w)
    return weights


def mean_rank_relevant(run_path, qrels, lang_mapping):
    """Mean rank of relevant docs (relevance > 0) per language, averaged over all such docs."""
    ranks = defaultdict(list)
    for qid, cands in load_ranking_trec(run_path).items():
        for rank, c in enumerate(cands, start=1):
            if qrels.get(qid, {}).get(c["docid"], 0) > 0:
                ranks[lang_mapping[c["docid"]]].append(rank)
    return {lang: round(float(np.mean(ranks[lang])), 2) if ranks[lang] else None for lang in LANGS}


def evaluate(run_path, qrels_path, lang_mapping, weights):
    """PEER@100, PEER@20 and nDCG@20, averaged over queries.
    PEER is NaN for a query whose Kruskal-Wallis ranks are all tied, so we average per-query
    values with np.nanmean (calc_aggregate would return NaN) and report the number of NaNs."""
    peer100 = PEER(weights=weights, lang_mapping=lang_mapping) @ 100
    peer20 = PEER(weights=weights, lang_mapping=lang_mapping) @ 20
    ndcg20 = nDCG @ 20
    qrels = list(ir_measures.read_trec_qrels(str(qrels_path)))
    run = list(ir_measures.read_trec_run(str(run_path)))

    per_query = defaultdict(dict)
    for m in ir_measures.iter_calc([peer100, peer20, ndcg20], qrels, run):
        per_query[repr(m.measure)][m.query_id] = float(m.value)

    scores = {}
    for name, measure in [("PEER@100", peer100), ("PEER@20", peer20), ("nDCG@20", ndcg20)]:
        values = np.array(list(per_query[repr(measure)].values()), dtype=float)
        scores[name] = float(np.nanmean(values))
        scores[f"n_nan_{name}"] = int(np.isnan(values).sum())
    scores["n_queries"] = len(per_query[repr(ndcg20)])
    return scores


def main():
    parser = argparse.ArgumentParser(description="Evaluate rankings with PEER and nDCG@20")
    parser.add_argument("--setting", type=str, required=True,
                        help="Subdirectory of candidates/ (e.g. fusion3_top100_seed42)")
    parser.add_argument("--model", type=str, required=True, choices=list(ALL_MODELS))
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--weights", type=str, default="0:0,1:0.5,3:0.5",
                        help="PEER weight per relevance level, must sum to 1 (default 0:0,1:0.5,3:0.5)")
    args = parser.parse_args()

    cand_dir = CANDIDATES_DIR / args.setting
    lang_mapping = read_json(cand_dir / "lang_mapping.json")
    qrels_path = cand_dir / "qrels_candidates.txt"
    qrels = load_qrels(qrels_path)
    weights = parse_weights(args.weights)
    run_name = f"{args.model}_tok{args.max_tokens}"
    run_path = ranking_path(args.setting, args.max_tokens, args.model)

    rows = []
    for label, path in [("input (shuffled)", cand_dir / "candidates.trec"), (run_name, run_path)]:
        scores = evaluate(path, qrels_path, lang_mapping, weights)
        mean_ranks = mean_rank_relevant(path, qrels, lang_mapping)
        rows.append([label, args.setting, args.weights, str(scores["n_queries"]),
                     f"{scores['PEER@100']:.4f}", f"{scores['PEER@20']:.4f}", f"{scores['nDCG@20']:.4f}"]
                    + [str(mean_ranks[lang]) for lang in LANGS]
                    + [str(scores["n_nan_PEER@100"]), str(scores["n_nan_PEER@20"])])

    header = ["run", "setting", "peer_weights", "n_queries", "PEER@100", "PEER@20", "nDCG@20"] + \
             [f"mean_rank_rel_{lang}" for lang in LANGS] + ["n_nan_PEER@100", "n_nan_PEER@20"]
    print("\t".join(header))
    for r in rows:
        print("\t".join(r))

    # append to one TSV, to copy into the shared spreadsheet
    out_path = DATA_LOCATION / "results" / "results.tsv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out_path.exists()
    with open(out_path, "a", encoding="utf-8") as f:
        if new_file:
            f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    print(f"Appended to {out_path}")


if __name__ == "__main__":
    main()

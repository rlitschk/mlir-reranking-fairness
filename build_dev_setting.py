"""Development setting for prompt selection and steering hyperparameters: all-non-relevant pools
(as fusion3_allnonrel_seed42, build_setups.py) for queries that are NOT in the main setting.

Prompts are selected on a development set disjoint from the test set (Litschko et al., 2025, §4.2),
steering layer and sigma likewise (Casola et al., 2026, §3.1). The all-non-relevant setting needs no
relevant document, so the queries dropped from the main setting can serve as development queries.
None of these queries is judged in all three languages, so unjudged docs count as non-relevant here, as in
the evaluation of the main setting (README: unjudged = 0): per language the top 34/33/33 docs of its CLIR
run that are not judged relevant.

Usage:
    python build_dev_setting.py
    python fetch_docs.py --setting fusion3_allnonrel_dev_seed42
"""
import argparse

from build_setups import build_setting
from common import CANDIDATES_DIR, LANGS, RAW_DIR, load_qrels, load_queries_tsv, load_ranking_trec


def main():
    parser = argparse.ArgumentParser(description="Build the all-non-relevant development setting")
    parser.add_argument("--main_setting", type=str, default="fusion3_top100_seed42")
    parser.add_argument("--run_handle", type=str, default="fusion3")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    queries = load_queries_tsv(RAW_DIR / "data" / "news.eng.tsv")
    test_qids = set(load_queries_tsv(CANDIDATES_DIR / args.main_setting / "queries.tsv"))
    qrels = {lang: load_qrels(RAW_DIR / "data" / f"qrels.{lang}.gains.txt") for lang in LANGS}
    runs = {lang: load_ranking_trec(RAW_DIR / "runs" / f"{args.run_handle}_clir_{lang}.trec") for lang in LANGS}

    # same query order as build_candidates.py
    qids = sorted(set(queries) & set.intersection(*(set(runs[l]) for l in LANGS)), key=lambda q: (len(q), q))
    dev = {q: queries[q] for q in qids if q not in test_qids}
    build_setting(f"{args.run_handle}_allnonrel_dev_seed{args.seed}", "allnonrel", dev, qrels, runs, args.seed,
                  unjudged_nonrel=True)


if __name__ == "__main__":
    main()

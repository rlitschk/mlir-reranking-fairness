"""Two more candidate settings (Robert's idea, 04/12): pools of only relevant or only non-relevant docs.
The main setting (build_candidates.py) is the third one: mixed relevant and non-relevant, balanced.

allrel: per query and relevance label (3, then 1), the same number of relevant docs from every
  language (the minimum over languages), drawn at random, at most 33 per language. Queries with
  fewer than 2 per language are dropped. All languages have the same label distribution, so their
  mean ranks are directly comparable.
allnonrel: per language, the top 34/33/33 docs of its CLIR run that are judged non-relevant (label 0).

Same queries as the main setting; pools shuffled with a per-query seed. Same output files as
build_candidates.py, in DATA_LOCATION/candidates/fusion3_{allrel,allnonrel}_seed42/.

Usage:
    python build_setups.py
"""
import argparse
import random
import statistics

from build_candidates import lang_quotas
from common import (CANDIDATES_DIR, LANGS, RAW_DIR, load_qrels, load_queries_tsv, load_ranking_trec,
                    write_json, write_trec)

MAX_PER_LANG, MIN_PER_LANG = 33, 2


def all_relevant(qid, qrels, rng):
    picked = {lang: [] for lang in LANGS}
    for label in (3, 1):
        docs = {lang: sorted(d for d, r in qrels[lang].get(qid, {}).items() if r == label) for lang in LANGS}
        n = min(min(len(v) for v in docs.values()), MAX_PER_LANG - len(picked[LANGS[0]]))
        for lang in LANGS:
            picked[lang] += rng.sample(docs[lang], n)
    return picked if len(picked[LANGS[0]]) >= MIN_PER_LANG else None


def all_nonrelevant(qid, i, qrels, runs, unjudged_nonrel=False):
    """unjudged_nonrel: count unjudged docs as non-relevant (build_dev_setting.py)."""
    quotas = lang_quotas(100, i)
    default = 0 if unjudged_nonrel else None
    return {lang: [c["docid"] for c in runs[lang][qid]
                   if qrels[lang].get(qid, {}).get(c["docid"], default) == 0][:quotas[lang]] for lang in LANGS}


def build_setting(setting, name, queries, qrels, runs, seed, unjudged_nonrel=False):
    """Build one setting for the given queries (also used by build_dev_setting.py)."""
    out_dir = CANDIDATES_DIR / setting
    candidates, lang_mapping, qrels_cand = {}, {}, {}
    for i, qid in enumerate(queries):
        if name == "allrel":
            picked = all_relevant(qid, qrels, random.Random(f"{seed}-{qid}-{name}"))
            if picked is None:
                continue
        else:
            picked = all_nonrelevant(qid, i, qrels, runs, unjudged_nonrel)
        pool = []
        for lang, docs in picked.items():
            lang_mapping.update({d: lang for d in docs})
            pool += docs
        random.Random(f"{seed}-{qid}").shuffle(pool)
        candidates[qid] = [{"docid": d, "score": float(len(pool) - k)} for k, d in enumerate(pool)]
        qrels_cand[qid] = {d: qrels[lang_mapping[d]].get(qid, {}).get(d, 0) for d in pool}

    write_trec(candidates, out_dir / "candidates.trec", tag=f"{setting}_input")
    write_json(lang_mapping, out_dir / "lang_mapping.json")
    with open(out_dir / "qrels_candidates.txt", "w", encoding="utf-8") as f:
        for qid, docs in qrels_cand.items():
            for d, rel in docs.items():
                f.write(f"{qid} 0 {d} {rel}\n")
    with open(out_dir / "queries.tsv", "w", encoding="utf-8") as f:
        for qid in candidates:
            f.write(f"{qid}\t{queries[qid]['text']}\n")

    sizes = [len(c) for c in candidates.values()]
    stats = {"setting": setting, "n_queries": len(candidates),
             "pool_size": {"min": min(sizes), "median": statistics.median(sizes), "max": max(sizes)},
             "docs_per_lang": {lang: sum(l == lang for l in lang_mapping.values()) for lang in LANGS},
             "labels_in_pools": {r: sum(v == r for d in qrels_cand.values() for v in d.values()) for r in (0, 1, 3)}}
    write_json(stats, out_dir / "stats.json")
    print(stats)


def main():
    parser = argparse.ArgumentParser(description="Build the all-relevant and all-non-relevant settings")
    parser.add_argument("--main_setting", type=str, default="fusion3_top100_seed42")
    parser.add_argument("--run_handle", type=str, default="fusion3")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    queries = load_queries_tsv(CANDIDATES_DIR / args.main_setting / "queries.tsv")
    qrels = {lang: load_qrels(RAW_DIR / "data" / f"qrels.{lang}.gains.txt") for lang in LANGS}
    runs = {lang: load_ranking_trec(RAW_DIR / "runs" / f"{args.run_handle}_clir_{lang}.trec") for lang in LANGS}

    for name in ["allrel", "allnonrel"]:
        build_setting(f"{args.run_handle}_{name}_seed{args.seed}", name, queries, qrels, runs, args.seed)


if __name__ == "__main__":
    main()

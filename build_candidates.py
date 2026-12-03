"""Build language-balanced top-k candidate pools for MLIR reranking.

Per query (kept only if every language has a relevant doc in the qrels):
  1. take the top n/3 docs of each language's CLIR run (34/33/33, the extra slot rotates),
  2. if a language has no relevant doc among them, replace its lowest-ranked doc with its
     highest-ranked relevant doc ("forced" in stats.json),
  3. merge and shuffle with a fixed per-query seed, so the first-stage order does not leak
     language or relevance into the reranker input.

Outputs in DATA_LOCATION/candidates/<setting>/: candidates.trec (input ranking),
lang_mapping.json, qrels_candidates.txt (qrels of the pool, unjudged = 0), queries.tsv, stats.json.

Usage:
    python build_candidates.py --run_handle fusion3 --n_candidates 100 --seed 42
"""
import argparse
import random

from common import (CANDIDATES_DIR, LANGS, RAW_DIR, load_qrels, load_queries_tsv,
                    load_ranking_trec, setting_name, write_json, write_trec)


def lang_quotas(n_candidates, query_index):
    """Split n_candidates over LANGS; the remainder rotates with the query index."""
    base, rem = divmod(n_candidates, len(LANGS))
    quotas = {lang: base for lang in LANGS}
    for j in range(rem):
        quotas[LANGS[(query_index + j) % len(LANGS)]] += 1
    return quotas


def select_for_language(ranked_docids, rels, quota):
    """Top-`quota` docs of one language, forcing in one relevant doc if needed.
    Returns (selected docids, how the relevant doc got in: None | "run" | "qrels")."""
    selected = ranked_docids[:quota]
    if any(rels.get(d, 0) > 0 for d in selected):
        return selected, None

    # highest-ranked relevant doc below the cutoff
    for d in ranked_docids[quota:]:
        if rels.get(d, 0) > 0:
            return selected[:-1] + [d], "run"

    # relevant doc not retrieved at all: take the most relevant one from the qrels
    rel_docs = sorted((d for d, r in rels.items() if r > 0), key=lambda d: (-rels[d], d))
    return selected[:-1] + [rel_docs[0]], "qrels"


def main():
    parser = argparse.ArgumentParser(description="Build language-balanced candidate pools")
    parser.add_argument("--run_handle", type=str, default="fusion3")
    parser.add_argument("--n_candidates", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_queries", type=int, default=None,
                        help="Only use the first N selected queries (for a test run)")
    args = parser.parse_args()

    queries = load_queries_tsv(RAW_DIR / "data" / "news.eng.tsv")
    qrels = {lang: load_qrels(RAW_DIR / "data" / f"qrels.{lang}.gains.txt") for lang in LANGS}
    runs = {lang: load_ranking_trec(RAW_DIR / "runs" / f"{args.run_handle}_clir_{lang}.trec")
            for lang in LANGS}

    # query selection
    all_qids = sorted(set(queries) & set.intersection(*(set(runs[l]) for l in LANGS)),
                      key=lambda q: (len(q), q))
    selected_qids = [q for q in all_qids
                     if all(any(r > 0 for r in qrels[l].get(q, {}).values()) for l in LANGS)]
    if args.max_queries:
        selected_qids = selected_qids[:args.max_queries]

    setting = setting_name(args.run_handle, args.seed, args.n_candidates, args.max_queries)
    out_dir = CANDIDATES_DIR / setting

    candidates, lang_mapping, qrels_cand = {}, {}, {}
    forced = {lang: {"run": 0, "qrels": 0} for lang in LANGS}
    n_rel_in_pool = {lang: 0 for lang in LANGS}

    for i, qid in enumerate(selected_qids):
        quotas = lang_quotas(args.n_candidates, i)
        pool = []
        for lang in LANGS:
            ranked = [c["docid"] for c in runs[lang][qid]]
            rels = qrels[lang].get(qid, {})
            docs, how = select_for_language(ranked, rels, quotas[lang])
            if how:
                forced[lang][how] += 1
            for d in docs:
                assert lang_mapping.get(d, lang) == lang, f"docid {d} found in two languages"
                lang_mapping[d] = lang
                n_rel_in_pool[lang] += int(rels.get(d, 0) > 0)
            pool.extend(docs)

        # shuffle with a per-query seed (reproducible, independent of query order)
        random.Random(f"{args.seed}-{qid}").shuffle(pool)
        n = len(pool)
        candidates[qid] = [{"docid": d, "score": float(n - k)} for k, d in enumerate(pool)]

        # qrels restricted to the pool; unjudged docs are written explicitly as 0
        merged = {d: qrels[lang_mapping[d]].get(qid, {}).get(d, 0) for d in pool}
        qrels_cand[qid] = merged

    write_trec(candidates, out_dir / "candidates.trec", tag=f"{setting}_input")
    write_json(lang_mapping, out_dir / "lang_mapping.json")

    with open(out_dir / "qrels_candidates.txt", "w", encoding="utf-8") as f:
        for qid, docs in qrels_cand.items():
            for d, rel in docs.items():
                f.write(f"{qid} 0 {d} {rel}\n")

    with open(out_dir / "queries.tsv", "w", encoding="utf-8") as f:
        for qid in selected_qids:
            f.write(f"{qid}\t{queries[qid]['text']}\n")

    rel_levels = sorted({r for docs in qrels_cand.values() for r in docs.values()})
    stats = {
        "run_handle": args.run_handle,
        "n_candidates": args.n_candidates,
        "seed": args.seed,
        "n_queries_total": len(all_qids),
        "n_queries_selected": len(selected_qids),
        "relevance_levels_in_pools": rel_levels,
        "relevant_docs_in_pools_per_lang": n_rel_in_pool,
        "forced_relevant_docs_per_lang": forced,
    }
    write_json(stats, out_dir / "stats.json")
    print(stats)
    print(f"Candidate pools saved to {out_dir}")


if __name__ == "__main__":
    main()

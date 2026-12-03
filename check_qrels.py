"""Sanity check of the NeuCLIRBench qrels (not part of the pipeline): relevant docs per topic
and language, overlap of our selected queries with the 105 MLIR topics, topic-ID ranges.

Usage:
    python check_qrels.py --setting fusion3_top100_seed42
"""
import argparse
from collections import Counter

from common import CANDIDATES_DIR, LANGS, RAW_DIR, load_qrels, load_queries_tsv


def n_rel(docs):
    return sum(1 for r in docs.values() if r > 0)


def id_bucket(qid):
    try:
        q = int(qid)
    except ValueError:
        return "non-numeric"
    if q < 200:
        return "0-199"
    if q < 300:
        return "200-299"
    return "300+"


def main():
    parser = argparse.ArgumentParser(description="Check NeuCLIRBench qrels")
    parser.add_argument("--setting", type=str, default="fusion3_top100_seed42")
    args = parser.parse_args()

    queries = load_queries_tsv(RAW_DIR / "data" / "news.eng.tsv")
    qrels = {lang: load_qrels(RAW_DIR / "data" / f"qrels.{lang}.gains.txt") for lang in LANGS}
    mlir = load_qrels(RAW_DIR / "data" / "qrels.mlir.gains.txt")
    print(f"English queries in news.eng.tsv: {len(queries)}\n")

    print("== 1. Per-language qrels ==")
    for lang in LANGS:
        counts = {q: n_rel(d) for q, d in qrels[lang].items()}
        judged = {q: len(d) for q, d in qrels[lang].items()}
        c = Counter(counts.values())
        print(f"[{lang}] topics: {len(counts)} | relevant docs per topic: "
              f"min {min(counts.values())}, median {sorted(counts.values())[len(counts)//2]}, "
              f"max {max(counts.values())} | topics with 0/1/2 relevant: {c[0]}/{c[1]}/{c[2]} | "
              f"judged docs per topic: min {min(judged.values())}, max {max(judged.values())}")
        levels = Counter(r for d in qrels[lang].values() for r in d.values())
        print(f"       relevance levels: {dict(sorted(levels.items()))}")

    print("\n== 2. Topics across languages ==")
    sets = {lang: set(qrels[lang]) for lang in LANGS}
    all3 = set.intersection(*sets.values())
    any_lang = set.union(*sets.values())
    print(f"topics in any per-language qrels: {len(any_lang)}")
    print(f"topics in all three per-language qrels: {len(all3)}")
    print(f"topics in MLIR qrels: {len(mlir)}")
    print(f"MLIR topics missing from some per-language qrels: {len(set(mlir) - all3)}")
    print(f"English queries not in any qrels: {len(set(queries) - any_lang - set(mlir))}")

    print("\n== 3. Our selected queries ==")
    sel = list(load_queries_tsv(CANDIDATES_DIR / args.setting / "queries.tsv"))
    print(f"selected: {len(sel)} | in MLIR qrels: {sum(q in mlir for q in sel)} | "
          f"not in MLIR qrels: {[q for q in sel if q not in mlir]}")
    for lang in LANGS:
        vals = [n_rel(qrels[lang].get(q, {})) for q in sel]
        c = Counter(vals)
        print(f"[{lang}] relevant docs per selected query: min {min(vals)}, "
              f"mean {sum(vals)/len(vals):.1f} | queries with 1/2 relevant: {c[1]}/{c[2]}")
    mlir_not_sel = [q for q in mlir if q not in sel]
    print(f"MLIR topics we dropped: {len(mlir_not_sel)}")
    for q in mlir_not_sel:
        print(f"   {q}: relevant per lang " +
              ", ".join(f"{l}={n_rel(qrels[l].get(q, {})) if q in qrels[l] else 'not in qrels'}"
                        for l in LANGS))

    print("\n== 4. Topic-ID ranges ==")
    print(f"selected:   {dict(Counter(id_bucket(q) for q in sel))}")
    print(f"MLIR:       {dict(Counter(id_bucket(q) for q in mlir))}")
    print(f"all English queries: {dict(Counter(id_bucket(q) for q in queries))}")


if __name__ == "__main__":
    main()

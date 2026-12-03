"""Supplementary analysis: fairness of the public NeuCLIRBench MLIR reranking runs.

Realistic setting (no GPU): the rerankers in NeuCLIRBench rerank the fusion3 top 100 in
fusion order, so the input is neither language-balanced nor shuffled. Read the change from
the fusion input to each reranker, not the absolute values. Same queries, qrels restriction
(to each query's top-100 pool, unjudged = 0) and measures as evaluate.py.

Usage:
    python evaluate_public_runs.py --setting fusion3_top100_seed42
"""
import argparse
import gzip
import re

from huggingface_hub import hf_hub_download

from common import (CANDIDATES_DIR, DATA_LOCATION, HF_BENCH, HF_DOCS, LANGS, RAW_DIR, load_qrels,
                    load_queries_tsv, load_ranking_trec, read_json, write_json, write_trec)
from evaluate import evaluate, mean_rank_relevant, parse_weights

RUNS = {"fusion3": "input (fusion3)", "rankzephyr": "RankZephyr 7B", "firstqwen": "FIRST Qwen3 8B",
        "rq32b": "RankQwen-32B", "qwq": "Rank-K (QwQ)"}
OUT_DIR = DATA_LOCATION / "neuclirbench_runs"


def language_mapping(docids):
    """docid -> language: from per-language qrels and CLIR runs, the rest from NeuCLIR-1."""
    mapping = {}
    for lang in LANGS:
        for docs in load_qrels(RAW_DIR / "data" / f"qrels.{lang}.gains.txt").values():
            mapping.update({d: lang for d in docs if d in docids})
        for cands in load_ranking_trec(RAW_DIR / "runs" / f"fusion3_clir_{lang}.trec").values():
            mapping.update({c["docid"]: lang for c in cands if c["docid"] in docids})

    missing = docids - set(mapping)
    id_pattern = re.compile(r'"id":\s*"([^"]+)"')
    for lang in LANGS:
        if not missing:
            break
        print(f"[{lang}] looking up {len(missing)} docs in NeuCLIR-1 ...")
        path = hf_hub_download(repo_id=HF_DOCS, repo_type="dataset",
                               filename=f"data/{lang}-00000-of-00001.jsonl.gz")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                docid = id_pattern.search(line).group(1)
                if docid in missing:
                    mapping[docid] = lang
                    missing.discard(docid)
    return mapping


def main():
    parser = argparse.ArgumentParser(description="Evaluate public NeuCLIRBench MLIR runs")
    parser.add_argument("--setting", type=str, default="fusion3_top100_seed42",
                        help="Candidate setting whose queries are used")
    parser.add_argument("--weights", type=str, default="0:0,1:0.5,3:0.5")
    args = parser.parse_args()

    qids = set(load_queries_tsv(CANDIDATES_DIR / args.setting / "queries.tsv"))
    runs = {}
    for handle in RUNS:
        try:
            path = hf_hub_download(repo_id=HF_BENCH, repo_type="dataset", filename=f"runs/{handle}_mlir_na.trec")
        except Exception:
            print(f"runs/{handle}_mlir_na.trec not found, skipped")
            continue
        runs[handle] = {q: c for q, c in load_ranking_trec(path).items() if q in qids}

    # pool = fusion3 top 100; the rerankers only reorder it
    pool = {q: [c["docid"] for c in cands[:100]] for q, cands in runs["fusion3"].items()}
    lang_path = OUT_DIR / "lang_mapping.json"
    if lang_path.exists():
        lang_mapping = read_json(lang_path)
    else:
        lang_mapping = language_mapping({d for docs in pool.values() for d in docs})
        write_json(lang_mapping, lang_path)
    n_unmapped = sum(d not in lang_mapping for docs in pool.values() for d in docs)
    print(f"pool docs without language (dropped): {n_unmapped}")
    pool = {q: [d for d in docs if d in lang_mapping] for q, docs in pool.items()}

    for handle in runs:
        runs[handle] = {q: [c for c in runs[handle].get(q, []) if c["docid"] in set(pool[q])] for q in pool}

    # per-language qrels, as for the main experiment: the MLIR qrels miss some of our queries
    qrels_all = {}
    for lang in LANGS:
        for q, docs in load_qrels(RAW_DIR / "data" / f"qrels.{lang}.gains.txt").items():
            qrels_all.setdefault(q, {}).update(docs)
    qrels_path = OUT_DIR / "qrels_pool.txt"
    with open(qrels_path, "w", encoding="utf-8") as f:
        for q, docs in pool.items():
            for d in docs:
                f.write(f"{q} 0 {d} {qrels_all.get(q, {}).get(d, 0)}\n")

    rel_per_lang = {lang: sum(qrels_all.get(q, {}).get(d, 0) > 0 and lang_mapping[d] == lang
                              for q, docs in pool.items() for d in docs) for lang in LANGS}
    share = {lang: round(sum(lang_mapping[d] == lang for docs in pool.values() for d in docs)
                         / sum(len(docs) for docs in pool.values()), 3) for lang in LANGS}
    print(f"queries: {len(pool)} | pool share per language: {share} | relevant docs in pools: {rel_per_lang}")

    weights = parse_weights(args.weights)
    qrels = load_qrels(qrels_path)
    header = ["run", "n_queries", "PEER@100", "PEER@20", "nDCG@20"] + \
             [f"mean_rank_rel_{lang}" for lang in LANGS] + ["n_nan_PEER@100", "n_nan_PEER@20"]
    rows = [header]
    for handle in runs:
        name = RUNS[handle]
        run_path = OUT_DIR / f"{handle}_mlir_pool.trec"
        write_trec(runs[handle], run_path, tag=handle)
        s = evaluate(run_path, qrels_path, lang_mapping, weights)
        mr = mean_rank_relevant(run_path, qrels, lang_mapping)
        rows.append([name, str(s["n_queries"]), f"{s['PEER@100']:.4f}", f"{s['PEER@20']:.4f}",
                     f"{s['nDCG@20']:.4f}"] + [str(mr[lang]) for lang in LANGS]
                    + [str(s["n_nan_PEER@100"]), str(s["n_nan_PEER@20"])])

    out_path = DATA_LOCATION / "results" / "results_neuclirbench_runs.tsv"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join("\t".join(r) for r in rows) + "\n")
    print("\n".join("\t".join(r) for r in rows))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

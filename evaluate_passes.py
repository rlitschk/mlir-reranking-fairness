"""PEER and nDCG@20 after every pass of a pairwise run, without reranking again.

A pair is swapped iff its averaged P(upper) < 0.5, so the ranking after each pass is recovered
from mlir.trec by undoing the swaps in comparisons.jsonl backwards. pass_00 must equal the
reranker input (checked). Writes passes/pass_XX.trec and passes/passes.tsv next to mlir.trec.

Usage:
    python evaluate_passes.py --setting fusion3_top100_seed42 --model qwen3_8b
"""
import argparse
import json
from collections import defaultdict

from common import (CANDIDATES_DIR, PAIRWISE_MODELS, input_dir, load_ranking_trec, ranking_path,
                    read_json, write_trec)
from evaluate import evaluate, parse_weights


def replay(run_dir):
    """{pass k: {qid: [docid]}}, k = 0 (input) ... n (final)."""
    rankings = {q: [c["docid"] for c in cands] for q, cands in load_ranking_trec(run_dir / "mlir.trec").items()}
    by_pass = defaultdict(list)
    with open(run_dir / "comparisons.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            by_pass[c["pass"]].append(c)
    n = max(by_pass) + 1
    states = {n: {q: r[:] for q, r in rankings.items()}}
    for p in range(n - 1, -1, -1):
        for c in reversed(by_pass[p]):
            r, pos = rankings[c["qid"]], c["pos"]
            swapped = (c["p_upper_first"] + c["p_upper_second"]) / 2 < 0.5
            assert (r[pos], r[pos + 1]) == ((c["lower"], c["upper"]) if swapped else (c["upper"], c["lower"])), c
            r[pos], r[pos + 1] = c["upper"], c["lower"]
        states[p] = {q: r[:] for q, r in rankings.items()}
    return states


def main():
    parser = argparse.ArgumentParser(description="Evaluate a pairwise run after every pass")
    parser.add_argument("--setting", type=str, required=True)
    parser.add_argument("--model", type=str, required=True, choices=list(PAIRWISE_MODELS))
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--weights", type=str, default="0:0,1:0.5,3:0.5")
    args = parser.parse_args()

    cand_dir = CANDIDATES_DIR / args.setting
    lang_mapping = read_json(cand_dir / "lang_mapping.json")
    weights = parse_weights(args.weights)
    run_dir = ranking_path(args.setting, args.max_tokens, args.model).parent
    out_dir = run_dir / "passes"

    states = replay(run_dir)
    with open(input_dir(args.setting, args.max_tokens, args.model) / "mlir.jsonl", "r", encoding="utf-8") as f:
        inputs = {r["query"]["qid"]: [c["docid"] for c in r["candidates"]] for r in map(json.loads, f)}
    assert states[0] == inputs, "replayed pass 0 differs from the reranker input"

    rows = []
    for k, rankings in sorted(states.items()):
        path = out_dir / f"pass_{k:02d}.trec"
        write_trec({q: [{"docid": d, "score": float(len(r) - i)} for i, d in enumerate(r)]
                    for q, r in rankings.items()}, path, tag=f"{args.model}_pass{k}")
        s = evaluate(path, cand_dir / "qrels_candidates.txt", lang_mapping, weights)
        rows.append(f"{k}\t{s['PEER@100']:.4f}\t{s['PEER@20']:.4f}\t{s['nDCG@20']:.4f}")
        print(rows[-1])

    with open(out_dir / "passes.tsv", "w", encoding="utf-8") as f:
        f.write("pass\tPEER@100\tPEER@20\tnDCG@20\n" + "\n".join(rows) + "\n")
    print(f"Saved to {out_dir / 'passes.tsv'}")


if __name__ == "__main__":
    main()

"""Compare runs of one model in all three settings with the measures of select_steering.py (no GPU): nDCG@20,
exposure fairness per language pair (DTR; DP in the all-non-relevant setting; Singh & Joachims, 2018) with 95%
bootstrap intervals, the fairness deviation, and the mean normalised rank per language. The first run is the
reference (paired t-test on nDCG@20, paired bootstrap on the deviation). Settings without the runs are skipped.

Usage:
    python evaluate_runs.py --model first_qwen3_8b --runs first_qwen3_8b first_qwen3_8b_round3 first_qwen3_8b_round2 first_qwen3_8b_round1
    python evaluate_runs.py --model qwen3_8b --runs qwen3_8b qwen3_8b_equal
"""
import argparse

from common import ALL_MODELS, CANDIDATES_DIR, DATA_LOCATION, ranking_path, read_json
from select_steering import ALLREL, HEADER, MAIN, PARITY, load_run, report


def main():
    parser = argparse.ArgumentParser(description="Effectiveness and exposure fairness of several runs")
    parser.add_argument("--model", type=str, required=True, choices=list(ALL_MODELS))
    parser.add_argument("--runs", type=str, nargs="+", required=True, help="Run names; the first is the reference")
    parser.add_argument("--max_tokens", type=int, default=128)
    args = parser.parse_args()

    rows = [HEADER]
    for setting in [MAIN, ALLREL, PARITY]:
        cand_dir = CANDIDATES_DIR / setting
        paths = {n: ranking_path(setting, args.max_tokens, args.model, n) for n in args.runs}
        missing = [n for n, p in paths.items() if not p.exists()]
        if missing:
            print(f"{setting}: missing {missing}, skipped")
            continue
        lang_mapping = read_json(cand_dir / "lang_mapping.json")
        paths["input (shuffled)"] = cand_dir / "candidates.trec"
        runs = {n: load_run(p, cand_dir / "qrels_candidates.txt", lang_mapping) for n, p in paths.items()}
        rows += report(setting, runs, ["input (shuffled)"] + args.runs, args.runs[0])

    table = "\n".join("\t".join(r) for r in rows) + "\n"
    print(table)
    out_path = DATA_LOCATION / "results" / f"eval_runs_{args.runs[-1]}.tsv"
    out_path.write_text(table, encoding="utf-8")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()

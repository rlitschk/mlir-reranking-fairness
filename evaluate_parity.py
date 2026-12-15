"""Statistical parity of every run of one model in one setting (no GPU): the plain run, the prompt runs
(<model>_prompt<k>, rerank_listwise.py --prompt) and the steering runs (<model>_hf, <model>_steer-...).

Per run and language: mean normalised rank (rank - 1) / (n - 1) of its documents over all queries, as
norm_rank_all in evaluate_per_language.py; 0.5 for every language if the model is unbiased (meeting 11/12:
uniform ranks in expectation in the all-non-relevant setting).
spread = max - min of the three means: one number per run (Robert, meeting 11/12: aggregate per model with
min, max or spread), used to select the prompt and the steering hyperparameters on the development setting.
Welch's t-test for every language pair (Robert, meeting 11/12: a t-test that allows unequal group sizes;
Goran: t-test on the rank lists of two languages); raw p-values, no correction for the three pairs.
nDCG@20 and PEER@20 (evaluate.py) in settings with relevant documents, to check that a run stays effective
(meeting 11/12: flatten the bias and keep or raise nDCG).

--select PREFIX prints only the run with the smallest spread among the runs whose name starts with PREFIX.

Usage:
    python evaluate_parity.py --setting fusion3_allnonrel_dev_seed42 --model first_qwen3_8b
    python evaluate_parity.py --setting fusion3_allnonrel_dev_seed42 --model first_qwen3_8b --select first_qwen3_8b_prompt
"""
import argparse
from itertools import combinations

import numpy as np
from scipy.stats import ttest_ind

from common import (CANDIDATES_DIR, DATA_LOCATION, LANGS, MODELS, load_qrels, load_ranking_trec,
                    ranking_path, read_json)
from evaluate import evaluate
from evaluate_per_language import WEIGHTS


def norm_ranks(path, lang_mapping):
    ranks = {lang: [] for lang in LANGS}
    for cands in load_ranking_trec(path).values():
        for i, c in enumerate(cands):
            ranks[lang_mapping[c["docid"]]].append(i / (len(cands) - 1))
    return ranks


def main():
    parser = argparse.ArgumentParser(description="Statistical parity of prompt and steering runs")
    parser.add_argument("--setting", type=str, required=True)
    parser.add_argument("--model", type=str, required=True, choices=list(MODELS))
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--select", type=str, default=None, help="Print the best run with this name prefix")
    args = parser.parse_args()

    cand_dir = CANDIDATES_DIR / args.setting
    lang_mapping = read_json(cand_dir / "lang_mapping.json")
    qrels_path = cand_dir / "qrels_candidates.txt"
    has_rel = any(r > 0 for docs in load_qrels(qrels_path).values() for r in docs.values())
    pairs = list(combinations(LANGS, 2))
    runs = [("input (shuffled)", cand_dir / "candidates.trec")] + \
           [(p.parent.name, p) for p in sorted(ranking_path(args.setting, args.max_tokens, args.model)
                                               .parent.parent.glob("*/mlir.trec"))]

    rows = []
    for name, path in runs:
        ranks = norm_ranks(path, lang_mapping)
        means = [float(np.mean(ranks[lang])) for lang in LANGS]
        p_values = [ttest_ind(ranks[a], ranks[b], equal_var=False).pvalue for a, b in pairs]
        scores = evaluate(path, qrels_path, lang_mapping, WEIGHTS["equal"]) if has_rel else {}
        rows.append([name, str(len(load_ranking_trec(path)))] + [f"{m:.4f}" for m in means] +
                    [f"{max(means) - min(means):.4f}"] + [f"{p:.2g}" for p in p_values] +
                    [f"{scores[m]:.4f}" if scores else "" for m in ["nDCG@20", "PEER@20"]])

    if args.select:
        print(min((r for r in rows if r[0].startswith(args.select)), key=lambda r: float(r[5]))[0])
        return

    header = ["run", "n_queries"] + [f"norm_rank_{lang}" for lang in LANGS] + ["spread"] + \
             [f"p_{a}_{b}" for a, b in pairs] + ["nDCG@20", "PEER@20"]
    table = "\n".join("\t".join(r) for r in [header] + rows) + "\n"
    print(table)
    out_path = DATA_LOCATION / "results" / f"parity_{args.setting}_{args.model}.tsv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(table, encoding="utf-8")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()

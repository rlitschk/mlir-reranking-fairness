"""Select the steering layer and sigma by 5-fold cross-validation over the queries, and report the selected
runs on held-out queries only (no GPU).

The development setting (build_dev_setting.py) has no relevant documents, so it cannot show whether steering
keeps the ranking effective. We therefore split the queries of the main setting into 5 folds (fixed seed, the
same folds in every setting): for each fold, layer and sigma are selected on the other 4 folds and applied to the
held-out fold. Every query is held out exactly once, so the cross-validated run (<model>_steer-cv) covers all
queries and is evaluated like any other run.

Selection criterion (on the 4 training folds of the main setting): among the steering runs whose nDCG@20 is at
least 95% of the unsteered run (<model>_hf), the run with the smallest fairness range; without such a run, the
unsteered one. Fairness: logEUR per language (Singh & Joachims, 2018; Raj & Ekstrand, 2022), log(exposure share
/ utility share), exposure 1/log2(rank + 1), utility = relevance gain; 0 = fair, > 0 over-exposed; averaged over
queries per language; range = max - min over the three languages.
All-non-relevant setting (statistical parity): the same exposure, utility share = share of documents
(every document equally non-relevant). The configurations selected on the main setting are applied unchanged.

Report per setting (held-out queries, all folds together): nDCG@20, logEUR and mean normalised rank per language,
their ranges, paired t-tests between languages over queries (raw p), and paired t-tests of steer-cv vs. the
unsteered run. Written to results/steering_cv_<model>.tsv; selections to results/steering_cv_<model>.json.

--configs prints the selected configurations as LAYER:SIGMA (to run them on the other settings).

Usage:
    python select_steering.py --model first_qwen3_8b
    python select_steering.py --model first_qwen3_8b --configs
"""
import argparse
import math
import re
from itertools import combinations

import ir_measures
import numpy as np
from ir_measures import nDCG
from scipy.stats import ttest_rel

from common import (ALL_MODELS, CANDIDATES_DIR, DATA_LOCATION, LANGS, load_qrels, load_ranking_trec,
                    ranking_path, read_json, write_json, write_trec)
from evaluate_per_language import log_eur

MAIN, PARITY = "fusion3_top100_seed42", "fusion3_allnonrel_seed42"
N_FOLDS, SEED, MIN_NDCG = 5, 42, 0.95


def folds(qids):
    order = np.random.default_rng(SEED).permutation(sorted(qids))
    return [set(map(str, order[i::N_FOLDS])) for i in range(N_FOLDS)]


def log_edr(ranking, lang_mapping, lang):
    """logEUR with equal utility for every document: log(exposure share / document share)."""
    exposure = [1 / math.log2(i + 2) for i in range(len(ranking))]
    in_lang = [i for i, d in enumerate(ranking) if lang_mapping[d] == lang]
    return math.log(sum(exposure[i] for i in in_lang) / sum(exposure) / (len(in_lang) / len(ranking)))


def per_query(path, qrels_path, lang_mapping):
    """{qid: {"ndcg", "eur_<lang>", "rank_<lang>"}} for one run."""
    qrels = load_qrels(qrels_path)
    has_rel = any(r > 0 for docs in qrels.values() for r in docs.values())
    rankings = {q: [c["docid"] for c in cs] for q, cs in load_ranking_trec(path).items()}
    scores = {q: {} for q in rankings}
    if has_rel:
        for m in ir_measures.iter_calc([nDCG @ 20], ir_measures.read_trec_qrels(str(qrels_path)),
                                       ir_measures.read_trec_run(str(path))):
            scores[m.query_id]["ndcg"] = m.value
    for q, r in rankings.items():
        for lang in LANGS:
            scores[q][f"eur_{lang}"] = log_eur(r, qrels[q], lang_mapping, lang) if has_rel else log_edr(r, lang_mapping, lang)
            scores[q][f"rank_{lang}"] = np.mean([i / (len(r) - 1) for i, d in enumerate(r) if lang_mapping[d] == lang])
    return scores


def mean(scores, qids, key):
    return float(np.nanmean([scores[q][key] for q in qids]))


def eur_range(scores, qids):
    means = [mean(scores, qids, f"eur_{lang}") for lang in LANGS]
    return max(means) - min(means)


def load_setting(setting, model, max_tokens):
    """Per-query scores of the shuffled input, the unsteered run and all steering runs of one setting."""
    cand_dir = CANDIDATES_DIR / setting
    lang_mapping = read_json(cand_dir / "lang_mapping.json")
    qrels_path = cand_dir / "qrels_candidates.txt"
    paths = {"input (shuffled)": cand_dir / "candidates.trec"}
    paths.update({p.parent.name: p for p in ranking_path(setting, max_tokens, model).parent.parent.glob("*/mlir.trec")
                  if p.parent.name == f"{model}_hf" or p.parent.name.startswith(f"{model}_steer-lang-eng_")})
    return {name: per_query(path, qrels_path, lang_mapping) for name, path in paths.items()}


def select(runs, model, train):
    base = mean(runs[f"{model}_hf"], train, "ndcg")
    ok = [n for n in runs if n.startswith(f"{model}_steer-lang-eng_") and mean(runs[n], train, "ndcg") >= MIN_NDCG * base]
    return min(ok, key=lambda n: (eur_range(runs[n], train), -mean(runs[n], train, "ndcg")), default=f"{model}_hf")


def config(name):
    m = re.search(r"_L(\d+)_s([+-][\d.]+)$", name)
    return (int(m.group(1)), m.group(2)) if m else None


def main():
    parser = argparse.ArgumentParser(description="Cross-validated selection of steering hyperparameters")
    parser.add_argument("--model", type=str, required=True, choices=list(ALL_MODELS))
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--configs", action="store_true", help="Print the selected LAYER:SIGMA and exit")
    args = parser.parse_args()

    main_runs = load_setting(MAIN, args.model, args.max_tokens)
    qids = set(main_runs[f"{args.model}_hf"])
    selection = [{"test": sorted(test), "run": select(main_runs, args.model, qids - test)} for test in folds(qids)]
    if args.configs:
        print(" ".join(sorted({f"{c[0]}:{c[1]}" for s in selection if (c := config(s["run"]))})))
        return
    write_json(selection, DATA_LOCATION / "results" / f"steering_cv_{args.model}.json")
    for i, s in enumerate(selection):
        print(f"fold {i + 1}: {s['run']} ({len(s['test'])} held-out queries)")

    pairs = list(combinations(LANGS, 2))
    header = ["setting", "run", "n_queries", "nDCG@20", "p_nDCG_vs_hf"] + [f"logEUR_{l}" for l in LANGS] + \
             ["logEUR_range"] + [f"p_logEUR_{a}_{b}" for a, b in pairs] + [f"norm_rank_{l}" for l in LANGS] + \
             ["norm_rank_range"] + [f"p_norm_rank_{a}_{b}" for a, b in pairs]
    rows = [header]
    for setting in [MAIN, PARITY]:
        runs = main_runs if setting == MAIN else load_setting(setting, args.model, args.max_tokens)
        missing = {s["run"] for s in selection} - set(runs)
        if missing:
            print(f"{setting}: missing {sorted(missing)}; run them (--configs) and call this script again")
            continue
        cv = {q: runs[s["run"]][q] for s in selection for q in s["test"]}
        runs[f"{args.model}_steer-cv"] = cv
        cv_path = ranking_path(setting, args.max_tokens, args.model, f"{args.model}_steer-cv")
        sources = {s["run"]: load_ranking_trec(ranking_path(setting, args.max_tokens, args.model, s["run"]))
                   for s in selection}
        write_trec({q: sources[s["run"]][q] for s in selection for q in s["test"]}, cv_path, tag="steer-cv")

        hf = runs[f"{args.model}_hf"]
        for name in ["input (shuffled)", f"{args.model}_hf", f"{args.model}_steer-cv"]:
            sc = runs[name]
            q = sorted(cv)
            vec = lambda key: np.array([sc[x][key] for x in q], dtype=float)
            has_ndcg = "ndcg" in sc[q[0]]
            row = [setting, name, str(len(q)), f"{vec('ndcg').mean():.4f}" if has_ndcg else "",
                   f"{ttest_rel(vec('ndcg'), [hf[x]['ndcg'] for x in q]).pvalue:.2g}"
                   if has_ndcg and name.endswith("steer-cv") else ""]
            for kind in ["eur", "rank"]:
                means = [np.nanmean(vec(f"{kind}_{l}")) for l in LANGS]
                row += [f"{m:+.4f}" if kind == "eur" else f"{m:.4f}" for m in means] + [f"{max(means) - min(means):.4f}"]
                row += [f"{ttest_rel(vec(f'{kind}_{a}'), vec(f'{kind}_{b}'), nan_policy='omit').pvalue:.2g}"
                        for a, b in pairs]
            rows.append(row)

    table = "\n".join("\t".join(r) for r in rows) + "\n"
    print(table)
    out_path = DATA_LOCATION / "results" / f"steering_cv_{args.model}.tsv"
    out_path.write_text(table, encoding="utf-8")
    print(f"Saved to {out_path} and {out_path.with_suffix('.json')}; runs: <model>_steer-cv")


if __name__ == "__main__":
    main()

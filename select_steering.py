"""Select the steering layer and sigma by 5-fold cross-validation over the queries, and report the selected
runs on held-out queries only, in all three settings (no GPU).

Folds: the development setting (build_dev_setting.py) has no relevant documents, so it cannot show whether
steering keeps the ranking effective. We split the 89 queries of the realistic setting into 5 folds (fixed seed;
the same folds in every setting): for each fold, layer and sigma are selected on the other 4 folds and applied to
the held-out fold. Every query is held out exactly once; the cross-validated run (<model>_steer-cv) covers all
queries and is evaluated like any other run. The controlled settings (all relevant, all non-relevant) are not
used for selection: the configurations selected on the realistic setting are applied to them unchanged.

Exposure fairness as in Singh & Joachims (2018), for every pair of languages (their constraints "may be defined
for each pair of groups"):
  - exposure of a document at rank j: v_j = 1 / log2(1 + j) (as in DCG); group exposure = mean over its documents
  - utility of a document: relevance normalised to [0, 1] (NeuCLIR gain / 3); group utility = mean over its documents
  - DP  = Exposure(A) / Exposure(B): demographic parity, ignores relevance (all-non-relevant setting)
  - DTR = (Exposure(A) / U(A)) / (Exposure(B) / U(B)): disparate treatment ratio (EUR in Raj & Ekstrand, 2022);
    realistic and all-relevant settings. DTR = DP when both groups have the same utility.
  1 = fair, > 1 = language A over-exposed. Over queries: exposure and utility are averaged over queries first and
  the ratio is taken last (expectation over the query distribution, Raj & Ekstrand, 2022).
  95% confidence intervals: percentile bootstrap over queries (1000 resamples).
Selection (on the 4 training folds of the realistic setting): among the steering runs whose nDCG@20 is at least 95%
of the unsteered run (<model>_hf), the run with the smallest deviation from fairness, max over the language pairs
of max(DTR, 1 / DTR); without such a run, the unsteered one.

Report per setting (held-out queries, all folds together): nDCG@20 (paired t-test vs. the unsteered run), the ratio
of every language pair with its 95% CI, the deviation with its 95% CI and the share of paired bootstrap samples
in which steer-cv deviates at least as much as the unsteered run, and the mean normalised rank per language. Written to results/steering_cv_<model>.tsv;
selections to results/steering_cv_<model>.json.

--configs prints the selected configurations as LAYER:SIGMA (to run them on the controlled settings).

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

MAIN, ALLREL, PARITY = "fusion3_top100_seed42", "fusion3_allrel_seed42", "fusion3_allnonrel_seed42"
N_FOLDS, SEED, MIN_NDCG, N_BOOT, MAX_GAIN = 5, 42, 0.95, 1000, 3
PAIRS = list(combinations(LANGS, 2))


def folds(qids):
    order = np.random.default_rng(SEED).permutation(sorted(qids))
    return [set(map(str, order[i::N_FOLDS])) for i in range(N_FOLDS)]


def load_run(path, qrels_path, lang_mapping):
    """Per query: nDCG@20, and mean exposure and mean utility of each language's documents (Singh & Joachims)."""
    qrels = load_qrels(qrels_path)
    has_rel = any(r > 0 for docs in qrels.values() for r in docs.values())
    rankings = {q: [c["docid"] for c in cs] for q, cs in load_ranking_trec(path).items()}
    run = {q: {} for q in rankings}
    if has_rel:
        for m in ir_measures.iter_calc([nDCG @ 20], ir_measures.read_trec_qrels(str(qrels_path)),
                                       ir_measures.read_trec_run(str(path))):
            run[m.query_id]["ndcg"] = m.value
    for q, r in rankings.items():
        for lang in LANGS:
            docs = [(j, d) for j, d in enumerate(r, start=1) if lang_mapping[d] == lang]
            run[q][f"exp_{lang}"] = np.mean([1 / math.log2(1 + j) for j, _ in docs])
            run[q][f"util_{lang}"] = np.mean([qrels[q].get(d, 0) / MAX_GAIN for _, d in docs])
            run[q][f"rank_{lang}"] = np.mean([(j - 1) / (len(r) - 1) for j, _ in docs])
    return run


def ratios(run, qids, measure):
    """DP or DTR of every language pair, exposure and utility averaged over qids before the ratio."""
    m = {k: np.mean([run[q][k] for q in qids]) for k in run[qids[0]] if k[:4] in ("exp_", "util")}
    per_lang = {l: m[f"exp_{l}"] / m[f"util_{l}"] if measure == "DTR" else m[f"exp_{l}"] for l in LANGS}
    return [per_lang[a] / per_lang[b] for a, b in PAIRS]


def deviation(r):
    return max(max(x, 1 / x) for x in r)


def mean_ndcg(run, qids):
    return float(np.mean([run[q]["ndcg"] for q in qids]))


def load_setting(setting, model, max_tokens):
    """Shuffled input, unsteered run and all steering runs of one setting."""
    cand_dir = CANDIDATES_DIR / setting
    lang_mapping = read_json(cand_dir / "lang_mapping.json")
    qrels_path = cand_dir / "qrels_candidates.txt"
    paths = {"input (shuffled)": cand_dir / "candidates.trec"}
    paths.update({p.parent.name: p for p in ranking_path(setting, max_tokens, model).parent.parent.glob("*/mlir.trec")
                  if p.parent.name == f"{model}_hf" or p.parent.name.startswith(f"{model}_steer-lang-eng_")})
    return {name: load_run(path, qrels_path, lang_mapping) for name, path in paths.items()}


def select(runs, model, train):
    train = sorted(train)
    base = mean_ndcg(runs[f"{model}_hf"], train)
    ok = [n for n in runs if n.startswith(f"{model}_steer-lang-eng_") and mean_ndcg(runs[n], train) >= MIN_NDCG * base]
    return min(ok, key=lambda n: (deviation(ratios(runs[n], train, "DTR")), -mean_ndcg(runs[n], train)),
               default=f"{model}_hf")


HEADER = ["setting", "measure", "run", "n_queries", "nDCG@20", "p_nDCG_vs_ref"] + \
         [f"{a}/{b} [95% CI]" for a, b in PAIRS] + ["deviation [95% CI]", "p_deviation_vs_ref"] + \
         [f"norm_rank_{l}" for l in LANGS]


def report(setting, runs, names, ref):
    """Rows of HEADER for the runs `names` of one setting, compared with the run `ref` on the same queries."""
    measure = "DP" if setting == PARITY else "DTR"
    q = sorted(runs[ref])
    rng = np.random.default_rng(SEED)
    boot = [list(rng.choice(q, len(q))) for _ in range(N_BOOT)]
    dev_ref = np.array([deviation(ratios(runs[ref], b, measure)) for b in boot])
    ci = lambda x: f"[{np.percentile(x, 2.5):.3f}, {np.percentile(x, 97.5):.3f}]"
    rows = []
    for name in names:
        run = runs[name]
        has_ndcg = "ndcg" in run[q[0]]
        point, samples = ratios(run, q, measure), np.array([ratios(run, b, measure) for b in boot])
        dev = np.array([deviation(x) for x in samples])
        rows.append([setting, measure, name, str(len(q)),
                     f"{mean_ndcg(run, q):.4f}" if has_ndcg else "",
                     f"{ttest_rel([run[x]['ndcg'] for x in q], [runs[ref][x]['ndcg'] for x in q]).pvalue:.2g}"
                     if has_ndcg and name not in (ref, "input (shuffled)") else ""] +
                    [f"{v:.3f} {ci(samples[:, i])}" for i, v in enumerate(point)] +
                    [f"{deviation(point):.3f} {ci(dev)}",
                     f"{np.mean(dev >= dev_ref):.3f}" if name not in (ref, "input (shuffled)") else ""] +
                    [f"{np.mean([run[x][f'rank_{l}'] for x in q]):.4f}" for l in LANGS])
    return rows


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

    rows = [HEADER]
    for setting in [MAIN, ALLREL, PARITY]:
        runs = main_runs if setting == MAIN else load_setting(setting, args.model, args.max_tokens)
        missing = {s["run"] for s in selection} - set(runs)
        if missing:
            print(f"{setting}: missing {sorted(missing)}; run them (--configs) and call this script again")
            continue
        q_set = set(runs[f"{args.model}_hf"])
        cv_sel = [(s["run"], [q for q in s["test"] if q in q_set]) for s in selection]   # all relevant: 85 of 89
        runs[f"{args.model}_steer-cv"] = {q: runs[name][q] for name, test in cv_sel for q in test}
        sources = {name: load_ranking_trec(ranking_path(setting, args.max_tokens, args.model, name)) for name, _ in cv_sel}
        write_trec({q: sources[name][q] for name, test in cv_sel for q in test},
                   ranking_path(setting, args.max_tokens, args.model, f"{args.model}_steer-cv"), tag="steer-cv")
        rows += report(setting, runs, ["input (shuffled)", f"{args.model}_hf", f"{args.model}_steer-cv"], f"{args.model}_hf")

    table = "\n".join("\t".join(r) for r in rows) + "\n"
    print(table)
    out_path = DATA_LOCATION / "results" / f"steering_cv_{args.model}.tsv"
    out_path.write_text(table, encoding="utf-8")
    print(f"Saved to {out_path} and {out_path.with_suffix('.json')}; runs: <model>_steer-cv")


if __name__ == "__main__":
    main()

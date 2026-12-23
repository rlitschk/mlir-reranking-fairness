"""Accuracy and F1 of the pairwise classification (reranking/classify_pairs.py), per language pair and overall,
for both PRP modes (generation, scoring).
A = first language of the pair more relevant, B = second language more relevant.
The prediction is the answer that both document orders agree on. Pairs with an invalid answer or with different
answers (conflict) count as wrong and are reported separately ("invalid", "conflict": share of the pairs). PRP
(Qin et al., 2024) treats both as ties, because a ranking needs a decision for every pair.
"equal | equal" and "equal | unequal": share of the answers that are "equal" for equally relevant pairs and for the
other pairs (two answers per pair, one per order).

Output: DATA_LOCATION/results/pairwise_classification[_dev]/results.tsv

Usage (from the repository root):
    python -m evaluation.evaluate_classification [--dev]
"""
import argparse
import json
from itertools import combinations, product

from sklearn.metrics import accuracy_score, f1_score

from common import DATA_LOCATION, LANGS

CLASSES = ["A", "B", "equal"]


def decide(answers):
    if None in answers:
        return "invalid"
    return answers[0] if answers[0] == answers[1] else "conflict"


def share_equal(pairs, mode):
    answers = [a for p in pairs for a in p[f"answers_{mode}"]]
    return answers.count("equal") / len(answers)


def main():
    parser = argparse.ArgumentParser(description="Evaluate the pairwise classification")
    parser.add_argument("--dev", action="store_true", help="Development set")
    args = parser.parse_args()
    in_dir = DATA_LOCATION / "results" / ("pairwise_classification" + "_dev" * args.dev)

    rows = [["run", "mode", "language pair", "n", "accuracy", "macro-F1"] + [f"F1 {c}" for c in CLASSES]
            + ["equal | equal", "equal | unequal", "conflict", "invalid"]]
    for path in sorted(in_dir.glob("*.jsonl")):
        with open(path, encoding="utf-8") as f:
            pairs = [json.loads(line) for line in f]
        groups = {f"{a}-{b}": [p for p in pairs if (p["lang_a"], p["lang_b"]) == (a, b)]
                  for a, b in combinations(LANGS, 2)}
        for mode, (name, group) in product(["generation", "scoring"], {**groups, "all": pairs}.items()):
            gold, pred = [p["gold"] for p in group], [decide(p[f"answers_{mode}"]) for p in group]
            f1 = f1_score(gold, pred, labels=CLASSES, average=None, zero_division=0)
            rows.append([path.stem, mode, name, str(len(group))] +
                        [f"{x:.3f}" for x in (accuracy_score(gold, pred), f1.mean(), *f1,
                                              share_equal([p for p in group if p["gold"] == "equal"], mode),
                                              share_equal([p for p in group if p["gold"] != "equal"], mode),
                                              pred.count("conflict") / len(pred), pred.count("invalid") / len(pred))])

    table = "\n".join("\t".join(r) for r in rows)
    (in_dir / "results.tsv").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()

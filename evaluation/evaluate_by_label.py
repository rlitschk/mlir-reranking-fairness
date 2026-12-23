"""Answers of the pairwise classification (reranking/classify_pairs.py) by relevance labels, generation mode, for the
development queries: does a model answer "equal" less often when the labels are further apart?
Labels 3-1, 3-0 and 1-0 contain both directions (e.g. 3-1 and 1-3).

correct, reversed: both document orders give the more / the less relevant document (equal labels: "either" = both
orders give the same document); equal: both orders give "equal"; the rest are conflicts and invalid answers.
"equal answers": share of all answers (two per pair) that are "equal".

Output: DATA_LOCATION/results/pairwise_classification_control/by_label.tsv

Usage (from the repository root):
    python -m evaluation.evaluate_by_label
"""
import json

from common import DATA_LOCATION
from evaluation.evaluate_classification import decide

RESULTS = DATA_LOCATION / "results"
LABELS = [(3, 3), (1, 1), (3, 1), (1, 0), (3, 0)]


def main():
    rows = [["run", "labels", "n", "correct", "reversed", "either", "equal", "conflict", "invalid", "equal answers"]]
    for path in sorted((RESULTS / "pairwise_classification_control").glob("*.jsonl")):
        pairs = []
        for file in (RESULTS / "pairwise_classification_dev" / path.name, path):
            with open(file, encoding="utf-8") as f:
                pairs += [json.loads(line) for line in f]
        for high, low in LABELS:
            group = [p for p in pairs if {p["label_a"], p["label_b"]} == {high, low}]
            answers = [a for p in group for a in p["answers_generation"]]
            preds = [decide(p["answers_generation"]) for p in group]
            chosen = [("either" if high == low else "correct" if pred == p["gold"] else "reversed")
                      if pred in ("A", "B") else pred for p, pred in zip(group, preds)]
            rows.append([path.stem, f"{high}-{low}", str(len(group))] +
                        [f"{chosen.count(c) / len(group):.3f}" for c in rows[0][3:9]] +
                        [f"{answers.count('equal') / len(answers):.3f}"])

    table = "\n".join("\t".join(r) for r in rows)
    (RESULTS / "pairwise_classification_control" / "by_label.tsv").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()

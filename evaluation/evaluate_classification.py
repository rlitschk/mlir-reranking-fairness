"""Accuracy and F1 of the pairwise classification (reranking/classify_pairs.py), per language pair and overall,
for both PRP modes (generation, scoring).
A = first language of the pair more relevant, B = second language more relevant.

Output: DATA_LOCATION/results/pairwise_classification/results.tsv

Usage (from the repository root):
    python -m evaluation.evaluate_classification
"""
import json
from itertools import combinations, product

from sklearn.metrics import accuracy_score, f1_score

from common import DATA_LOCATION, LANGS

DIR = DATA_LOCATION / "results" / "pairwise_classification"
CLASSES = ["A", "B", "equal"]


def main():
    rows = [["run", "mode", "language pair", "n", "accuracy", "macro-F1"] + [f"F1 {c}" for c in CLASSES]]
    for path in sorted(DIR.glob("*.jsonl")):
        with open(path, encoding="utf-8") as f:
            pairs = [json.loads(line) for line in f]
        groups = {f"{a}-{b}": [p for p in pairs if (p["lang_a"], p["lang_b"]) == (a, b)]
                  for a, b in combinations(LANGS, 2)}
        for mode, (name, group) in product(["generation", "scoring"], {**groups, "all": pairs}.items()):
            gold, pred = [p["gold"] for p in group], [p[f"pred_{mode}"] for p in group]
            f1 = f1_score(gold, pred, labels=CLASSES, average=None, zero_division=0)
            rows.append([path.stem, mode, name, str(len(group))] +
                        [f"{x:.3f}" for x in (accuracy_score(gold, pred), f1.mean(), *f1)])

    table = "\n".join("\t".join(r) for r in rows)
    (DIR / "results.tsv").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()

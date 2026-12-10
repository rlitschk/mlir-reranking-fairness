"""Plot PEER@20 and nDCG@20 against the number of passes (passes.tsv from evaluate_passes.py).

Usage:
    python plot_passes.py --runs qwen3_8b=path/to/passes.tsv llama31_8b=path/to/passes.tsv --out passes.png
"""
import argparse
import csv

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description="Plot fairness and effectiveness over passes")
    parser.add_argument("--runs", nargs="+", required=True, help="label=path/to/passes.tsv")
    parser.add_argument("--out", type=str, default="passes.png")
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for run in args.runs:
        label, path = run.split("=", 1)
        with open(path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        x = [int(r["pass"]) for r in rows]
        for ax, measure in zip(axes, ["PEER@20", "nDCG@20"]):
            ax.plot(x, [float(r[measure]) for r in rows], marker="o", markersize=3, label=label)
            ax.set(xlabel="passes", ylabel=measure, title=measure, xticks=range(0, x[-1] + 1, 2))
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(args.out, dpi=200)
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()

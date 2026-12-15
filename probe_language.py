"""Probing task: how much language information is left in the residual stream after steering
(meeting 11/12/2026: check with a probing task whether the representations still encode the language).

A linear probe (logistic regression; Alain & Bengio, 2016) predicts the language (fas / rus / zho) of a
FLORES+ devtest sentence (not used for the vectors) from its mean-pooled residual stream, with 5-fold
cross-validation, at the steered layer and every later layer, without and with steering (all tokens of a
sentence get the vector of its language, as the documents in rerank_steering.py).
Chance accuracy: 1/3. Rows are appended to DATA_LOCATION/results/probe_<model>.tsv.

Usage:
    CUDA_VISIBLE_DEVICES=0 python probe_language.py --model first_qwen3_8b --layer 30 --sigma 1
"""
import argparse

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from common import DATA_LOCATION, LANGS, MODELS, VECTORS_DIR
from compute_language_vectors import load_flores
from steering import layer_names, load_model, residual_mean_over_tokens, steering_vectors


def main():
    parser = argparse.ArgumentParser(description="Language probe before and after steering")
    parser.add_argument("--model", type=str, required=True, choices=list(MODELS))
    parser.add_argument("--layer", type=int, required=True, help="Negative = from the end")
    parser.add_argument("--sigma", type=float, required=True)
    parser.add_argument("--vector", type=str, default="lang", choices=["lang", "avg"])
    parser.add_argument("--target", type=str, default="eng", choices=["eng", "multi"])
    args = parser.parse_args()

    model, tokenizer = load_model(MODELS[args.model]["hf"])
    names = layer_names(model)
    layer = args.layer % len(names)
    vectors = steering_vectors(dict(np.load(VECTORS_DIR / f"{args.model}.npz")), layer, args.vector, args.target)
    flores = load_flores("devtest")
    y = np.repeat(LANGS, [len(flores[l]) for l in LANGS])

    rows = []
    for sigma in [0.0, args.sigma]:
        X = np.stack([residual_mean_over_tokens(model, tokenizer, t, names[layer:], names[layer], sigma * vectors[lang])
                      for lang in LANGS for t in flores[lang]])
        for i, name in enumerate(names[layer:]):
            acc = cross_val_score(LogisticRegression(max_iter=1000), X[:, i], y, cv=5).mean()
            rows.append([args.model, args.vector, args.target, str(layer), f"{sigma:+g}", name, f"{acc:.4f}"])
            print("\t".join(rows[-1]))

    out_path = DATA_LOCATION / "results" / f"probe_{args.model}.tsv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not out_path.exists()
    with open(out_path, "a", encoding="utf-8") as f:
        if new_file:
            f.write("\t".join(["model", "vector", "target", "steered_layer", "sigma", "probed_layer", "accuracy"]) + "\n")
        f.write("".join("\t".join(r) + "\n" for r in rows))
    print(f"Appended to {out_path}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()

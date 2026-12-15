"""Mean residual-stream activation per language and layer on parallel data, for the steering vectors
of rerank_steering.py (Casola et al., 2026, §3.1; code adapted from mainlp/steereval utils.py
get_en_xx / compute_crosslingual_vector).

As in SteerEval: FLORES, the first 500 parallel sentences without an empty side, each sentence
encoded on its own (no prompt), mean over its tokens, then mean over sentences. We store the means of
English and the three document languages; a steering vector is a difference of means (steering.py).
FLORES+ dev split (SteerEval's train files come from Wang et al., 2025a); devtest is left for
probe_language.py. FLORES+ is gated: accept its terms on Hugging Face and `huggingface-cli login`.

Output: VECTORS_DIR/<model>.npz with arrays eng, fas, rus, zho of shape (n_layers, d).

Usage:
    CUDA_VISIBLE_DEVICES=0 python compute_language_vectors.py --model first_qwen3_8b
"""
import argparse

import numpy as np
import torch
from datasets import load_dataset

from common import ALL_MODELS, LANGS, VECTORS_DIR
from steering import layer_names, load_model, residual_mean_over_tokens

FLORES = "openlanguagedata/flores_plus"
FLORES_LANGS = {"eng": "eng_Latn", "fas": "pes_Arab", "rus": "rus_Cyrl", "zho": "cmn_Hans"}


def load_flores(split, max_pairs=None):
    """Parallel sentences {lang: [text, ...]}, aligned by FLORES id, without pairs that have an empty side."""
    texts = {lang: load_dataset(FLORES, cfg, split=split).sort("id")["text"] for lang, cfg in FLORES_LANGS.items()}
    keep = [i for i in range(len(texts["eng"])) if all(t[i].strip() for t in texts.values())][:max_pairs]
    return {lang: [t[i].strip() for i in keep] for lang, t in texts.items()}


def main():
    parser = argparse.ArgumentParser(description="Mean activations per language for steering vectors")
    parser.add_argument("--model", type=str, required=True, choices=list(ALL_MODELS))
    parser.add_argument("--max_pairs", type=int, default=500, help="SteerEval: MAX_PAIRS = 500")
    args = parser.parse_args()

    out_path = VECTORS_DIR / f"{args.model}.npz"
    if out_path.exists():
        print(f"File exists, skipping {out_path}")
        return

    model, tokenizer = load_model(ALL_MODELS[args.model]["hf"])
    layers = layer_names(model)
    flores = load_flores("dev", args.max_pairs)
    means = {lang: np.mean([residual_mean_over_tokens(model, tokenizer, t, layers) for t in texts], axis=0)
             for lang, texts in flores.items()}
    for lang in LANGS:
        norms = np.linalg.norm(means["eng"] - means[lang], axis=1)
        print(f"{lang}->eng vector norm per layer: " + " ".join(f"{n:.1f}" for n in norms))

    VECTORS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **means)
    print(f"Saved {out_path} ({len(flores['eng'])} pairs, {len(layers)} layers)")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()

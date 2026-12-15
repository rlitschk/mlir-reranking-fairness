"""Pairwise reranking with activation steering: the PRP sliding window of rerank_pairwise.py with a steered
Hugging Face model (vLLM cannot edit activations), as rerank_steering.py does for listwise reranking.

Same prompt, both presentation orders, P(" A") / (P(" A") + P(" B")) from the 20 most likely next tokens and
the same sliding window (rerank_pairwise.sliding). Steering as in rerank_steering.py (Casola et al., 2026, §3.1;
meeting 15/12/2026): every token of passage A and of passage B gets sigma times the vector of its own language
(fas/rus/zho -> eng), query and instruction stay unchanged. <model>_hf (sigma 0) is the unsteered run with the
same backend. Prompts are scored in batches (left padding).

Usage:
    CUDA_VISIBLE_DEVICES=0 python rerank_pairwise_steering.py --model qwen3_8b --setting fusion3_top100_seed42 \
        --depths 0.5 --sigmas 0 5
"""
import argparse
import json
import math
from contextlib import nullcontext

import numpy as np
import torch
from baukit import TraceDict
from transformers import AutoTokenizer

from common import CANDIDATES_DIR, PAIRWISE_MODELS, VECTORS_DIR, input_dir, ranking_path, read_json, write_trec
from rerank_pairwise import PROMPT, PairwiseRanker, pair_prob, sliding
from steering import add_to_prompt, grid_layers, layer_names, load_model, run_name, steering_vectors


class SteeredPairwiseRanker(PairwiseRanker):
    """PairwiseRanker's prompts with a steered Hugging Face model instead of vLLM."""

    def __init__(self, hf, text_lang, batch_size):
        self.template = PROMPT
        self.tokenizer = AutoTokenizer.from_pretrained(hf, padding_side="left")
        self.tokenizer.pad_token = self.tokenizer.pad_token or self.tokenizer.eos_token
        self.model, _ = load_model(hf)
        ids = [self.tokenizer.encode(t, add_special_tokens=False) for t in (" A", " B")]
        assert all(len(i) == 1 for i in ids), ids
        self.id_a, self.id_b = ids[0][0], ids[1][0]
        self.text_lang = text_lang          # passage text -> language
        self.batch_size = batch_size
        self.docs = {}                      # prompt -> (passage A, passage B)
        self.layer, self.sigma, self.vectors = None, 0.0, {}

    def prompt(self, query, doc_a, doc_b):
        text = super().prompt(query, doc_a, doc_b)
        self.docs[text] = (doc_a, doc_b)
        return text

    def delta(self, text, offsets):
        """sigma * v(language) on the tokens of each passage, found by its marker 'Passage A: "' in the prompt."""
        delta = torch.zeros(len(offsets), self.model.config.hidden_size)
        pos = 0
        for label, doc in zip("AB", self.docs[text]):
            marker = f'Passage {label}: "'
            start = text.index(marker, pos) + len(marker)
            pos = start + len(doc)
            tokens = [t for t, (a, b) in enumerate(offsets) if a < pos and b > start]
            delta[tokens] = self.sigma * self.vectors[self.text_lang[doc]]
        return delta

    def prob_a(self, prompts):
        probs = []
        for i in range(0, len(prompts), self.batch_size):
            batch = prompts[i:i + self.batch_size]
            enc = self.tokenizer(batch, return_tensors="pt", padding=True, return_offsets_mapping=True)
            offsets = enc.pop("offset_mapping").tolist()
            enc["position_ids"] = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)   # left padding
            hook = nullcontext()
            if self.sigma:
                delta = torch.stack([self.delta(t, o) for t, o in zip(batch, offsets)])
                hook = TraceDict(self.model, [self.layer], edit_output=add_to_prompt(self.layer, delta))
            with hook:
                logprobs = self.model(**enc.to(self.model.device)).logits[:, -1].float().log_softmax(-1)
            for row, top in zip(logprobs, logprobs.topk(20).indices.tolist()):   # vLLM: logprobs=20
                probs.append(pair_prob(row[self.id_a].item() if self.id_a in top else -math.inf,
                                       row[self.id_b].item() if self.id_b in top else -math.inf))
        self.docs = {}
        return probs


def main():
    parser = argparse.ArgumentParser(description="Pairwise reranking with language steering")
    parser.add_argument("--model", type=str, required=True, choices=list(PAIRWISE_MODELS))
    parser.add_argument("--setting", type=str, required=True)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--passes", type=int, default=20)
    parser.add_argument("--layers", type=int, nargs="+", default=None)
    parser.add_argument("--depths", type=float, nargs="+", default=None)
    parser.add_argument("--sigmas", type=float, nargs="+", default=list(range(-5, 6)))
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_queries", type=int, default=None, help="First N queries only")
    args = parser.parse_args()

    lang_mapping = read_json(CANDIDATES_DIR / args.setting / "lang_mapping.json")
    requests, text_lang = {}, {}
    with open(input_dir(args.setting, args.max_tokens, args.model) / "mlir.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cands = r["candidates"]
            requests[r["query"]["qid"]] = (r["query"]["text"], [c["docid"] for c in cands],
                                           {c["docid"]: c["doc"]["content"] for c in cands})
            text_lang.update({c["doc"]["content"]: lang_mapping[c["docid"]] for c in cands})
    requests = dict(list(requests.items())[:args.max_queries])

    ranker = SteeredPairwiseRanker(PAIRWISE_MODELS[args.model]["hf"], text_lang, args.batch_size)
    names = layer_names(ranker.model)
    means = dict(np.load(VECTORS_DIR / f"{args.model}.npz"))
    for layer in grid_layers(len(names), args.layers, args.depths):
        for sigma in args.sigmas:
            output_path = ranking_path(args.setting, args.max_tokens, args.model,
                                       run_name(args.model, "lang", "eng", layer, sigma))
            if output_path.exists():
                print(f"File exists, skipping {output_path}")
                continue
            ranker.layer, ranker.sigma = names[layer], sigma
            ranker.vectors = steering_vectors(means, layer)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path.parent / "comparisons.jsonl", "w", encoding="utf-8") as log_file:
                rankings = sliding(ranker, requests, args.passes, log_file)
            write_trec({q: [{"docid": d, "score": float(len(r) - i)} for i, d in enumerate(r)]
                        for q, r in rankings.items()}, output_path, tag=args.model)
            print(f"Results saved to {output_path}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()

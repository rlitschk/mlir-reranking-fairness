"""Listwise reranking with activation steering: language concept erasure (meeting 11/12/2026).

Steering as in Casola et al. (2026, §3.1): a difference-of-means vector between languages on parallel
data (compute_language_vectors.py, steering.py), scaled by sigma and added to the residual stream at one
layer of the frozen model. Robert (meeting 11/12) asked to remove language information "from the residual
stream at each token": every token of a document gets the vector of the document's language. (SteerEval
steers the last prompt token of a monolingual input; here one prompt holds documents in three languages.)

Reranking with rank_llm as in rerank_listwise.py: same templates and flags, window 20, stride 10,
FIRST first-token logits / RankZephyr greedy generation, one pass. Only the backend changes, because vLLM
does not let us edit activations: SteeredListwiseLLM runs the Hugging Face model, one window at a time,
with a baukit hook. sigma = 0 is the baseline with the same backend (run <model>_hf).

Hyperparameters: the default grid is SteerEval's (Casola et al., 2026): sigma in [-5, 5] with step 1, layers in
the last quarter of the model (their run_*_seahorse.sh: layers 21-27 of 28 for Llama-3.2-3B, 24-31 of 32 for
aya-expanse-8b). scripts/run_steering.sh searches a wider grid (--depths, --sigmas) and selects layer and sigma
by cross-validation (select_steering.py). --vector avg: their zero-shot multilingual vector, last layer,
sigma = -2.5 (English prompt), no tuning.

Usage:
    CUDA_VISIBLE_DEVICES=0 python rerank_steering.py --model first_qwen3_8b --setting fusion3_allnonrel_dev_seed42
    CUDA_VISIBLE_DEVICES=0 python rerank_steering.py --model first_qwen3_8b --setting fusion3_allnonrel_seed42 \
        --layers 30 --sigmas 0 1
    CUDA_VISIBLE_DEVICES=0 python rerank_steering.py --model first_qwen3_8b --setting fusion3_allnonrel_seed42 \
        --vector avg --layers -1 --sigmas -2.5
"""
import argparse
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import rank_llm.rerank.vllm_handler as vllm_handler
import torch
from baukit import TraceDict
from rank_llm.data import DataWriter, read_requests_from_file
from rank_llm.rerank.listwise import RankListwiseOSLLM
from transformers import AutoTokenizer

from common import CANDIDATES_DIR, MODELS, VECTORS_DIR, input_dir, ranking_path, read_json
from steering import add_to_prompt, grid_layers, layer_names, load_model, run_name, steering_vectors


class TokenizerOnly:
    """Replaces rank_llm's VllmHandler: RankListwiseOSLLM only takes the tokenizer from it here."""

    def __init__(self, model, **kwargs):
        self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)

    def get_tokenizer(self):
        return self.tokenizer


vllm_handler.VllmHandler = TokenizerOnly


class SteeredListwiseLLM(RankListwiseOSLLM):
    """rank_llm's listwise reranker (prompts, sliding windows, parsing) with a steered HF model."""

    def __init__(self, hf_model, lang_mapping, **kwargs):
        super().__init__(**kwargs)
        self.hf_model = hf_model
        self.lang_mapping = lang_mapping
        self.window_langs = {}                       # prompt -> language of each passage in the window
        self.layer, self.sigma, self.vectors = None, 0.0, {}

    def create_prompt(self, result, rank_start, rank_end):
        prompt, n_tokens = super().create_prompt(result, rank_start, rank_end)
        self.window_langs[prompt] = [self.lang_mapping[c.docid] for c in result.candidates[rank_start:rank_end]]
        return prompt, n_tokens

    def passage_spans(self, prompt):
        """Characters of each passage. rank_llm writes one passage per line, "[k] text" (whitespace inside
        the text collapsed, numbers in brackets replaced), so a passage runs from "\n[k] " to the next
        newline; the suffix of the rank_zephyr templates follows the last passage."""
        n = len(self.window_langs[prompt])
        spans, pos = [], 0
        for i in range(n):
            marker = f"\n[{chr(ord('A') + i)}] " if self._use_alpha else f"\n[{i + 1}] "
            start = prompt.index(marker, pos) + len(marker)
            pos = prompt.index("\n", start)
            spans.append((start, pos))
        return spans

    def delta(self, prompt, offsets):
        delta = torch.zeros(len(offsets), self.hf_model.config.hidden_size)
        for (start, end), lang in zip(self.passage_spans(prompt), self.window_langs[prompt]):
            tokens = [t for t, (a, b) in enumerate(offsets) if a < end and b > start]
            delta[tokens] = self.sigma * self.vectors[lang]
        return delta

    async def run_llm_async(self, prompt, current_window_size=None):
        n = current_window_size or self._window_size
        text = f"{prompt}[" if self._use_logits else prompt   # rank_llm: FIRST reads the first token after "["
        enc = self._tokenizer(text, return_tensors="pt", return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = enc.to(self.hf_model.device)
        hook = nullcontext()
        if self.sigma:
            hook = TraceDict(self.hf_model, [self.layer], edit_output=add_to_prompt(self.layer, self.delta(prompt, offsets)))
        with hook:
            if self._use_logits:
                # rank_llm: logprobs of the 30 most likely first tokens, parsed by _evaluate_logits
                top = self.hf_model(**enc).logits[0, -1].float().log_softmax(-1).topk(30)
                logits = {i: SimpleNamespace(logprob=lp, decoded_token=self._tokenizer.decode([i]))
                          for lp, i in zip(top.values.tolist(), top.indices.tolist())}
                output, _ = self._evaluate_logits(logits, (1, n))
                n_out = 1
            else:
                out = self.hf_model.generate(**enc, do_sample=False, min_new_tokens=self.num_output_tokens(n),
                                             max_new_tokens=self.num_output_tokens(n))   # rank_llm 0.26.0 has no _get_min/_get_max_output_tokens
                out = out[0, enc.input_ids.shape[1]:]
                output, n_out = self._tokenizer.decode(out, skip_special_tokens=True), len(out)
        n_in = enc.input_ids.shape[1]
        return output, "", {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}


def main():
    parser = argparse.ArgumentParser(description="Listwise reranking with language steering")
    parser.add_argument("--model", type=str, required=True, choices=list(MODELS))
    parser.add_argument("--setting", type=str, required=True, help="e.g. fusion3_allnonrel_dev_seed42")
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--vector", type=str, default="lang", choices=["lang", "avg"])
    parser.add_argument("--target", type=str, default="eng", choices=["eng", "multi"])
    parser.add_argument("--layers", type=int, nargs="+", default=None,
                        help="Default: last quarter of the layers; negative = from the end")
    parser.add_argument("--depths", type=float, nargs="+", default=None,
                        help="Relative layer depths instead of --layers, e.g. 0.25 0.5 0.75")
    parser.add_argument("--sigmas", type=float, nargs="+", default=list(range(-5, 6)))
    parser.add_argument("--max_queries", type=int, default=None, help="First N queries only")
    args = parser.parse_args()

    hf = MODELS[args.model]["hf"]
    model, _ = load_model(hf)
    names = layer_names(model)
    layers = grid_layers(len(names), args.layers, args.depths)
    means = dict(np.load(VECTORS_DIR / f"{args.model}.npz"))
    # ZephyrReranker() = RankListwiseOSLLM with variable_passages=True and the default template
    flags = {"variable_passages": True} if args.model == "rankzephyr" else MODELS[args.model]["flags"]
    reranker = SteeredListwiseLLM(model, read_json(CANDIDATES_DIR / args.setting / "lang_mapping.json"),
                                  model=hf, **flags)
    requests = read_requests_from_file(str(input_dir(args.setting, args.max_tokens, args.model) / "mlir.jsonl"))
    requests = requests[:args.max_queries]

    for layer in layers:
        for sigma in args.sigmas:
            output_path = ranking_path(args.setting, args.max_tokens, args.model,
                                       run_name(args.model, args.vector, args.target, layer, sigma))
            if output_path.exists():
                print(f"File exists, skipping {output_path}")
                continue
            reranker.layer, reranker.sigma, reranker.window_langs = names[layer], sigma, {}
            reranker.vectors = steering_vectors(means, layer, args.vector, args.target)
            results = reranker.rerank_batch(requests=requests, populate_invocations_history=True)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            writer = DataWriter(results)
            writer.write_in_trec_eval_format(str(output_path))
            writer.write_inference_invocations_history(str(output_path.parent / "invocations.json"))
            print(f"Results saved to {output_path}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()

"""Listwise reranking with rank_llm (window 20, stride 10, greedy decoding: rank_llm defaults).

Adapted from llm-clir reranking/rankzephyr.py: process_file() is the same; --model selects
the reranker as in llm-clir's rankgpt.py. RankZephyr uses ZephyrReranker() as before, the
other models RankListwiseOSLLM with the flags in common.MODELS. Tensor parallel over all
visible GPUs. The window-level prompts and outputs are saved next to the ranking.

--prompt k uses prompt k of prompts.py (an instruction to ignore the passage language) and writes the
ranking to <model>_prompt<k>/ next to the plain run.

--round d (FIRST models only): fairness steering with logit intervention (meeting 15/12/2026). The softmax
over the window's labels is rounded to d decimals and documents with the same rounded value are shuffled
(stronger rounding = more ties = stronger steering towards fairness); written to <model>_round<d>/.
--temperature T (FIRST models only): the alternative in the meeting notes, "smoothing ... softmax output with
temperature". The window's ranking is sampled from softmax(logprob / T) (Plackett-Luce; T = 1: the model's own
distribution, larger T: closer to random); written to <model>_temp<T>/. One sample per window.

--pass_index k (k >= 1) reranks the ranking after pass k-1 (pass 0 = input) once more and writes
passes/pass_XX.trec next to mlir.trec (left untouched). One pass per process: rank_llm's async vLLM
engine dies after the first rerank_batch call and the failed windows are skipped silently, so a second
call in the same process returns its input unchanged. Every query must have all its windows (checked).

Usage:
    CUDA_VISIBLE_DEVICES=0   python rerank_listwise.py --model first_qwen3_8b --setting fusion3_top100_seed42
    CUDA_VISIBLE_DEVICES=0,1 python rerank_listwise.py --model rankqwen_32b   --setting fusion3_top100_seed42
    CUDA_VISIBLE_DEVICES=0   python rerank_listwise.py --model first_qwen3_8b --setting fusion3_allnonrel_dev_seed42 --prompt 0
    CUDA_VISIBLE_DEVICES=0   python rerank_listwise.py --model first_qwen3_8b --setting fusion3_top100_seed42 --round 2
    CUDA_VISIBLE_DEVICES=0   python rerank_listwise.py --model first_qwen3_8b --setting fusion3_top100_seed42 --temperature 2
    for k in $(seq 1 20); do
      CUDA_VISIBLE_DEVICES=0 python rerank_listwise.py --model first_qwen3_8b --setting fusion3_top100_seed42 --pass_index $k
    done
"""
import argparse
import math
import os

import numpy as np

# FlashInfer's sampler fails to JIT-compile on our server; not needed for greedy decoding
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import torch
import torch.multiprocessing as mp
mp.set_start_method("spawn", force=True)

# vLLM's custom all-reduce needs GPU peer-to-peer access, which hangs on our server; rank_llm does
# not expose the option, so tensor-parallel runs (rankqwen_32b) use NCCL all-reduce instead
import vllm
_from_engine_args = vllm.AsyncLLMEngine.from_engine_args


def _from_engine_args_nccl_all_reduce(engine_args, *args, **kwargs):
    engine_args.disable_custom_all_reduce = True
    return _from_engine_args(engine_args, *args, **kwargs)


vllm.AsyncLLMEngine.from_engine_args = staticmethod(_from_engine_args_nccl_all_reduce)

from rank_llm.data import DataWriter, read_requests_from_file
from rank_llm.rerank.listwise import RankListwiseOSLLM, ZephyrReranker

from common import MODELS, input_dir, load_ranking_trec, ranking_path
from prompts import INSTRUCTIONS, write_template


class FairFIRST(RankListwiseOSLLM):
    """FIRST with fairness steering on the softmax over the window's labels (meeting 15/12/2026): rounded to
    `digits` decimals with ties shuffled, or a ranking sampled from softmax(logprob / temperature)."""

    def __init__(self, *args, digits=None, temperature=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.digits, self.temperature = digits, temperature

    def _evaluate_logits(self, logits, total):
        _, scores = super()._evaluate_logits(logits, total)   # {label (ord of the letter with use_alpha): logprob}
        offset = ord("A") - 1 if self._use_alpha else 0
        keys = [offset + i for i in range(total[0], total[1] + 1)]
        lp = np.array([scores.get(k, -np.inf) for k in keys])   # labels outside the top 30 get probability 0
        # seeded by the window's scores: reproducible whatever the order of rank_llm's async calls
        rng = np.random.default_rng(abs(hash(tuple(lp.round(6)))))
        if self.temperature is None:
            p = np.exp(lp - lp.max())
            key = -np.round(p / p.sum(), self.digits)
        else:
            # Plackett-Luce sample from softmax(lp / T) with the Gumbel-max trick
            key = -(lp / self.temperature + rng.gumbel(size=len(keys)))
        tie = rng.random(len(keys))   # equal keys (rounded values, labels outside the top 30) in random order
        order = sorted(range(len(keys)), key=lambda i: (key[i], tie[i]))
        label = (lambda k: chr(k)) if self._use_alpha else str
        return " > ".join(f"[{label(keys[i])}]" for i in order), scores


def process_file(input_path, output_path, reranker):
    if os.path.exists(output_path):
        print(f"File exists, skipping {output_path}")
        return

    print(f"Processing: {input_path}")
    requests = read_requests_from_file(str(input_path))

    # src: https://github.com/castorini/rank_llm?tab=readme-ov-file#-quick-start
    rerank_results = reranker.rerank_batch(requests=requests, populate_invocations_history=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = DataWriter(rerank_results)
    writer.write_in_trec_eval_format(str(output_path))
    writer.write_inference_invocations_history(str(output_path.parent / "invocations.json"))


def rerank_pass(input_path, out_dir, reranker, k, window=20, stride=10):
    requests = read_requests_from_file(str(input_path))
    if k > 1:
        prev = load_ranking_trec(out_dir / f"pass_{k - 1:02d}.trec")
        for r in requests:
            by_id = {c.docid: c for c in r.candidates}
            r.candidates = [by_id[c["docid"]] for c in prev[r.query.qid]]
            for i, c in enumerate(r.candidates):
                c.score = float(len(r.candidates) - i)

    results = reranker.rerank_batch(requests=requests, populate_invocations_history=True)
    for r in results:
        n_windows = max(1, math.ceil((len(r.candidates) - window) / stride) + 1)
        assert len(r.invocations_history) == n_windows, \
            f"query {r.query.qid}: {len(r.invocations_history)} of {n_windows} windows ran (vLLM engine died?)"
    out_dir.mkdir(parents=True, exist_ok=True)
    DataWriter(results).write_in_trec_eval_format(str(out_dir / f"pass_{k:02d}.trec"))


def main():
    parser = argparse.ArgumentParser(description="Batch listwise reranking with rank_llm")
    parser.add_argument("--model", type=str, required=True, choices=list(MODELS))
    parser.add_argument("--setting", type=str, required=True, help="e.g. fusion3_top100_seed42")
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--pass_index", type=int, default=0, help="k >= 1: rerank the ranking after pass k-1")
    parser.add_argument("--prompt", type=int, default=None, choices=range(len(INSTRUCTIONS)),
                        help="Prompt of prompts.py (default: rank_llm's template without instruction)")
    parser.add_argument("--round", type=int, default=None, help="FIRST models: round the softmax to d decimals")
    parser.add_argument("--temperature", type=float, default=None, help="FIRST models: sample from softmax(lp / T)")
    args = parser.parse_args()
    fair = args.round is not None or args.temperature is not None
    assert not fair or MODELS[args.model]["flags"].get("use_logits"), "--round / --temperature need a FIRST model"
    assert args.round is None or args.temperature is None, "--round or --temperature, not both"

    run = None if args.prompt is None else f"{args.model}_prompt{args.prompt}"
    run = f"{args.model}_round{args.round}" if args.round is not None else run
    run = f"{args.model}_temp{args.temperature:g}" if args.temperature is not None else run
    output_path = ranking_path(args.setting, args.max_tokens, args.model, run)
    template = {} if args.prompt is None else {"prompt_template_path": str(
        write_template(MODELS[args.model]["flags"], args.prompt, output_path.parent / "template.yaml"))}
    if args.model == "rankzephyr":
        reranker = ZephyrReranker(**template)
    elif fair:
        reranker = FairFIRST(model=MODELS[args.model]["hf"], num_gpus=torch.cuda.device_count(), digits=args.round,
                             temperature=args.temperature, **MODELS[args.model]["flags"], **template)
    else:
        reranker = RankListwiseOSLLM(model=MODELS[args.model]["hf"],
                                     num_gpus=torch.cuda.device_count(),
                                     **MODELS[args.model]["flags"], **template)

    input_path = input_dir(args.setting, args.max_tokens, args.model) / "mlir.jsonl"
    if args.pass_index:
        rerank_pass(input_path, output_path.parent / "passes", reranker, args.pass_index)
        print(f"Pass {args.pass_index} saved to {output_path.parent / 'passes'}")
    else:
        process_file(input_path, output_path, reranker)
        print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()

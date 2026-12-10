"""Listwise reranking with rank_llm (window 20, stride 10, greedy decoding: rank_llm defaults).

Adapted from llm-clir reranking/rankzephyr.py: process_file() is the same; --model selects
the reranker as in llm-clir's rankgpt.py. RankZephyr uses ZephyrReranker() as before, the
other models RankListwiseOSLLM with the flags in common.MODELS. Tensor parallel over all
visible GPUs. The window-level prompts and outputs are saved next to the ranking.

--passes N > 1 slides the reranker over its own output N times (as rank_llm's num_passes) and
saves the ranking after every pass in passes/pass_XX.trec next to mlir.trec (left untouched).

Usage:
    CUDA_VISIBLE_DEVICES=0   python rerank_listwise.py --model first_qwen3_8b --setting fusion3_top100_seed42
    CUDA_VISIBLE_DEVICES=0   python rerank_listwise.py --model first_qwen3_8b --setting fusion3_top100_seed42 --passes 20
    CUDA_VISIBLE_DEVICES=0,1 python rerank_listwise.py --model rankqwen_32b   --setting fusion3_top100_seed42
"""
import argparse
import copy
import os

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

from rank_llm.data import DataWriter, Request, read_requests_from_file
from rank_llm.rerank.listwise import RankListwiseOSLLM, ZephyrReranker

from common import MODELS, input_dir, ranking_path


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


def rerank_passes(input_path, out_dir, reranker, passes):
    """Rerank the output of the previous pass again, as in rank_llm's retrieve_and_rerank (num_passes)."""
    requests = read_requests_from_file(str(input_path))
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in range(1, passes + 1):
        results = reranker.rerank_batch(requests=requests)
        DataWriter(results).write_in_trec_eval_format(str(out_dir / f"pass_{p:02d}.trec"))
        requests = [Request(copy.deepcopy(r.query), copy.deepcopy(r.candidates)) for r in results]
        print(f"pass {p}/{passes} done")


def main():
    parser = argparse.ArgumentParser(description="Batch listwise reranking with rank_llm")
    parser.add_argument("--model", type=str, required=True, choices=list(MODELS))
    parser.add_argument("--setting", type=str, required=True, help="e.g. fusion3_top100_seed42")
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--passes", type=int, default=1)
    args = parser.parse_args()

    if args.model == "rankzephyr":
        reranker = ZephyrReranker()
    else:
        reranker = RankListwiseOSLLM(model=MODELS[args.model]["hf"],
                                     num_gpus=torch.cuda.device_count(),
                                     **MODELS[args.model]["flags"])

    input_path = input_dir(args.setting, args.max_tokens, args.model) / "mlir.jsonl"
    output_path = ranking_path(args.setting, args.max_tokens, args.model)
    if args.passes > 1:
        rerank_passes(input_path, output_path.parent / "passes", reranker, args.passes)
        print(f"Results saved to {output_path.parent / 'passes'}")
    else:
        process_file(input_path, output_path, reranker)
        print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()

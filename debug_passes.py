"""One-off debug of rerank_listwise.py --passes on N queries (2 passes)."""
import copy
import json
from pathlib import Path

import torch
from scipy.stats import kendalltau
from rank_llm.data import DataWriter, Request, read_requests_from_file
from rank_llm.rerank.listwise import RankListwiseOSLLM

from common import MODELS, input_dir

S, M, N = "fusion3_top100_seed42", "first_qwen3_8b", 5


def order(items):
    return {r.query.qid: [c.docid for c in r.candidates] for r in items}


def compare(name, a, b):
    for q in a:
        pos = {d: i for i, d in enumerate(a[q])}
        tau = kendalltau(range(len(b[q])), [pos[d] for d in b[q]])[0]
        print(f"{name} q{q}: identical={a[q] == b[q]} tau={tau:.3f}")


if __name__ == "__main__":
    out = Path("/tmp/debug_passes")
    out.mkdir(exist_ok=True)
    with open(input_dir(S, 128, M) / "mlir.jsonl", encoding="utf-8") as f:
        lines = list(f)[:N]
    (out / "input.jsonl").write_text("".join(lines), encoding="utf-8")

    reranker = RankListwiseOSLLM(model=MODELS[M]["hf"], num_gpus=torch.cuda.device_count(), **MODELS[M]["flags"])
    requests = read_requests_from_file(str(out / "input.jsonl"))
    o0 = order(requests)

    res1 = reranker.rerank_batch(requests=requests)
    o1 = order(res1)
    print("after pass 1, input requests changed in place:", order(requests) != o0)
    for r in res1[:1]:
        print("pass 1 scores (first 10, should be descending):", [c.score for c in r.candidates[:10]])
    DataWriter(res1).write_in_trec_eval_format(str(out / "pass_01.trec"))
    print("pass_01.trec head:", open(out / "pass_01.trec").readlines()[:3])

    req2 = [Request(copy.deepcopy(r.query), copy.deepcopy(r.candidates)) for r in res1]
    print("pass 2 input == pass 1 output:", order(req2) == o1)
    res2 = reranker.rerank_batch(requests=req2)
    o2 = order(res2)

    compare("pass0 vs pass1", o0, o1)
    compare("pass1 vs pass2", o1, o2)

"""One-off debug of rerank_listwise.py --passes on N queries: pass-2 input from the pass-1 Result
objects (as in the loop) vs. the same order read from a file (as in check_fixed_point.py)."""
import copy
import json
from pathlib import Path

import rank_llm
import torch
from rank_llm.data import Request, read_requests_from_file
from rank_llm.rerank.listwise import RankListwiseOSLLM

from common import MODELS, input_dir

S, M, N = "fusion3_top100_seed42", "first_qwen3_8b", 2


def order(items):
    return {r.query.qid: [c.docid for c in r.candidates] for r in items}


if __name__ == "__main__":
    print("rank_llm version:", getattr(rank_llm, "__version__", "?"))
    out = Path("/tmp/debug_passes")
    out.mkdir(exist_ok=True)
    with open(input_dir(S, 128, M) / "mlir.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in list(f)[:N]]
    (out / "input.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

    reranker = RankListwiseOSLLM(model=MODELS[M]["hf"], num_gpus=torch.cuda.device_count(), **MODELS[M]["flags"])
    res1 = reranker.rerank_batch(requests=read_requests_from_file(str(out / "input.jsonl")))
    o1 = order(res1)

    # pass-2 input A: from the Result objects (loop); B: same order, read from a file
    req_a = [Request(copy.deepcopy(r.query), copy.deepcopy(r.candidates)) for r in res1]
    with open(out / "pass1_order.jsonl", "w", encoding="utf-8") as g:
        for r in rows:
            by_id = {c["docid"]: c for c in r["candidates"]}
            r = dict(r, candidates=[dict(by_id[d], score=float(100 - i)) for i, d in enumerate(o1[r["query"]["qid"]])])
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
    req_b = read_requests_from_file(str(out / "pass1_order.jsonl"))

    ca, cb = req_a[0].candidates[0], req_b[0].candidates[0]
    print("candidate A fields:", vars(ca))
    print("candidate B fields:", vars(cb))
    print("query A:", vars(req_a[0].query), "query B:", vars(req_b[0].query))

    for name, req in [("A (loop)", req_a), ("B (file)", req_b)]:
        res2 = reranker.rerank_batch(requests=req, populate_invocations_history=True)
        print(f"{name}: pass 2 identical to pass 1:", order(res2) == o1)
        inv = res2[0].invocations_history[-1]
        print(f"{name}: last window prompt (tail):", str(inv.prompt)[-600:])
        print(f"{name}: last window response:", inv.response)

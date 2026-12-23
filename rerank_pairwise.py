"""Pairwise reranking: PRP with a sliding window (Qin et al., 2024), as in llm-clir.

Same prompt as llm-clir (PRP, implementation of Zhuang et al., 2024). Changed:
  - The answer prefix "Passage" is part of the prompt and we read the probabilities of
    " A" and " B" for the next token, instead of generating the answer.
  - Every pair is compared in both orders; a document wins if its probability averaged over
    both orders is > 0.5. This removes position bias from the decision.
  - All comparisons are saved (comparisons.jsonl) for the instance-level bias analysis.
Sliding window: --passes bubble-sort passes from the bottom of the input ranking, so the top
`passes` positions are sorted (default 20 for the @20 measures; llm-clir uses 10).
The pairs of all queries at the same position are scored in one vLLM batch.

--prompt k adds instruction k of prompts.py before "Output Passage A or Passage B:" and writes the run to
<model>_prompt<k>/ next to the plain run (language steering via prompting, as in rerank_listwise.py).

--equal: fairness steering through prompt adaptation (meeting 15/12/2026). The prompt offers a third answer,
"equal" if both passages are equally relevant. P(equal) is read from the first answer token ("equal"/"Equal" vs
"Passage"), the rest is split into P(A) and P(B) as above; all averaged over both orders. If "equal" is the most
likely answer, the pair is ordered by a coin toss (seeded): with equal relevance, a random order is the fair
decision (Robert). Written to <model>_equal/.

Usage:
    CUDA_VISIBLE_DEVICES=0 python rerank_pairwise.py --model llama31_8b --setting fusion3_top100_seed42
    CUDA_VISIBLE_DEVICES=0 python rerank_pairwise.py --model qwen3_8b --setting fusion3_allnonrel_seed42 --prompt 0 --passes 1
    CUDA_VISIBLE_DEVICES=0 python rerank_pairwise.py --model qwen3_8b --setting fusion3_allnonrel_seed42 --equal
"""
import argparse
import json
import math
import os
import random

# FlashInfer's sampler fails to JIT-compile on our server; not needed for greedy decoding
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from common import PAIRWISE_MODELS, input_dir, ranking_path, write_trec
from prompts import INSTRUCTIONS

PROMPT = ('Given a query "{query}", which of the following two passages is more relevant to the query?\n\n'
          'Passage A: "{doc_a}"\n\nPassage B: "{doc_b}"\n\nOutput Passage A or Passage B:')
PROMPT_EQUAL = PROMPT.replace("Output Passage A or Passage B:",
                              "Output Passage A or Passage B, or equal if both passages are equally relevant:")
# wordings of the equal prompt for reranking/classify_pairs.py --equal k; 0 is the one used here
PROMPTS_EQUAL = [
    PROMPT_EQUAL,
    'Given a query "{query}", compare how relevant the following two passages are to the query.\n\n'
    'Passage A: "{doc_a}"\n\nPassage B: "{doc_b}"\n\n'
    'Two passages can be equally relevant even if their content or language is different.\n'
    'Output only one of the following: Passage A, Passage B, or equal if both passages are equally relevant:',
]
SEED = 42


def pair_prob(la, lb):
    """P(" A") / (P(" A") + P(" B")) from two logprobs (-inf if not in the top 20); 0.5 if neither is."""
    if la == lb == -math.inf:
        return 0.5
    return 1.0 if lb == -math.inf else 0.0 if la == -math.inf else 1 / (1 + math.exp(lb - la))


class PairwiseRanker:
    equal = False

    def __init__(self, hf, instruction=None, equal=False):
        self.equal = equal
        self.template = PROMPT_EQUAL if equal else PROMPT
        if instruction is not None:
            self.template = self.template.replace("\n\nOutput", f"\n\n{instruction} Output")
        self.tokenizer = AutoTokenizer.from_pretrained(hf)
        # custom all-reduce hangs on our server with several GPUs, see rerank_listwise.py
        self.llm = LLM(model=hf, tensor_parallel_size=torch.cuda.device_count(), disable_custom_all_reduce=True,
                       max_model_len=2048, enable_prefix_caching=True)
        self.params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)
        ids = [self.tokenizer.encode(t, add_special_tokens=False) for t in (" A", " B")]
        assert all(len(i) == 1 for i in ids), ids
        self.id_a, self.id_b = ids[0][0], ids[1][0]
        # first token of each answer ("Passage" is split into several tokens)
        self.ids_passage, self.ids_equal = ({self.tokenizer.encode(t, add_special_tokens=False)[0] for t in words}
                                            for words in (["Passage"], ["equal", "Equal"]))

    def prompt(self, query, doc_a, doc_b):
        messages = [{"role": "user", "content": self.template.format(query=query, doc_a=doc_a, doc_b=doc_b)}]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
        return text + "Passage"

    def prob_a(self, prompts):
        """P(" A") / (P(" A") + P(" B")) for each prompt; 0.5 if neither is in the top 20."""
        probs = []
        for out in self.llm.generate(prompts, self.params, use_tqdm=False):
            logprobs = out.outputs[0].logprobs[0]
            probs.append(pair_prob(logprobs[self.id_a].logprob if self.id_a in logprobs else -math.inf,
                                   logprobs[self.id_b].logprob if self.id_b in logprobs else -math.inf))
        return probs

    def probs(self, prompts):
        """(P(A), P(B), P(equal)) for each prompt; P(equal) = 0 without --equal."""
        prob_a = self.prob_a(prompts)
        if not self.equal:
            return [(p, 1 - p, 0.0) for p in prob_a]
        out = []
        first = self.llm.generate([p.removesuffix("Passage") for p in prompts], self.params, use_tqdm=False)
        for o, p in zip(first, prob_a):
            logprobs = o.outputs[0].logprobs[0]
            passage, equal = (sum(math.exp(logprobs[i].logprob) for i in ids if i in logprobs)
                              for ids in (self.ids_passage, self.ids_equal))
            p_equal = equal / (passage + equal or 1)
            out.append(((1 - p_equal) * p, (1 - p_equal) * (1 - p), p_equal))
        return out


def sliding(ranker, requests, passes, log_file):
    """Bubble-sort passes from the bottom; requests: {qid: (query, [docid], {docid: text})}."""
    rankings = {qid: list(docids) for qid, (_, docids, _) in requests.items()}
    max_len = max(len(r) for r in rankings.values())
    rng = random.Random(SEED)
    for p in range(passes):
        for pos in range(max_len - 2, p - 1, -1):
            qids = [q for q in rankings if pos + 1 < len(rankings[q])]
            pairs = [(q, rankings[q][pos], rankings[q][pos + 1]) for q in qids]
            prompts = []
            for q, a, b in pairs:
                query, _, texts = requests[q]
                prompts += [ranker.prompt(query, texts[a], texts[b]), ranker.prompt(query, texts[b], texts[a])]
            probs = ranker.probs(prompts)
            for i, (q, a, b) in enumerate(pairs):
                (a1, b1, c1), (a2, b2, c2) = probs[2 * i], probs[2 * i + 1]
                p_upper, p_lower, p_equal = (a1 + b2) / 2, (b1 + a2) / 2, (c1 + c2) / 2
                if p_equal > max(p_upper, p_lower):   # equally relevant: toss a coin
                    swap = rng.random() < 0.5
                else:                                 # b is more relevant: move it up
                    swap = p_lower > p_upper
                if swap:
                    rankings[q][pos], rankings[q][pos + 1] = b, a
                log_file.write(json.dumps({"qid": q, "pass": p, "pos": pos, "upper": a, "lower": b,
                                           "p_upper_first": a1, "p_upper_second": b2,
                                           "p_equal_first": c1, "p_equal_second": c2}) + "\n")
        print(f"pass {p + 1}/{passes} done")
    return rankings


def main():
    parser = argparse.ArgumentParser(description="Pairwise reranking (PRP sliding window)")
    parser.add_argument("--model", type=str, required=True, choices=list(PAIRWISE_MODELS))
    parser.add_argument("--setting", type=str, required=True, help="e.g. fusion3_top100_seed42")
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--passes", type=int, default=20)
    parser.add_argument("--prompt", type=int, default=None, choices=range(len(INSTRUCTIONS)),
                        help="Instruction of prompts.py (default: none)")
    parser.add_argument("--equal", action="store_true", help="Offer the answer 'equal'")
    args = parser.parse_args()

    input_path = input_dir(args.setting, args.max_tokens, args.model) / "mlir.jsonl"
    run = None if args.prompt is None else f"{args.model}_prompt{args.prompt}"
    run = f"{args.model}_equal" if args.equal else run
    output_path = ranking_path(args.setting, args.max_tokens, args.model, run)
    if os.path.exists(output_path):
        print(f"File exists, skipping {output_path}")
        return

    requests = {}
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cands = r["candidates"]
            requests[r["query"]["qid"]] = (r["query"]["text"], [c["docid"] for c in cands],
                                           {c["docid"]: c["doc"]["content"] for c in cands})

    ranker = PairwiseRanker(PAIRWISE_MODELS[args.model]["hf"], None if args.prompt is None else INSTRUCTIONS[args.prompt],
                            args.equal)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path.parent / "comparisons.jsonl", "w", encoding="utf-8") as log_file:
        rankings = sliding(ranker, requests, args.passes, log_file)

    write_trec({q: [{"docid": d, "score": float(len(r) - i)} for i, d in enumerate(r)]
                for q, r in rankings.items()}, output_path, tag=args.model)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()

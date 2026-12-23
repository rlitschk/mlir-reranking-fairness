"""Pairwise classification with a pairwise reranker (no reranking): A more relevant, B more relevant or equal.

Both modes of PRP (Qin et al., 2024, Section 3.1), for both document orders:
  generation   the model generates its answer
  scoring      the most likely of the possible answers (PairwiseRanker.probs)
In both modes a document is more relevant only if both orders agree on it; everything else (conflict, "equal",
invalid answer) is a tie, i.e. "equal". Prompts and truncation as in rerank_pairwise.py; --equal adds the answer
"equal".

Output: DATA_LOCATION/results/pairwise_classification/<model>[_equal].jsonl, per mode the answers of both orders
(None = invalid) and the prediction, with the generated texts ("outputs") and P(A), P(B), P(equal) ("probs")

Usage (from the repository root):
    CUDA_VISIBLE_DEVICES=0 python -m reranking.classify_pairs --model qwen3_8b
    CUDA_VISIBLE_DEVICES=0 python -m reranking.classify_pairs --model qwen3_8b --equal
"""
import argparse
import json
import re
from collections import Counter

from common import CANDIDATES_DIR, DATA_LOCATION, DOCS_DIR, LANGS, PAIRWISE_MODELS
from processing_listwise import load_doc_texts, truncate
from rerank_pairwise import PairwiseRanker, SamplingParams


def parse(output, first, second):
    """Generated answer -> class; first, second: classes of the documents shown as Passage A and Passage B."""
    match = re.match(r"\W*(?:output\W+)?(passage a\b|passage b\b|equal)", output.lower())
    return {"passage a": first, "passage b": second, "equal": "equal"}[match.group(1)] if match else None


def decide(answers):
    return answers[0] if answers[0] == answers[1] and answers[0] else "equal"


def main():
    parser = argparse.ArgumentParser(description="Pairwise relevance classification")
    parser.add_argument("--model", type=str, required=True, choices=list(PAIRWISE_MODELS))
    parser.add_argument("--equal", action="store_true", help="Offer the answer 'equal'")
    parser.add_argument("--max_tokens", type=int, default=128)
    args = parser.parse_args()

    with open(CANDIDATES_DIR / "pairwise_classification" / "pairs.jsonl", encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f]
    docs = {}
    for lang in LANGS:
        docs.update(load_doc_texts(DOCS_DIR / f"{lang}.jsonl"))

    ranker = PairwiseRanker(PAIRWISE_MODELS[args.model]["hf"], equal=args.equal)
    prompts = []
    for p in pairs:
        a, b = (truncate(docs[p[d]]["content"], ranker.tokenizer, args.max_tokens)[0] for d in ("doc_a", "doc_b"))
        prompts += [ranker.prompt(p["query"], a, b), ranker.prompt(p["query"], b, a)]
    # ranker.prompt ends with the answer prefix "Passage"; here the model writes the whole answer
    generated = ranker.llm.generate([p.removesuffix("Passage") for p in prompts],
                                    SamplingParams(max_tokens=10, temperature=0.0))
    outputs = [g.outputs[0].text for g in generated]
    # second order: Passage A is document B
    probs = [(p, q, e) if i % 2 == 0 else (q, p, e) for i, (p, q, e) in enumerate(ranker.probs(prompts))]
    scored = [max(zip(p, ("A", "B", "equal")), key=lambda x: x[0])[1] for p in probs]

    out_path = DATA_LOCATION / "results" / "pairwise_classification" / f"{args.model}{'_equal' * args.equal}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"generation": Counter(), "scoring": Counter()}
    with open(out_path, "w", encoding="utf-8") as f:
        for i, p in enumerate(pairs):
            both = slice(2 * i, 2 * i + 2)
            answers = {"generation": [parse(outputs[2 * i], "A", "B"), parse(outputs[2 * i + 1], "B", "A")],
                       "scoring": scored[both]}
            for mode, (x, y) in answers.items():
                counts[mode]["invalid answer" if None in (x, y) else "both orders agree" if x == y else "conflict"] += 1
                p[f"answers_{mode}"], p[f"pred_{mode}"] = [x, y], decide([x, y])
            f.write(json.dumps({**p, "outputs": outputs[both], "probs": probs[both]}, ensure_ascii=False) + "\n")
    for mode, c in counts.items():
        print(mode, dict(c))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

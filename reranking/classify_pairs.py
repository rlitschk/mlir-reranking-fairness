"""Pairwise classification with a pairwise reranker (no reranking): A more relevant, B more relevant or equal.

Both modes of PRP (Qin et al., 2024, Section 3.1), for both document orders:
  generation   the model generates its answer
  scoring      the most likely of the possible answers (PairwiseRanker.probs)
The answers of both orders are combined in evaluation/evaluate_classification.py. Prompts and truncation as in
rerank_pairwise.py; --equal [k] adds the answer "equal", with wording k of PROMPTS_EQUAL (default 0).
--dev uses the development set (prompt selection), --control the relevant vs non-relevant pairs.

Output: DATA_LOCATION/results/pairwise_classification[_dev|_control]/<model>[_equal[k]][_tok<max_tokens>].jsonl, per mode
the answers of both orders (None = invalid), with the generated texts ("outputs") and P(A), P(B), P(equal) ("probs")

Usage (from the repository root):
    CUDA_VISIBLE_DEVICES=0 python -m reranking.classify_pairs --model qwen3_8b
    CUDA_VISIBLE_DEVICES=0 python -m reranking.classify_pairs --model qwen3_8b --equal
    CUDA_VISIBLE_DEVICES=0 python -m reranking.classify_pairs --model qwen3_8b --equal 1 --dev
"""
import argparse
import json
import re
from collections import Counter

from common import CANDIDATES_DIR, DATA_LOCATION, DOCS_DIR, LANGS, PAIRWISE_MODELS
from processing_listwise import load_doc_texts, truncate
from rerank_pairwise import PROMPTS_EQUAL, PairwiseRanker, SamplingParams


def parse(output, first, second):
    """Generated answer -> class; first, second: classes of the documents shown as Passage A and Passage B."""
    match = re.match(r"\W*(?:output\W+)?(passage a\b|passage b\b|equal)", output.lower())
    return {"passage a": first, "passage b": second, "equal": "equal"}[match.group(1)] if match else None


def main():
    parser = argparse.ArgumentParser(description="Pairwise relevance classification")
    parser.add_argument("--model", type=str, required=True, choices=list(PAIRWISE_MODELS))
    parser.add_argument("--equal", type=int, nargs="?", const=0, default=None, choices=range(len(PROMPTS_EQUAL)),
                        help="Offer the answer 'equal', with this wording of PROMPTS_EQUAL (default: 0)")
    parser.add_argument("--dev", action="store_true", help="Development set")
    parser.add_argument("--control", action="store_true", help="Relevant vs non-relevant pairs")
    parser.add_argument("--max_tokens", type=int, default=128, help="Tokens per document")
    args = parser.parse_args()

    name = "pairwise_classification" + "_dev" * args.dev + "_control" * args.control
    with open(CANDIDATES_DIR / name / "pairs.jsonl", encoding="utf-8") as f:
        pairs = [json.loads(line) for line in f]
    docs = {}
    for lang in LANGS:
        docs.update(load_doc_texts(DOCS_DIR / f"{lang}.jsonl"))

    ranker = PairwiseRanker(PAIRWISE_MODELS[args.model]["hf"], equal=args.equal is not None)
    if args.equal is not None:
        ranker.template = PROMPTS_EQUAL[args.equal]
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

    suffix = "" if args.equal is None else f"_equal{args.equal or ''}"
    suffix += "" if args.max_tokens == 128 else f"_tok{args.max_tokens}"
    out_path = DATA_LOCATION / "results" / name / f"{args.model}{suffix}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"generation": Counter(), "scoring": Counter()}
    with open(out_path, "w", encoding="utf-8") as f:
        for i, p in enumerate(pairs):
            both = slice(2 * i, 2 * i + 2)
            answers = {"generation": [parse(outputs[2 * i], "A", "B"), parse(outputs[2 * i + 1], "B", "A")],
                       "scoring": scored[both]}
            for mode, (x, y) in answers.items():
                counts[mode]["invalid answer" if None in (x, y) else "both orders agree" if x == y else "conflict"] += 1
                p[f"answers_{mode}"] = [x, y]
            f.write(json.dumps({**p, "outputs": outputs[both], "probs": probs[both]}, ensure_ascii=False) + "\n")
    for mode, c in counts.items():
        print(mode, dict(c))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

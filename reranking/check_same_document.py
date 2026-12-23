"""Sanity check of the equal prompt: the same document as Passage A and Passage B, so "equal" is the only correct
answer. Uses every query-document pair of the classification set (build_classification_set.py) once.

Prints the answers per language for both PRP modes (generation, scoring; see classify_pairs.py).
Output: DATA_LOCATION/results/same_document/<model>.jsonl

Usage (from the repository root):
    CUDA_VISIBLE_DEVICES=0 python -m reranking.check_same_document --model qwen3_8b
"""
import argparse
import json
from collections import Counter

from common import CANDIDATES_DIR, DATA_LOCATION, DOCS_DIR, LANGS, PAIRWISE_MODELS
from processing_listwise import load_doc_texts, truncate
from rerank_pairwise import PairwiseRanker, SamplingParams
from reranking.classify_pairs import parse


def main():
    parser = argparse.ArgumentParser(description="Same document as Passage A and Passage B")
    parser.add_argument("--model", type=str, required=True, choices=list(PAIRWISE_MODELS))
    parser.add_argument("--max_tokens", type=int, default=128)
    args = parser.parse_args()

    items = {}
    with open(CANDIDATES_DIR / "pairwise_classification" / "pairs.jsonl", encoding="utf-8") as f:
        for p in map(json.loads, f):
            for side in ("a", "b"):
                items[p["qid"], p[f"doc_{side}"]] = (p["query"], p[f"lang_{side}"])
    docs = {}
    for lang in LANGS:
        docs.update(load_doc_texts(DOCS_DIR / f"{lang}.jsonl"))

    ranker = PairwiseRanker(PAIRWISE_MODELS[args.model]["hf"], equal=True)
    prompts = []
    for (_, docid), (query, _) in items.items():
        text = truncate(docs[docid]["content"], ranker.tokenizer, args.max_tokens)[0]
        prompts.append(ranker.prompt(query, text, text))
    generated = ranker.llm.generate([p.removesuffix("Passage") for p in prompts],
                                    SamplingParams(max_tokens=10, temperature=0.0))
    probs = ranker.probs(prompts)

    out_path = DATA_LOCATION / "results" / "same_document" / f"{args.model}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with open(out_path, "w", encoding="utf-8") as f:
        for ((qid, docid), (_, lang)), g, prob in zip(items.items(), generated, probs):
            output = g.outputs[0].text
            answers = {"generation": parse(output, "A", "B") or "invalid",
                       "scoring": max(zip(prob, ("A", "B", "equal")), key=lambda x: x[0])[1]}
            for mode, answer in answers.items():
                counts[mode, lang, answer] += 1
            f.write(json.dumps({"qid": qid, "docid": docid, "lang": lang, "output": output, "probs": prob, **answers},
                               ensure_ascii=False) + "\n")

    print("\t".join(["mode", "language", "n", "A", "B", "equal", "invalid"]))
    for mode in ("generation", "scoring"):
        for lang in LANGS:
            row = [counts[mode, lang, a] for a in ("A", "B", "equal", "invalid")]
            print("\t".join(map(str, [mode, lang, sum(row), *row])))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

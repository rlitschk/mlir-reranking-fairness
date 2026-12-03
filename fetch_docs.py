"""Stream each NeuCLIR-1 language file once and keep only the candidate documents.

Reads the .jsonl.gz files directly: the HF dataset loader fails on the `time` field of some
documents. Output: DATA_LOCATION/docs/{lang}.jsonl with {"docid", "title", "text"}.

Usage:
    python fetch_docs.py --setting fusion3_top100_seed42
"""
import argparse
import gzip
import json

from huggingface_hub import hf_hub_download

from common import CANDIDATES_DIR, DOCS_DIR, HF_DOCS, LANGS, read_json


def main():
    parser = argparse.ArgumentParser(description="Fetch candidate documents from NeuCLIR-1")
    parser.add_argument("--setting", type=str, nargs="+", required=True,
                        help="One or more subdirectories of candidates/ (e.g. fusion3_top100_seed42)")
    args = parser.parse_args()

    needed = {lang: set() for lang in LANGS}
    for setting in args.setting:
        for docid, lang in read_json(CANDIDATES_DIR / setting / "lang_mapping.json").items():
            needed[lang].add(docid)

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    for lang in LANGS:
        out_path = DOCS_DIR / f"{lang}.jsonl"
        # keep docs fetched earlier, only add missing ones
        have = set()
        if out_path.exists():
            with open(out_path, "r", encoding="utf-8") as f:
                have = {json.loads(line)["docid"] for line in f}
        missing = needed[lang] - have
        if not missing:
            print(f"[{lang}] all {len(needed[lang])} docs already present, skipping")
            continue

        print(f"[{lang}] downloading collection (this can take a while) ...")
        local = hf_hub_download(repo_id=HF_DOCS, repo_type="dataset",
                                filename=f"data/{lang}-00000-of-00001.jsonl.gz")

        found = 0
        with gzip.open(local, "rt", encoding="utf-8") as fin, \
                open(out_path, "a", encoding="utf-8") as fout:
            for line in fin:
                doc = json.loads(line)
                if doc["id"] in missing:
                    fout.write(json.dumps({"docid": doc["id"], "title": doc.get("title", ""),
                                           "text": doc.get("text", "")}, ensure_ascii=False) + "\n")
                    found += 1
                    if found == len(missing):
                        break
        print(f"[{lang}] found {found}/{len(missing)} missing docs -> {out_path}")


if __name__ == "__main__":
    main()

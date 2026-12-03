"""Download NeuCLIRBench queries, qrels and per-language first-stage runs to DATA_LOCATION/raw
(https://huggingface.co/datasets/neuclir/bench). Documents: fetch_docs.py.

Usage:
    python download_data.py --run_handle fusion3
"""
import argparse
import shutil

from huggingface_hub import hf_hub_download

from common import HF_BENCH, LANGS, RAW_DIR


def fetch(filename):
    local = hf_hub_download(repo_id=HF_BENCH, repo_type="dataset", filename=filename)
    out_path = RAW_DIR / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # copyfile, not copy: copy would also take over the read-only mode of the HF cache file,
    # so the next run could not overwrite it
    shutil.copyfile(local, out_path)
    print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Download NeuCLIRBench queries, qrels and runs")
    parser.add_argument("--run_handle", type=str, default="fusion3",
                        help="First-stage run handle in neuclir/bench/runs (default: fusion3)")
    args = parser.parse_args()

    fetch("data/news.eng.tsv")
    fetch("data/qrels.mlir.gains.txt")
    for lang in LANGS:
        fetch(f"data/qrels.{lang}.gains.txt")
        fetch(f"runs/{args.run_handle}_clir_{lang}.trec")

    print(f"All files saved under {RAW_DIR}")


if __name__ == "__main__":
    main()

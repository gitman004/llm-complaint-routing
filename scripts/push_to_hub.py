"""Publishes the LoRA adapter and its model card to the Hugging Face Hub.

Requires a write token: run `huggingface-cli login` first.
Usage: python scripts/push_to_hub.py --repo Kayen04/qwen2.5-0.5b-complaint-router
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--adapter", default="adapter")
    args = parser.parse_args()

    api = HfApi()
    api.create_repo(args.repo, exist_ok=True)
    api.upload_folder(folder_path=args.adapter, repo_id=args.repo)
    api.upload_file(path_or_fileobj="MODEL_CARD.md", path_in_repo="README.md", repo_id=args.repo)
    for figure in Path("results/figures").glob("*.png"):
        api.upload_file(path_or_fileobj=str(figure), path_in_repo=f"figures/{figure.name}", repo_id=args.repo)
    print(f"Published: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()

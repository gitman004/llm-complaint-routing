"""Downloads CFPB complaint narratives from the Hugging Face Hub and builds the splits."""
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

REPO = "Mouwiya/cfpb-consumer-complaints"
N_SHARDS = 12


def main() -> None:
    files = sorted(s.rfilename for s in HfApi().dataset_info(REPO).siblings if s.rfilename.endswith(".parquet"))
    frames = []
    for name in files[:N_SHARDS]:
        path = hf_hub_download(REPO, name, repo_type="dataset")
        frame = pd.read_parquet(path, columns=["product", "issue", "consumer_complaint_narrative", "complaint_id"])
        frames.append(frame.dropna(subset=["consumer_complaint_narrative"]))
    raw = pd.concat(frames)
    raw.to_parquet("raw/narratives.parquet")
    print(f"{len(raw)} narratives saved to raw/narratives.parquet")


if __name__ == "__main__":
    import os

    os.makedirs("raw", exist_ok=True)
    main()

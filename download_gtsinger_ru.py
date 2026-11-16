# -*- coding: utf-8 -*-
"""
Downloads the complete Russian singing dataset from GTSinger/GTSinger on Hugging Face.
Includes all audio files, paired speech, and metadata for Russian vocal training.
"""

import os
import sys
import time
from huggingface_hub import snapshot_download

DATASET_REPO = "GTSinger/GTSinger"
TARGET_DIR = "/home/qua11ra/Code/VocaBase/VocaAI/models/datasets/gtsinger_russian"

def main():
    print(f"==============================================================")
    print(f"  Downloading full Russian subset from {DATASET_REPO}        ")
    print(f"  Target directory: {TARGET_DIR}                             ")
    print(f"==============================================================")

    os.makedirs(TARGET_DIR, exist_ok=True)
    t0 = time.time()

    downloaded_dir = snapshot_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        allow_patterns=[
            "Russian/**",
            "processed/Russian/**",
            "README.md",
            "dataset_license.md"
        ],
        local_dir=TARGET_DIR,
        max_workers=8,
        resume_download=True
    )

    elapsed = time.time() - t0
    print(f"\n[Success] Russian dataset downloaded to: {downloaded_dir}")
    print(f"Total time elapsed: {elapsed:.2f} seconds.")

    # Count downloaded files
    total_wavs = 0
    total_size = 0
    for root, dirs, files in os.walk(TARGET_DIR):
        for f in files:
            fp = os.path.join(root, f)
            total_size += os.path.getsize(fp)
            if f.lower().endswith(".wav"):
                total_wavs += 1

    print(f"Total .wav audio files: {total_wavs}")
    print(f"Total disk usage: {total_size / (1024 * 1024):.2f} MB ({total_size / (1024 * 1024 * 1024):.2f} GB)")

if __name__ == "__main__":
    main()

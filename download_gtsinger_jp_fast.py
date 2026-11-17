# -*- coding: utf-8 -*-
"""
High-throughput concurrent downloader for GTSinger Japanese Singing Dataset.
Downloads metadata, phone_set, and all Japanese singing audio files using a thread pool with retry and resume.
"""

import os
import sys
import json
import time
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from huggingface_hub import hf_hub_download

REPO_ID = "GTSinger/GTSinger"
TARGET_DIR = "/home/qua11ra/Code/VocaBase/VocaAI/models/datasets/gtsinger_japanese"
MAX_WORKERS = 6


def download_single_file(rel_fn, target_dir):
    dest = os.path.join(target_dir, rel_fn)
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        return rel_fn, "cached", os.path.getsize(dest)

    for attempt in range(5):
        try:
            hf_hub_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                filename=rel_fn,
                local_dir=target_dir
            )
            if os.path.exists(dest) and os.path.getsize(dest) > 1024:
                return rel_fn, "downloaded", os.path.getsize(dest)
        except Exception as e:
            if attempt == 4:
                return rel_fn, f"error: {e}", 0
            time.sleep(2 * (attempt + 1))
    return rel_fn, "failed", 0


def download_metadata():
    print(f"Downloading Japanese metadata and phone_set from {REPO_ID}...")
    os.makedirs(TARGET_DIR, exist_ok=True)
    
    meta_rel = "processed/Japanese/metadata.json"
    phone_rel = "processed/Japanese/phone_set.json"
    
    meta_path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=meta_rel,
        local_dir=TARGET_DIR
    )
    phone_path = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=phone_rel,
        local_dir=TARGET_DIR
    )
    print(f"Saved metadata to: {meta_path}")
    print(f"Saved phone_set to: {phone_path}")
    return meta_path, phone_path


def main():
    print("==============================================================")
    print("  GTSINGER JAPANESE DATASET DOWNLOADER (High Concurrency)     ")
    print(f"  Target: {TARGET_DIR}                                       ")
    print(f"  Workers: {MAX_WORKERS}                                     ")
    print("==============================================================")

    # 1. Download metadata and phone set first
    meta_path, phone_path = download_metadata()

    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # 2. Collect unique audio filenames
    files_to_download = []
    seen = set()
    for item in metadata:
        w_fn = item.get("wav_fn")
        if w_fn and w_fn not in seen:
            files_to_download.append(w_fn)
            seen.add(w_fn)

    total_files = len(files_to_download)
    print(f"Total unique Japanese singing audio files to download: {total_files}")

    t_start = time.time()
    downloaded_count = 0
    cached_count = 0
    error_count = 0
    total_bytes = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(download_single_file, fn, TARGET_DIR): fn for fn in files_to_download}

        done = 0
        for future in as_completed(futures):
            done += 1
            fn, status, size = future.result()
            total_bytes += size
            if status == "downloaded":
                downloaded_count += 1
            elif status == "cached":
                cached_count += 1
            else:
                error_count += 1
                print(f"[Warning] Failed: {fn} -> {status}")

            if done % 100 == 0 or done == total_files:
                elapsed = time.time() - t_start
                rate = done / max(elapsed, 0.01)
                eta = (total_files - done) / max(rate, 0.01)
                print(f"[{done}/{total_files}] ({done*100/total_files:.1f}%) | "
                      f"New: {downloaded_count}, Cached: {cached_count}, Err: {error_count} | "
                      f"Speed: {rate:.1f} files/s | ETA: {eta/60:.1f} min")

    total_time = time.time() - t_start
    print("\n==============================================================")
    print("  DOWNLOAD COMPLETED                                          ")
    print(f"  Total Files:  {total_files}")
    print(f"  Downloaded:   {downloaded_count}")
    print(f"  Cached/Exist: {cached_count}")
    print(f"  Errors:       {error_count}")
    print(f"  Total Size:   {total_bytes / (1024*1024):.1f} MB ({total_bytes / (1024*1024*1024):.2f} GB)")
    print(f"  Total Time:   {total_time:.1f} s ({total_time/60:.2f} min)")
    print("==============================================================")


if __name__ == "__main__":
    main()

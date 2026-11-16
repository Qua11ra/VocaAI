# -*- coding: utf-8 -*-
"""
High-throughput concurrent downloader for GTSinger Russian Singing Dataset.
Downloads all 1,690 singing audio files using a thread pool with retry and resume.
"""

import os
import sys
import json
import time
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from huggingface_hub import hf_hub_download

REPO_ID = "GTSinger/GTSinger"
META_SOURCE = "/home/qua11ra/Code/VocaBase/VocaAI/models/benchmark/data/gtsinger_subset/Russian_meta/processed/Russian/metadata.json"
PHONE_SET_SOURCE = "/home/qua11ra/Code/VocaBase/VocaAI/models/benchmark/data/gtsinger_subset/Russian_meta/processed/Russian/phone_set.json"
TARGET_DIR = "/home/qua11ra/Code/VocaBase/VocaAI/models/datasets/gtsinger_russian"

MAX_WORKERS = 16


def download_single_file(rel_fn, target_dir):
    dest = os.path.join(target_dir, rel_fn)
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        return rel_fn, "cached", os.path.getsize(dest)

    for attempt in range(3):
        try:
            hf_hub_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                filename=rel_fn,
                local_dir=target_dir
            )
            if os.path.exists(dest):
                return rel_fn, "downloaded", os.path.getsize(dest)
        except Exception as e:
            if attempt == 2:
                return rel_fn, f"error: {e}", 0
            time.sleep(1 + attempt)
    return rel_fn, "failed", 0


def main():
    print("==============================================================")
    print("  GTSINGER RUSSIAN DATASET DOWNLOADER (High Concurrency)      ")
    print(f"  Target: {TARGET_DIR}                                       ")
    print(f"  Workers: {MAX_WORKERS}                                     ")
    print("==============================================================")

    os.makedirs(TARGET_DIR, exist_ok=True)
    processed_ru = os.path.join(TARGET_DIR, "processed", "Russian")
    os.makedirs(processed_ru, exist_ok=True)

    # Copy metadata and phone_set
    if os.path.exists(META_SOURCE):
        shutil.copy(META_SOURCE, os.path.join(processed_ru, "metadata.json"))
    if os.path.exists(PHONE_SET_SOURCE):
        shutil.copy(PHONE_SET_SOURCE, os.path.join(processed_ru, "phone_set.json"))

    with open(META_SOURCE, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # Collect unique filenames
    files_to_download = []
    seen = set()
    for item in metadata:
        w_fn = item.get("wav_fn")
        if w_fn and w_fn not in seen:
            files_to_download.append(w_fn)
            seen.add(w_fn)

    total_files = len(files_to_download)
    print(f"Total unique singing audio files to download: {total_files}")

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

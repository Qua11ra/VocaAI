# -*- coding: utf-8 -*-
"""
Prepares data_jp directory for SOFA binarization and training on GTSinger Japanese dataset.
Supports multiple singers (JA-Soprano-1, JA-Tenor-1).
"""

import os
import json
import csv
from pathlib import Path

DATASET_DIR = "/home/qua11ra/Code/VocaBase/VocaAI/models/datasets/gtsinger_japanese"
META_PATH = os.path.join(DATASET_DIR, "processed", "Japanese", "metadata.json")
OUT_BASE = "/home/qua11ra/Code/VocaBase/VocaAI/models/SOFA/data_jp"


def main():
    print(f"Setting up GTSinger Japanese dataset for SOFA in {OUT_BASE}...")
    os.makedirs(os.path.join(OUT_BASE, "binary"), exist_ok=True)

    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    # Separate rows by singer
    singer_rows = {}
    singer_symlinks = {}

    total_valid = 0
    total_missing_wavs = 0

    for item in metadata:
        singer = item.get("singer", "JA-Soprano-1")
        if singer not in singer_rows:
            singer_rows[singer] = []
            singer_symlinks[singer] = 0
            label_dir = os.path.join(OUT_BASE, "full_label", singer)
            os.makedirs(os.path.join(label_dir, "wavs"), exist_ok=True)

        wavs_dir = os.path.join(OUT_BASE, "full_label", singer, "wavs")

        # Generate safe unique filename
        # item_name: Japanese#JA-Soprano-1#Breathy#さよならの夏～コクリコ坂から～#Breathy_Group#0000
        safe_name = item["item_name"].replace("#", "_").replace(" ", "_").replace("/", "_")
        rel_wav = item.get("wav_fn")
        abs_wav = os.path.abspath(os.path.join(DATASET_DIR, rel_wav))

        if not os.path.exists(abs_wav):
            total_missing_wavs += 1
            continue

        target_wav_link = os.path.join(wavs_dir, f"{safe_name}.wav")
        if not os.path.exists(target_wav_link):
            os.symlink(abs_wav, target_wav_link)
            singer_symlinks[singer] += 1

        ph_seq = " ".join(item.get("ph", []))
        ph_dur = " ".join(str(round(d, 5)) for d in item.get("ph_durs", []))
        singer_rows[singer].append({
            "name": safe_name,
            "ph_seq": ph_seq,
            "ph_dur": ph_dur
        })
        total_valid += 1

    # Write transcriptions.csv for each singer
    for singer, rows in singer_rows.items():
        trans_csv = os.path.join(OUT_BASE, "full_label", singer, "transcriptions.csv")
        with open(trans_csv, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["name", "ph_seq", "ph_dur"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"[Singer: {singer}] Created {len(rows)} entries in {trans_csv} (new symlinks: {singer_symlinks[singer]})")

    print(f"\nTotal valid processed items: {total_valid} / {len(metadata)}")
    if total_missing_wavs > 0:
        print(f"[Note] {total_missing_wavs} audio files not found on disk yet (downloader in progress).")


if __name__ == "__main__":
    main()

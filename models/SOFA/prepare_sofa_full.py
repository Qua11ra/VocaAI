# -*- coding: utf-8 -*-
"""
Prepares data_ru_full directory for SOFA binarization and training on all 1690 files.
"""

import os
import json
import csv

DATASET_DIR = "/home/qua11ra/Code/VocaBase/VocaAI/models/datasets/gtsinger_russian"
META_PATH = os.path.join(DATASET_DIR, "processed", "Russian", "metadata.json")
OUT_BASE = "/home/qua11ra/Code/VocaBase/VocaAI/models/SOFA/data_ru_full"
RU_LABEL_DIR = os.path.join(OUT_BASE, "full_label", "RU-Alto-1")
WAVS_DIR = os.path.join(RU_LABEL_DIR, "wavs")
TRANS_CSV = os.path.join(RU_LABEL_DIR, "transcriptions.csv")

def main():
    print(f"Setting up full dataset for SOFA in {OUT_BASE}...")
    os.makedirs(WAVS_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUT_BASE, "binary"), exist_ok=True)

    with open(META_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    rows = []
    symlinks_created = 0

    for item in metadata:
        # Generate safe unique filename
        # item_name: Russian#RU-Alto-1#Breathy#Аня Облонская#Breathy_Group#0000
        safe_name = item["item_name"].replace("#", "_").replace(" ", "_")
        rel_wav = item.get("wav_fn")
        abs_wav = os.path.abspath(os.path.join(DATASET_DIR, rel_wav))

        if not os.path.exists(abs_wav):
            continue

        target_wav_link = os.path.join(WAVS_DIR, f"{safe_name}.wav")
        if not os.path.exists(target_wav_link):
            os.symlink(abs_wav, target_wav_link)
            symlinks_created += 1

        ph_seq = " ".join(item.get("ph", []))
        ph_dur = " ".join(str(round(d, 5)) for d in item.get("ph_durs", []))
        rows.append({
            "name": safe_name,
            "ph_seq": ph_seq,
            "ph_dur": ph_dur
        })

    with open(TRANS_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "ph_seq", "ph_dur"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Success] Created {len(rows)} entries in {TRANS_CSV}")
    print(f"Created {symlinks_created} symlinks in {WAVS_DIR}")

if __name__ == "__main__":
    main()

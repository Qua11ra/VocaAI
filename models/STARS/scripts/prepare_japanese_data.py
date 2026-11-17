# -*- coding: utf-8 -*-
"""
Prepares GTSinger Japanese dataset for STARS framework.
Performs phoneme alignment normalization, tech feature aggregation, and metadata formatting.
"""

import json
import os
import sys
import shutil
from pathlib import Path
from tqdm import tqdm

SINGER_INFO = {
    "JA-Soprano-1": {"language": "Japanese", "gender": "female"},
    "JA-Tenor-1": {"language": "Japanese", "gender": "male"}
}

TECH_FEATURES = [
    "mix_tech", "falsetto_tech", "breathy_tech", "bubble_tech",
    "strong_tech", "weak_tech", "vibrato_tech", "pharyngeal_tech", "glissando_tech"
]


def main():
    root_dir = Path("/home/qua11ra/Code/VocaBase/VocaAI")
    dataset_dir = root_dir / "models/datasets/gtsinger_japanese"
    input_meta = dataset_dir / "processed/Japanese/metadata.json"
    input_phone_set = dataset_dir / "processed/Japanese/phone_set.json"

    output_dir = root_dir / "models/STARS/data/processed/japanese"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_meta = output_dir / "metadata_processed.json"
    output_phone_set = output_dir / "phone_set.json"

    # 1. Copy phone_set.json
    print(f"Copying phone_set.json to {output_phone_set}...")
    shutil.copyfile(input_phone_set, output_phone_set)
    with open(output_phone_set, "r", encoding="utf-8") as f:
        phone_set = json.load(f)
    print(f"Loaded phone set with {len(phone_set)} phonemes.")

    # 2. Process metadata
    print(f"Loading metadata from {input_meta}...")
    with open(input_meta, "r", encoding="utf-8") as f:
        items = json.load(f)

    new_items = []
    error_count = 0
    missing_files = []

    for item in tqdm(items, desc="Processing Japanese metadata"):
        # Fix wav_fn to absolute path
        wav_rel = item.get("wav_fn", "")
        wav_abs = str((dataset_dir / wav_rel).resolve())
        if not os.path.exists(wav_abs):
            missing_files.append(wav_abs)
            continue
        item["wav_fn"] = wav_abs

        ph = item.get("ph", [])
        ph2words = item.get("ph2words", [])
        ph_durs = item.get("ph_durs", [])
        ep_types = item.get("ep_types", [])

        if not (len(ph) == len(ph2words) == len(ph_durs) == len(ep_types)):
            error_count += 1
            continue

        gt_ph = []
        gt_ph2words = []
        gt_ph_durs = []
        note_num = []
        item_tech = {tf: [] for tf in TECH_FEATURES}

        i = 0
        while i < len(ep_types):
            # Merge consecutive identical phones in same word when ep_types == 3 (slur/melisma)
            if (i != 0 and
                ep_types[i] == 3 and
                ep_types[i - 1] == 3 and
                ph[i] == ph[i - 1] and
                ph2words[i] == ph2words[i - 1]):

                gt_ph_durs[-1] += ph_durs[i]
                note_num[-1] += 1
            else:
                gt_ph.append(ph[i])
                gt_ph2words.append(ph2words[i])
                gt_ph_durs.append(ph_durs[i])
                note_num.append(1)
                for tf in TECH_FEATURES:
                    if tf in item and item[tf]:
                        val = item[tf][i] if i < len(item[tf]) else 0
                        item_tech[tf].append(val)
                    else:
                        item_tech[tf].append(0)
            i += 1

        item["gt_ph"] = gt_ph
        item["gt_ph2words"] = gt_ph2words
        item["gt_ph_durs"] = gt_ph_durs
        item["note_num"] = note_num
        for tf in TECH_FEATURES:
            item[f"gt_{tf}"] = item_tech[tf]

        singer = item.get("singer", "JA-Soprano-1")
        sinfo = SINGER_INFO.get(singer, {"language": "Japanese", "gender": "female"})
        item["language"] = sinfo["language"]
        item["gender"] = sinfo["gender"]

        new_items.append(item)

    print(f"\nProcessing completed:")
    print(f"- Processed items: {len(new_items)} / {len(items)}")
    print(f"- Errors: {error_count}")
    print(f"- Missing files on disk: {len(missing_files)}")

    with open(output_meta, "w", encoding="utf-8") as f:
        json.dump(new_items, f, ensure_ascii=False, indent=2)
    print(f"Saved processed metadata to: {output_meta}")


if __name__ == "__main__":
    main()

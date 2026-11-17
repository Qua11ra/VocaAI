# -*- coding: utf-8 -*-
"""
Batch F0 extraction using RMVPE for Japanese singing dataset in STARS format.
Extracts pitch contour and saves to data/processed/japanese/f0.npy.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
from tqdm import tqdm

sys.path.insert(0, "/home/qua11ra/Code/VocaBase/VocaAI/models/STARS")
from modules.pe.rmvpe.inference import RMVPE

TEST_SONGS = {"テルーの呗 (歌集バージョン)", "ブルーバード"}


def get_ordered_items(items, target_train_per_tech=60):
    test_items = [it for it in items if it["item_name"].split("#")[3] in TEST_SONGS]
    train_items = [it for it in items if it["item_name"].split("#")[3] not in TEST_SONGS]

    # Balanced selection across techniques
    techs = sorted(list(set(it["item_name"].split("#")[2] for it in train_items)))
    priority_train = []
    used_names = set()
    for tech in techs:
        t_items = [it for it in train_items if it["item_name"].split("#")[2] == tech]
        chosen = t_items[:target_train_per_tech]
        priority_train.extend(chosen)
        used_names.update(it["item_name"] for it in chosen)

    remaining_train = [it for it in train_items if it["item_name"] not in used_names]

    ordered = test_items + priority_train + remaining_train
    return ordered, len(test_items) + len(priority_train)


def main():
    stars_dir = Path("/home/qua11ra/Code/VocaBase/VocaAI/models/STARS")
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(stars_dir / "data/processed/japanese/metadata_processed.json"))
    parser.add_argument("--output", default=str(stars_dir / "data/processed/japanese/f0.npy"))
    parser.add_argument("--ckpt", default=str(stars_dir / "checkpoints/rmvpe/model.pt"))
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--only_priority", action="store_true", help="Only extract priority set")
    args = parser.parse_args()

    torch.set_num_threads(8)

    with open(args.input, "r", encoding="utf-8") as f:
        items = json.load(f)

    ordered_items, priority_count = get_ordered_items(items)
    print(f"Total dataset: {len(items)} items. Priority subset (test + balanced train): {priority_count} items.")

    if args.only_priority:
        ordered_items = ordered_items[:priority_count]
    elif args.max_items:
        ordered_items = ordered_items[:args.max_items]

    f0_dict = {}
    if os.path.exists(args.output):
        try:
            f0_dict = np.load(args.output, allow_pickle=True).item()
            print(f"Loaded existing f0 cache with {len(f0_dict)} items from {args.output}")
        except Exception as e:
            print(f"Could not load existing f0 cache: {e}")
            f0_dict = {}

    to_process = [it for it in ordered_items if it["item_name"] not in f0_dict]
    print(f"Total targets: {len(ordered_items)}, already computed: {len(f0_dict)}, to compute: {len(to_process)}")

    if not to_process:
        print("All target items already computed!")
        return

    print(f"Loading RMVPE from {args.ckpt} on CPU...")
    model = RMVPE(args.ckpt, device="cpu")

    bsz = args.batch_size
    save_interval = 32
    count_since_save = 0

    with torch.inference_mode():
        for i in tqdm(range(0, len(to_process), bsz), desc="Extracting RMVPE F0"):
            batch = to_process[i:i + bsz]
            wavs = []
            lengths = []
            valid_items = []
            for item in batch:
                try:
                    w, sr = sf.read(item["wav_fn"])
                    if sr == 48000:
                        w = w[::2]
                    wav = w.astype("float32")
                    length = (len(wav) + 128 - 1) // 128
                    wavs.append(wav)
                    lengths.append(length)
                    valid_items.append(item)
                except Exception as e:
                    print(f"Error loading {item['wav_fn']}: {e}")

            if not wavs:
                continue

            f0s, _ = model.get_pitch_batch(wavs, sample_rate=24000, hop_size=128, lengths=lengths)

            for item, f0 in zip(valid_items, f0s):
                f0_dict[item["item_name"]] = f0.astype(np.float32)

            count_since_save += len(valid_items)
            if count_since_save >= save_interval:
                np.save(args.output, f0_dict)
                count_since_save = 0

    np.save(args.output, f0_dict)
    print(f"Successfully saved {len(f0_dict)} items to {args.output}")


if __name__ == "__main__":
    main()

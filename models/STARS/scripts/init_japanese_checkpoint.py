# -*- coding: utf-8 -*-
"""
Initializes Japanese STARS checkpoint from pre-trained Chinese model using Transfer Learning.
Adapts phoneme projection head to Japanese phoneme set (53 phonemes -> 56 logits).
Preserves boundary detector and blank token logits, and all underlying backbones,
note predictors, pitch embeddings, and vocal technique heads.
"""

import os
import sys
import json
import torch
import torch.nn as nn
from pathlib import Path


def main():
    stars_dir = Path("/home/qua11ra/Code/VocaBase/VocaAI/models/STARS")
    chinese_ckpt_path = stars_dir / "checkpoints/stars_chinese/model_ckpt_steps_200000.ckpt"
    phone_set_path = stars_dir / "data/processed/japanese/phone_set.json"

    if not phone_set_path.exists():
        phone_set_path = Path("/home/qua11ra/Code/VocaBase/VocaAI/models/datasets/gtsinger_japanese/processed/Japanese/phone_set.json")

    with open(phone_set_path, "r", encoding="utf-8") as f:
        phone_set = json.load(f)
    ph_count = len(phone_set)
    print(f"Japanese phoneme set size: {ph_count}")

    output_dir = stars_dir / "checkpoints/stars_japanese"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_ckpt_path = output_dir / "model_ckpt_steps_0.ckpt"

    print(f"Loading Chinese checkpoint from {chinese_ckpt_path}...")
    ckpt = torch.load(chinese_ckpt_path, map_location="cpu")

    old_state = ckpt["state_dict"]["model"]
    new_state = {}

    old_ph_head_w = old_state["ph_frame_predictor.ph_head.weight"]  # [62, 256]
    old_ph_head_b = old_state["ph_frame_predictor.ph_head.bias"]    # [62]

    # Target shape for Japanese: ph_num + 3 (boundary logit at idx 0, blank at idx 1, rest phonemes)
    target_out_features = ph_count + 3  # 53 + 3 = 56
    hidden_size = old_ph_head_w.shape[1]  # 256

    new_ph_head_w = torch.empty((target_out_features, hidden_size))
    new_ph_head_b = torch.empty(target_out_features)

    nn.init.kaiming_normal_(new_ph_head_w, mode="fan_in")
    nn.init.constant_(new_ph_head_b, 0.0)

    # Transfer boundary detector (index 0)
    new_ph_head_w[0] = old_ph_head_w[0]
    new_ph_head_b[0] = old_ph_head_b[0]

    # Transfer blank token (index 1)
    new_ph_head_w[1] = old_ph_head_w[1]
    new_ph_head_b[1] = old_ph_head_b[1]

    # Fill new state dict
    for k, v in old_state.items():
        if k == "ph_frame_predictor.ph_head.weight":
            new_state[k] = new_ph_head_w
        elif k == "ph_frame_predictor.ph_head.bias":
            new_state[k] = new_ph_head_b
        else:
            new_state[k] = v

    new_ckpt = {
        "epoch": 0,
        "global_step": 0,
        "checkpoint_callback_best": float("inf"),
        "optimizer_states": [],
        "state_dict": {
            "model": new_state
        }
    }

    print(f"Saving Japanese initialized checkpoint to {output_ckpt_path}...")
    torch.save(new_ckpt, output_ckpt_path)
    print("Checkpoint initialized successfully!")
    print(f"- Total tensors in state_dict: {len(new_state)}")
    print(f"- Target out features: {target_out_features}")
    print(f"- New ph_head weight shape: {new_ph_head_w.shape}")
    print(f"- New ph_head bias shape: {new_ph_head_b.shape}")


if __name__ == "__main__":
    main()

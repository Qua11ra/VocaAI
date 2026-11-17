"""
SOFA Forced Aligner Module
==========================
Wrapper for SOFA (Singing-oriented Forced Aligner) model.
"""

import os
import shutil
import subprocess
import time
import textgrid

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")
SOFA_DIR = os.path.join(MODELS_DIR, "SOFA")
STARS_DIR = os.path.join(MODELS_DIR, "STARS")
VENV_PYTHON = os.path.join(STARS_DIR, ".venv", "bin", "python")


class SOFAAligner:
    def __init__(self, default_ckpt=None, sofa_dir=SOFA_DIR, python_bin=VENV_PYTHON):
        self.default_ckpt = default_ckpt or os.path.join(SOFA_DIR, "ckpt", "v1.0.0_mandarin_singing.ckpt")
        self.sofa_dir = sofa_dir
        self.python_bin = python_bin

    def align(self, wav_path, phonemes, temp_dir, ckpt_path=None):
        """
        Runs SOFA forced alignment and returns phone intervals with start/end in seconds.

        Returns:
            intervals: list of dicts with keys 'ph', 'start', 'end', 'dur'
            elapsed: float duration in seconds
            tg_path: path to generated TextGrid file
        """
        seg_dir = os.path.join(temp_dir, "sofa_input")
        os.makedirs(seg_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(wav_path))[0]

        target_wav = os.path.join(seg_dir, f"{base_name}.wav")
        target_lab = os.path.join(seg_dir, f"{base_name}.lab")

        shutil.copy(wav_path, target_wav)
        sofa_phones = ["SP" if p in ("<SP>", "<AP>", "SP", "AP") else p for p in phonemes]
        with open(target_lab, "w", encoding="utf-8") as f:
            f.write(" ".join(sofa_phones))

        ckpt = ckpt_path or self.default_ckpt
        cmd = [
            self.python_bin,
            os.path.join(self.sofa_dir, "infer.py"),
            "--ckpt", ckpt,
            "--folder", seg_dir,
            "--g2p", "NoneG2P",
            "--out_formats", "textgrid"
        ]

        env = dict(os.environ)
        env["PYTHONPATH"] = self.sofa_dir
        env["MPLCONFIGDIR"] = "/tmp"

        t_start = time.perf_counter()
        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        elapsed = time.perf_counter() - t_start

        if proc.returncode != 0:
            raise RuntimeError(f"SOFA failed: {proc.stderr}")

        tg_path = os.path.join(seg_dir, "TextGrid", f"{base_name}.TextGrid")
        if not os.path.exists(tg_path):
            raise FileNotFoundError(f"SOFA TextGrid output not found: {tg_path}")

        tg = textgrid.TextGrid.fromFile(tg_path)
        phone_tier = None
        for tier in tg.tiers:
            if tier.name.lower() in ("phones", "phone"):
                phone_tier = tier
                break
        if phone_tier is None:
            phone_tier = tg.tiers[1] if len(tg.tiers) > 1 else tg.tiers[0]

        intervals = []
        for interval in phone_tier:
            dur = max(round(interval.maxTime - interval.minTime, 4), 0.02)
            intervals.append({
                "ph": interval.mark,
                "start": round(interval.minTime, 4),
                "end": round(interval.maxTime, 4),
                "dur": dur
            })

        return intervals, elapsed, tg_path

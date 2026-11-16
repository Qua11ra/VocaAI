import os
import sys
import json
import time
import subprocess
import textgrid

STARS_ROOT = "/home/qua11ra/Code/VocaBase/STARS"
PYTHON_BIN = os.path.join(STARS_ROOT, ".venv/bin/python")

class STARSRunner:
    """
    Runner for STARS End-to-End inference (Alignment, Transcription, Tech Prediction).
    Executes STARS inference CLI with proper environment variables and parses TextGrid outputs.
    """
    def __init__(self,
                 ckpt_path=os.path.join(STARS_ROOT, "checkpoints/stars_chinese/model_ckpt_steps_200000.ckpt"),
                 config_path=os.path.join(STARS_ROOT, "configs/stars_chinese.yaml"),
                 phset_path=os.path.join(STARS_ROOT, "chinese_phone_set.json"),
                 device="cpu"):
        self.ckpt_path = ckpt_path
        self.config_path = config_path
        self.phset_path = phset_path
        self.device = device

    def run(self, input_metadata_json, output_dir, max_sentences=64):
        """
        Runs STARS inference on input metadata json.
        Returns parsed phoneme intervals for each item.
        """
        os.makedirs(output_dir, exist_ok=True)
        cmd = [
            PYTHON_BIN,
            os.path.join(STARS_ROOT, "inference/stars.py"),
            "--ckpt", self.ckpt_path,
            "--config", self.config_path,
            "--phset", self.phset_path,
            "--metadata", input_metadata_json,
            "-o", output_dir,
            "--bsz", str(max_sentences),
            "--ds_workers", "0"
        ]

        env = dict(os.environ)
        env["PYTHONPATH"] = STARS_ROOT
        env["MPLCONFIGDIR"] = "/tmp"

        t_start = time.perf_counter()
        proc = subprocess.run(cmd, env=env, cwd=STARS_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        elapsed = time.perf_counter() - t_start

        if proc.returncode != 0:
            print("[STARSRunner Error]", proc.stderr)
            raise RuntimeError(f"STARS inference failed with code {proc.returncode}")

        # Parse generated TextGrid files
        tg_dir = os.path.join(output_dir, "textgrid")
        results = {}
        if os.path.exists(tg_dir):
            for tg_file in os.listdir(tg_dir):
                if not tg_file.endswith(".TextGrid"):
                    continue
                item_name = os.path.splitext(tg_file)[0]
                tg_path = os.path.join(tg_dir, tg_file)
                tg = textgrid.TextGrid.fromFile(tg_path)

                phone_tier = None
                for tier in tg.tiers:
                    if tier.name == "phones":
                        phone_tier = tier
                        break

                intervals = []
                if phone_tier:
                    for interval in phone_tier:
                        intervals.append({
                            "ph": interval.mark,
                            "start": interval.minTime,
                            "end": interval.maxTime,
                            "dur": interval.maxTime - interval.minTime
                        })
                results[item_name] = intervals

        return {
            "elapsed_sec": elapsed,
            "results": results
        }

if __name__ == "__main__":
    runner = STARSRunner()
    print("STARSRunner ready.")

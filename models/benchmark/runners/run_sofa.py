import os
import sys
import shutil
import time
import subprocess
import textgrid

WORKSPACE_ROOT = "/home/qua11ra/Code/VocaBase"
SOFA_ROOT = os.path.join(WORKSPACE_ROOT, "SOFA")
PYTHON_BIN = os.path.join(WORKSPACE_ROOT, "STARS/.venv/bin/python")

class SOFARunner:
    """
    Runner for SOFA (Singing-Oriented Forced Aligner).
    Prepares temporary segments with .wav and .lab files, runs infer.py,
    and returns parsed TextGrid intervals for evaluated audio files.
    """
    def __init__(self,
                 ckpt_path=os.path.join(SOFA_ROOT, "ckpt/v1.0.0_mandarin_singing.ckpt"),
                 device="cpu"):
        self.ckpt_path = ckpt_path
        self.device = device

    def run_alignment(self, items, output_dir):
        """
        Args:
            items: list of dicts with {"item_name": str, "wav_fn": str, "ph": list[str]}
            output_dir: directory to write temporary input data and output TextGrids
        """
        temp_input_dir = os.path.join(output_dir, "sofa_inputs")
        os.makedirs(temp_input_dir, exist_ok=True)

        for item in items:
            src_wav = item["wav_fn"]
            name = item["item_name"]
            dst_wav = os.path.join(temp_input_dir, f"{name}.wav")
            dst_lab = os.path.join(temp_input_dir, f"{name}.lab")

            if not os.path.exists(dst_wav):
                shutil.copy(src_wav, dst_wav)
            with open(dst_lab, "w", encoding="utf-8") as f:
                f.write(" ".join(item["ph"]))

        cmd = [
            PYTHON_BIN,
            os.path.join(SOFA_ROOT, "infer.py"),
            "--ckpt", self.ckpt_path,
            "--folder", temp_input_dir,
            "--g2p", "NoneG2P",
            "--out_formats", "textgrid"
        ]

        env = dict(os.environ)
        env["PYTHONPATH"] = SOFA_ROOT
        env["MPLCONFIGDIR"] = "/tmp"

        t_start = time.perf_counter()
        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        elapsed = time.perf_counter() - t_start

        if proc.returncode != 0:
            print("[SOFARunner Error]", proc.stderr)
            raise RuntimeError(f"SOFA inference failed with code {proc.returncode}")

        # Parse generated TextGrid files
        tg_dir = os.path.join(temp_input_dir, "TextGrid")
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
                    if tier.name.lower() in ["phones", "phone", "ph"]:
                        phone_tier = tier
                        break
                if not phone_tier and len(tg.tiers) > 0:
                    phone_tier = tg.tiers[0]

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
    runner = SOFARunner()
    print("SOFARunner initialized successfully.")

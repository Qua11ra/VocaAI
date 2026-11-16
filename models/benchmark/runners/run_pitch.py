import os
import sys
import time
import numpy as np
import torch
import soundfile as sf

# Setup paths
PROJECT_ROOT = "/home/qua11ra/Code/VocaBase"
STARS_ROOT = os.path.join(PROJECT_ROOT, "STARS")

# Ensure STARS is on sys.path
if STARS_ROOT not in sys.path:
    sys.path.insert(0, STARS_ROOT)

# Both STARS and SOFA have top-level 'modules' directories with __init__.py.
# If SOFA was placed earlier on PYTHONPATH, 'import modules' resolves to SOFA/modules,
# which lacks 'pe.rmvpe'. We ensure STARS/modules is added to modules.__path__.
import modules
stars_modules_dir = os.path.join(STARS_ROOT, "modules")
if hasattr(modules, "__path__") and stars_modules_dir not in modules.__path__:
    modules.__path__.append(stars_modules_dir)

from torchfcpe import spawn_bundled_infer_model
from modules.pe.rmvpe import RMVPE

class PitchRunner:
    """
    Unified pitch extraction runner for FCPE and RMVPE.
    Outputs timestamps and estimated fundamental frequency f0 in Hz.
    """
    def __init__(self, device="cpu"):
        self.device = device
        print(f"[PitchRunner] Initializing FCPE model on {device}...")
        self.fcpe = spawn_bundled_infer_model(device=device)

        rmvpe_ckpt = os.path.join(PROJECT_ROOT, "RMVPE/weights/rmvpe.pt")
        print(f"[PitchRunner] Initializing RMVPE model from {rmvpe_ckpt} on {device}...")
        self.rmvpe = RMVPE(rmvpe_ckpt, device=device)

    def run_fcpe(self, wav_path, hop_size=160, sr_target=16000):
        audio, sr = sf.read(wav_path)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        t_start = time.perf_counter()
        audio_len = len(audio)
        f0_target_len = (audio_len // hop_size) + 1
        audio_tensor = torch.from_numpy(audio).float().unsqueeze(0).unsqueeze(-1).to(self.device)

        with torch.no_grad():
            f0 = self.fcpe.infer(
                audio_tensor,
                sr=sr,
                decoder_mode="local_argmax",
                threshold=0.006,
                f0_min=50,
                f0_max=1100,
                interp_uv=False,
                output_interp_target_length=f0_target_len
            )
        elapsed = time.perf_counter() - t_start

        f0_np = f0.squeeze().cpu().numpy()
        time_stamps = np.arange(len(f0_np)) * (hop_size / sr)
        audio_dur = audio_len / sr
        rtf = elapsed / max(audio_dur, 1e-4)

        return {
            "model": "FCPE",
            "time": time_stamps,
            "f0": f0_np,
            "elapsed_sec": elapsed,
            "audio_dur_sec": audio_dur,
            "RTF": rtf
        }

    def run_rmvpe(self, wav_path, hop_size=160, sr_target=16000):
        audio, sr = sf.read(wav_path)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        t_start = time.perf_counter()
        with torch.no_grad():
            f0_np = self.rmvpe.infer_from_audio(audio.astype(np.float32), sample_rate=sr, thred=0.03)
        elapsed = time.perf_counter() - t_start

        audio_len = len(audio)
        audio_dur = audio_len / sr
        time_stamps = np.arange(len(f0_np)) * (hop_size / sr_target)
        rtf = elapsed / max(audio_dur, 1e-4)

        return {
            "model": "RMVPE",
            "time": time_stamps,
            "f0": f0_np,
            "elapsed_sec": elapsed,
            "audio_dur_sec": audio_dur,
            "RTF": rtf
        }

if __name__ == "__main__":
    runner = PitchRunner(device="cpu")
    dummy_wav = "/home/qua11ra/Code/VocaBase/datasets/segments/wavs/2044001628.wav"
    if os.path.exists(dummy_wav):
        print("Testing FCPE inference...")
        res_fcpe = runner.run_fcpe(dummy_wav)
        print(f"FCPE finished in {res_fcpe['elapsed_sec']:.3f}s (RTF: {res_fcpe['RTF']:.4f}), frames: {len(res_fcpe['f0'])}")

        print("Testing RMVPE inference...")
        res_rmvpe = runner.run_rmvpe(dummy_wav)
        print(f"RMVPE finished in {res_rmvpe['elapsed_sec']:.3f}s (RTF: {res_rmvpe['RTF']:.4f}), frames: {len(res_rmvpe['f0'])}")

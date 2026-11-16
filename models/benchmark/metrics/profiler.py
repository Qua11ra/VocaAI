import time
import torch

class ResourceProfiler:
    """
    Tracks execution latency, Real-Time Factor (RTF), and peak GPU memory.
    """
    def __init__(self, device="cpu"):
        self.device = str(device)
        self.is_cuda = "cuda" in self.device and torch.cuda.is_available()
        self.start_time = None
        self.end_time = None
        self.peak_vram_mb = 0.0

    def start(self):
        if self.is_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        self.start_time = time.perf_counter()

    def stop(self, audio_duration_sec):
        """
        Stops profiling and calculates metrics relative to audio length.
        """
        if self.is_cuda:
            torch.cuda.synchronize()
            self.peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        else:
            self.peak_vram_mb = 0.0

        self.end_time = time.perf_counter()
        elapsed_sec = self.end_time - self.start_time
        rtf = elapsed_sec / max(audio_duration_sec, 1e-4)

        return {
            "elapsed_sec": round(elapsed_sec, 4),
            "audio_duration_sec": round(audio_duration_sec, 4),
            "RTF": round(rtf, 5),
            "peak_vram_mb": round(self.peak_vram_mb, 2),
            "device": self.device
        }

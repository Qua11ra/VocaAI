import os
import sys

WORKSPACE_ROOT = "/home/qua11ra/Code/VocaBase"
STARS_ROOT = os.path.join(WORKSPACE_ROOT, "STARS")

for path in [WORKSPACE_ROOT, STARS_ROOT]:
    if path not in sys.path:
        sys.path.insert(0, path)

from benchmark.evaluate_pitch import run_pitch_benchmark

def main():
    """
    Test 2: Robustness Evaluation under Polyphony and Background Noise (SNR 5dB, 15dB).
    Evaluates:
      - Degradation of Pitch Accuracy under harmonic & accompaniment interference
      - Voicing Decision Error (VDE) false-triggering on background chords
      - Resilience of RMVPE (U-Net) vs FCPE (Convolutional)
    """
    stress_file = os.path.join(WORKSPACE_ROOT, "benchmark/data/polyphonic_stress_gt.json")
    out_report = os.path.join(WORKSPACE_ROOT, "tests/reports/test2_pitch_polyphony_stress_report.json")
    
    os.makedirs(os.path.dirname(out_report), exist_ok=True)
    
    print("[TEST 2] Running Polyphonic Stress Test: FCPE vs RMVPE...")
    report = run_pitch_benchmark(
        gt_json_path=stress_file,
        max_samples=20,
        device="cpu",
        out_report_path=out_report
    )
    print("\n[TEST 2 COMPLETED] Report written to:", out_report)

if __name__ == "__main__":
    main()

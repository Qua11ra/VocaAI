import os
import sys

# Ensure root paths are accessible
WORKSPACE_ROOT = "/home/qua11ra/Code/VocaBase"
STARS_ROOT = os.path.join(WORKSPACE_ROOT, "STARS")

for path in [WORKSPACE_ROOT, STARS_ROOT]:
    if path not in sys.path:
        sys.path.insert(0, path)

from benchmark.evaluate_pitch import run_pitch_benchmark

def main():
    """
    Test 1: Pitch Estimation Benchmark on Clean Vocal Solo (Opencpop).
    Evaluates:
      - Raw Pitch Accuracy (RPA) within 50 cents
      - Raw Chroma Accuracy (RCA) with octave folding
      - Voicing Decision Error (VDE)
      - Speed & Resource RTF (FCPE vs RMVPE)
    """
    gt_file = os.path.join(WORKSPACE_ROOT, "benchmark/data/opencpop_test_gt.json")
    out_report = os.path.join(WORKSPACE_ROOT, "tests/reports/test1_pitch_clean_report.json")
    
    os.makedirs(os.path.dirname(out_report), exist_ok=True)
    
    print("[TEST 1] Running FCPE vs RMVPE on Clean Vocals (Opencpop)...")
    report = run_pitch_benchmark(
        gt_json_path=gt_file,
        max_samples=15,
        device="cpu",
        out_report_path=out_report
    )
    print("\n[TEST 1 COMPLETED] Report written to:", out_report)

if __name__ == "__main__":
    main()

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
    Test 3: Pitch Extraction on Complex Vocal Techniques (GTSinger Dataset).
    Evaluates:
      - Performance on Vibrato, Falsetto, Breathy, Glissando, and Mixed Voice
      - Octave jump detection (RCA vs RPA)
      - Multilingual singing audio (Chinese, English, Russian)
    """
    gtsinger_file = os.path.join(WORKSPACE_ROOT, "benchmark/data/gtsinger_subset/gtsinger_test_gt.json")
    out_report = os.path.join(WORKSPACE_ROOT, "tests/reports/test3_pitch_techniques_report.json")
    
    os.makedirs(os.path.dirname(out_report), exist_ok=True)
    
    print("[TEST 3] Running Pitch Benchmark across Vocal Techniques (GTSinger)...")
    report = run_pitch_benchmark(
        gt_json_path=gtsinger_file,
        max_samples=15,
        device="cpu",
        out_report_path=out_report
    )
    print("\n[TEST 3 COMPLETED] Report written to:", out_report)

if __name__ == "__main__":
    main()

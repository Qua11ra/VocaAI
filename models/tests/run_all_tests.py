import os
import sys
import subprocess

WORKSPACE_ROOT = "/home/qua11ra/Code/VocaBase"
PYTHON_BIN = os.path.join(WORKSPACE_ROOT, "STARS/.venv/bin/python")

TESTS = [
    ("1. Pitch Clean Vocals (FCPE vs RMVPE)", "tests/test_pitch_clean.py"),
    ("2. Pitch Polyphony Stress Test (Noise & Accompaniment)", "tests/test_pitch_polyphony_stress.py"),
    ("3. Pitch on Vocal Techniques & Multilingual (GTSinger)", "tests/test_pitch_techniques_gtsinger.py"),
    ("4. STARS Forced Alignment & Transcription", "tests/test_stars_alignment.py"),
    ("5. Forced Alignment Benchmark: SOFA vs STARS", "tests/test_alignment_sofa_vs_stars.py")
]

def main():
    print("==================================================")
    print("     VOCABASE MODEL BENCHMARK TEST SUITE          ")
    print("==================================================\n")

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{WORKSPACE_ROOT}:{os.path.join(WORKSPACE_ROOT, 'STARS')}:{os.path.join(WORKSPACE_ROOT, 'SOFA')}"
    env["MPLCONFIGDIR"] = "/tmp"

    for name, script_rel in TESTS:
        script_path = os.path.join(WORKSPACE_ROOT, script_rel)
        print(f"\n>>> Running: {name} ...")
        proc = subprocess.run([PYTHON_BIN, script_path], env=env)
        if proc.returncode != 0:
            print(f"[FAIL] {name} exited with status code {proc.returncode}")
        else:
            print(f"[PASS] {name} completed successfully.")

    print("\n==================================================")
    print("All tests finished! Reports located in tests/reports/")
    print("==================================================")

if __name__ == "__main__":
    main()

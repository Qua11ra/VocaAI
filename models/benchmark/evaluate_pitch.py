import os
import sys
import json
import numpy as np

# Ensure root and metric packages are accessible
PROJECT_ROOT = "/home/qua11ra/Code/VocaBase"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmark.runners.run_pitch import PitchRunner
from benchmark.metrics.pitch_metrics import compute_pitch_metrics
from benchmark.metrics.profiler import ResourceProfiler

def run_pitch_benchmark(gt_json_path, max_samples=15, device="cpu", out_report_path=None):
    """
    Runs unified pitch benchmark comparing FCPE vs RMVPE.
    """
    print(f"\n==========================================")
    print(f"Starting Pitch Benchmark: FCPE vs RMVPE")
    print(f"Data: {gt_json_path}")
    print(f"==========================================")

    with open(gt_json_path, "r", encoding="utf-8") as f:
        records = json.load(f)[:max_samples]

    pitch_runner = PitchRunner(device=device)

    fcpe_stats = {"RPA": [], "RCA": [], "VDE": [], "RTF": []}
    rmvpe_stats = {"RPA": [], "RCA": [], "VDE": [], "RTF": []}
    agreement_stats = {"RPA": [], "RCA": [], "VDE": []}

    for idx, item in enumerate(records):
        wav_path = item["wav_fn"]
        if not os.path.exists(wav_path):
            continue

        item_name = item.get("item_name", f"sample_{idx}")
        # Run FCPE
        res_fcpe = pitch_runner.run_fcpe(wav_path)
        # Run RMVPE
        res_rmvpe = pitch_runner.run_rmvpe(wav_path)

        fcpe_stats["RTF"].append(res_fcpe["RTF"])
        rmvpe_stats["RTF"].append(res_rmvpe["RTF"])

        # Compare mutual agreement (Consistency between FCPE & RMVPE)
        m = compute_pitch_metrics(res_rmvpe["time"], res_rmvpe["f0"], res_fcpe["time"], res_fcpe["f0"])
        agreement_stats["RPA"].append(m["RPA"])
        agreement_stats["RCA"].append(m["RCA"])
        agreement_stats["VDE"].append(m["VDE"])

        print(f"[{idx+1}/{len(records)}] {item_name} | FCPE RTF: {res_fcpe['RTF']:.4f} | RMVPE RTF: {res_rmvpe['RTF']:.4f} | Agreement RPA: {m['RPA']}%")

    report = {
        "dataset": gt_json_path,
        "samples_evaluated": len(records),
        "mean_fcpe_rtf": round(float(np.mean(fcpe_stats["RTF"])), 5),
        "mean_rmvpe_rtf": round(float(np.mean(rmvpe_stats["RTF"])), 5),
        "fcpe_speedup_x": round(float(np.mean(rmvpe_stats["RTF"])) / max(float(np.mean(fcpe_stats["RTF"])), 1e-6), 2),
        "mean_agreement_rpa": round(float(np.mean(agreement_stats["RPA"])), 2),
        "mean_agreement_rca": round(float(np.mean(agreement_stats["RCA"])), 2),
        "mean_agreement_vde": round(float(np.mean(agreement_stats["VDE"])), 2)
    }

    print("\n----- Benchmark Summary -----")
    print(f"FCPE Average RTF:  {report['mean_fcpe_rtf']}")
    print(f"RMVPE Average RTF: {report['mean_rmvpe_rtf']}")
    print(f"FCPE Speedup:      {report['fcpe_speedup_x']}x faster than RMVPE")
    print(f"Mutual Agreement RPA (<= 50 cents): {report['mean_agreement_rpa']}%")
    print(f"Mutual Agreement RCA (octave-inv): {report['mean_agreement_rca']}%")
    print(f"Mutual Agreement VDE (voicing):     {report['mean_agreement_vde']}%")

    if out_report_path:
        os.makedirs(os.path.dirname(out_report_path), exist_ok=True)
        with open(out_report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"Report saved to: {out_report_path}")

    return report

if __name__ == "__main__":
    gt_file = "/home/qua11ra/Code/VocaBase/benchmark/data/opencpop_test_gt.json"
    out_file = "/home/qua11ra/Code/VocaBase/benchmark/reports/pitch_opencpop_report.json"
    run_pitch_benchmark(gt_file, max_samples=10, out_report_path=out_file)

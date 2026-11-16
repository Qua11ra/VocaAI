import os
import sys
import json
import textgrid
import numpy as np

WORKSPACE_ROOT = "/home/qua11ra/Code/VocaBase"
STARS_ROOT = os.path.join(WORKSPACE_ROOT, "STARS")
SOFA_ROOT = os.path.join(WORKSPACE_ROOT, "SOFA")

for path in [WORKSPACE_ROOT, STARS_ROOT, SOFA_ROOT]:
    if path not in sys.path:
        sys.path.insert(0, path)

from benchmark.runners.run_sofa import SOFARunner
from benchmark.runners.run_stars import STARSRunner
from benchmark.metrics.align_metrics import compute_alignment_metrics

def main():
    """
    Test 5: Direct Comparison of Forced Alignment: SOFA vs STARS.
    Evaluates:
      - BER@20ms (Boundary Error Rate <= 20 ms)
      - MAE (Mean Absolute Error of boundary displacement in milliseconds)
      - Median error (in ms)
      - Temporal IoU (% overlap of phoneme duration intervals)
      - Real-Time Factor (RTF) and execution latency
    """
    gt_file = os.path.join(WORKSPACE_ROOT, "benchmark/data/opencpop_test_gt.json")
    out_dir_sofa = os.path.join(WORKSPACE_ROOT, "tests/reports/sofa_alignment_out")
    out_dir_stars = os.path.join(WORKSPACE_ROOT, "tests/reports/stars_alignment_out")
    out_report_json = os.path.join(WORKSPACE_ROOT, "tests/reports/test5_alignment_sofa_vs_stars_report.json")

    os.makedirs(out_dir_sofa, exist_ok=True)
    os.makedirs(out_dir_stars, exist_ok=True)

    print("================================================================")
    print("  FORCED ALIGNMENT BENCHMARK: SOFA vs STARS (Opencpop Singing)  ")
    print("================================================================\n")

    with open(gt_file, "r", encoding="utf-8") as f:
        records = json.load(f)[:10]  # Standard test batch of 10 singing samples

    total_audio_dur = sum(r["total_duration"] for r in records)
    gt_map = {r["item_name"]: r["ph_intervals"] for r in records}

    # 1. Run SOFA
    print(f"[1/2] Running SOFA Alignment on {len(records)} singing segments...")
    sofa_runner = SOFARunner()
    sofa_res = sofa_runner.run_alignment(records, out_dir_sofa)
    sofa_rtf = sofa_res["elapsed_sec"] / max(total_audio_dur, 1e-4)
    print(f"SOFA finished in {sofa_res['elapsed_sec']:.2f}s (RTF: {sofa_rtf:.4f})")

    # 2. Run STARS
    print(f"\n[2/2] Running STARS Alignment on {len(records)} singing segments...")
    stars_meta = []
    for item in records:
        words = list(item.get("text", ""))
        ph_list = item["ph"]
        stars_meta.append({
            "item_name": item["item_name"],
            "wav_fn": item["wav_fn"],
            "ph": ph_list,
            "word": words if words else ph_list,
            "words": words if words else ph_list,
            "ph2words": [min(i, len(words) - 1) for i in range(len(ph_list))] if words else list(range(len(ph_list)))
        })
    meta_json_path = os.path.join(out_dir_stars, "input_meta.json")
    with open(meta_json_path, "w", encoding="utf-8") as f:
        json.dump(stars_meta, f, indent=2)

    stars_runner = STARSRunner()
    stars_res = stars_runner.run(meta_json_path, output_dir=out_dir_stars, max_sentences=16)
    stars_rtf = stars_res["elapsed_sec"] / max(total_audio_dur, 1e-4)
    print(f"STARS finished in {stars_res['elapsed_sec']:.2f}s (RTF: {stars_rtf:.4f})")

    # 3. Evaluate Metrics vs Ground Truth
    sofa_metrics = []
    stars_metrics = []

    for item in records:
        name = item["item_name"]
        ref_itvs = gt_map[name]

        # SOFA evaluation
        if name in sofa_res["results"]:
            m_sofa = compute_alignment_metrics(ref_itvs, sofa_res["results"][name], tolerance_ms=20.0)
            m_sofa["item_name"] = name
            sofa_metrics.append(m_sofa)

        # STARS evaluation
        if name in stars_res["results"]:
            m_stars = compute_alignment_metrics(ref_itvs, stars_res["results"][name], tolerance_ms=20.0)
            m_stars["item_name"] = name
            stars_metrics.append(m_stars)

    def aggregate(metrics_list):
        if not metrics_list:
            return {"BER@20ms": 0.0, "MAE_ms": 0.0, "Median_ms": 0.0, "Temporal_IoU": 0.0}
        return {
            "BER@20ms": round(float(np.mean([x["BER@20ms"] for x in metrics_list])), 2),
            "MAE_ms": round(float(np.mean([x["MAE_ms"] for x in metrics_list])), 2),
            "Median_ms": round(float(np.mean([x["Median_ms"] for x in metrics_list])), 2),
            "Temporal_IoU": round(float(np.mean([x["Temporal_IoU"] for x in metrics_list])), 2)
        }

    sofa_summary = aggregate(sofa_metrics)
    sofa_summary["RTF"] = round(sofa_rtf, 4)
    sofa_summary["elapsed_sec"] = round(sofa_res["elapsed_sec"], 2)

    stars_summary = aggregate(stars_metrics)
    stars_summary["RTF"] = round(stars_rtf, 4)
    stars_summary["elapsed_sec"] = round(stars_res["elapsed_sec"], 2)

    report = {
        "dataset": "Opencpop (test set)",
        "samples_evaluated": len(records),
        "total_audio_dur_sec": round(total_audio_dur, 2),
        "SOFA": sofa_summary,
        "STARS": stars_summary,
        "comparison": {
            "more_accurate_boundaries": "SOFA" if sofa_summary["BER@20ms"] < stars_summary["BER@20ms"] else "STARS",
            "lower_mae": "SOFA" if sofa_summary["MAE_ms"] < stars_summary["MAE_ms"] else "STARS",
            "higher_iou": "SOFA" if sofa_summary["Temporal_IoU"] > stars_summary["Temporal_IoU"] else "STARS",
            "faster_model": "SOFA" if sofa_summary["RTF"] < stars_summary["RTF"] else "STARS"
        },
        "sofa_details": sofa_metrics,
        "stars_details": stars_metrics
    }

    with open(out_report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n================================================================")
    print("                    FINAL ALIGNMENT COMPARISON                  ")
    print("================================================================")
    print(f"{'Metric':<25} | {'SOFA':<15} | {'STARS':<15}")
    print("-" * 60)
    print(f"{'BER@20ms (lower is better)':<25} | {sofa_summary['BER@20ms']:<14}% | {stars_summary['BER@20ms']:<14}%")
    print(f"{'MAE (lower is better)':<25} | {sofa_summary['MAE_ms']:<12} ms | {stars_summary['MAE_ms']:<12} ms")
    print(f"{'Median AE':<25} | {sofa_summary['Median_ms']:<12} ms | {stars_summary['Median_ms']:<12} ms")
    print(f"{'Temporal IoU (higher is best)':<25} | {sofa_summary['Temporal_IoU']:<14}% | {stars_summary['Temporal_IoU']:<14}%")
    print(f"{'RTF (Real-Time Factor)':<25} | {sofa_summary['RTF']:<15} | {stars_summary['RTF']:<15}")
    print(f"{'Total Elapsed Time':<25} | {sofa_summary['elapsed_sec']:<13} s | {stars_summary['elapsed_sec']:<13} s")
    print("================================================================")
    print(f"Report saved to: {out_report_json}\n")

if __name__ == "__main__":
    main()

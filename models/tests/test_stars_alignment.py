import os
import sys
import json
import textgrid

WORKSPACE_ROOT = "/home/qua11ra/Code/VocaBase"
STARS_ROOT = os.path.join(WORKSPACE_ROOT, "STARS")

for path in [WORKSPACE_ROOT, STARS_ROOT]:
    if path not in sys.path:
        sys.path.insert(0, path)

from benchmark.runners.run_stars import STARSRunner
from benchmark.metrics.align_metrics import compute_alignment_metrics

def main():
    """
    Test 4: Forced Alignment & End-to-End Evaluation with STARS.
    Evaluates:
      - BER@20ms (Boundary Error Rate within 20 milliseconds tolerance)
      - MAE (Mean Absolute Error of phoneme boundary displacement in ms)
      - Temporal IoU (Phoneme interval overlap %)
      - Generation of MIDI notes and alignment visualizations
    """
    gt_file = os.path.join(WORKSPACE_ROOT, "benchmark/data/opencpop_test_gt.json")
    out_dir = os.path.join(WORKSPACE_ROOT, "tests/reports/stars_alignment_out")
    out_report_json = os.path.join(WORKSPACE_ROOT, "tests/reports/test4_stars_alignment_report.json")
    
    os.makedirs(out_dir, exist_ok=True)
    
    print("[TEST 4] Preparing STARS input metadata...")
    with open(gt_file, "r", encoding="utf-8") as f:
        gt_data = json.load(f)[:10]  # First 10 samples
        
    gt_map = {x["item_name"]: x["ph_intervals"] for x in gt_data}
    
    stars_meta = []
    for item in gt_data:
        # Build mapping of phonemes to words (characters)
        words = list(item.get("text", ""))
        ph_list = item["ph"]
        # In opencpop, characters map 1:1 or 1:2 to phonemes (initial + final)
        ph2words = []
        w_idx = 0
        for ph in ph_list:
            if ph in ("SP", "AP"):
                ph2words.append(max(0, min(w_idx, len(words) - 1)))
            else:
                ph2words.append(min(w_idx, len(words) - 1))
                # vowels/finals end the character syllable
                if any(v in ph for v in ["a", "o", "e", "i", "u", "v"]):
                    w_idx = min(w_idx + 1, len(words) - 1)

        stars_meta.append({
            "item_name": item["item_name"],
            "wav_fn": item["wav_fn"],
            "word": words if words else ["_"],
            "ph": ph_list,
            "ph2word": ph2words,
            "ph2words": ph2words
        })
        
    meta_json_path = os.path.join(out_dir, "input_meta.json")
    with open(meta_json_path, "w", encoding="utf-8") as f:
        json.dump(stars_meta, f, indent=2)

    print("[TEST 4] Running STARS Inference...")
    runner = STARSRunner()
    run_res = runner.run(meta_json_path, output_dir=out_dir, max_sentences=16)
    print(f"STARS execution finished in {run_res['elapsed_sec']:.2f} seconds.")

    print("[TEST 4] Evaluating Alignment Boundaries vs Ground Truth...")
    tg_dir = os.path.join(out_dir, "textgrid")
    per_item_metrics = []

    if os.path.exists(tg_dir):
        for tg_name in os.listdir(tg_dir):
            if not tg_name.endswith(".TextGrid"):
                continue
            item_name = os.path.splitext(tg_name)[0]
            if item_name not in gt_map:
                continue

            tg_file = os.path.join(tg_dir, tg_name)
            tg = textgrid.TextGrid.fromFile(tg_file)
            phone_tier = next((t for t in tg.tiers if t.name == "phones"), None)
            if not phone_tier:
                continue

            est_intervals = [{"ph": i.mark, "start": i.minTime, "end": i.maxTime} for i in phone_tier]
            m = compute_alignment_metrics(gt_map[item_name], est_intervals, tolerance_ms=20.0)
            m["item_name"] = item_name
            per_item_metrics.append(m)

    if per_item_metrics:
        avg_ber = sum(x["BER@20ms"] for x in per_item_metrics) / len(per_item_metrics)
        avg_mae = sum(x["MAE_ms"] for x in per_item_metrics) / len(per_item_metrics)
        avg_iou = sum(x["Temporal_IoU"] for x in per_item_metrics) / len(per_item_metrics)

        summary = {
            "model": "STARS",
            "samples_evaluated": len(per_item_metrics),
            "elapsed_sec": round(run_res["elapsed_sec"], 2),
            "mean_BER@20ms": round(avg_ber, 2),
            "mean_MAE_ms": round(avg_mae, 2),
            "mean_Temporal_IoU": round(avg_iou, 2),
            "per_item_details": per_item_metrics
        }
        
        with open(out_report_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        print("\n----- STARS Alignment Benchmark Summary -----")
        print(f"BER@20ms (Boundary Error Rate): {summary['mean_BER@20ms']}% (Lower is better)")
        print(f"MAE (Mean Absolute Error):      {summary['mean_MAE_ms']} ms")
        print(f"Temporal IoU (Interval Overlap):{summary['mean_Temporal_IoU']}% (Higher is better)")
        print(f"Full Report saved to: {out_report_json}")
    else:
        print("[WARNING] No TextGrid files could be evaluated.")

if __name__ == "__main__":
    main()

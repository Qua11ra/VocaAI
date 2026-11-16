import numpy as np

def compute_alignment_metrics(ref_intervals, est_intervals, tolerance_ms=20.0):
    """
    Computes standard academic forced alignment metrics:
    - BER (Boundary Error Rate) @ tolerance_ms: percentage of boundaries where |est - ref| > tolerance_ms
    - MAE (Mean Absolute Error): mean absolute boundary displacement in milliseconds
    - Median AE: median boundary error in milliseconds
    - Temporal IoU (Intersection over Union): interval overlap percentage between ground-truth and predicted phonemes

    Args:
        ref_intervals: list of dicts with {"ph": str, "start": float, "end": float}
        est_intervals: list of dicts with {"ph": str, "start": float, "end": float}
        tolerance_ms: boundary error threshold in milliseconds (default: 20 ms)
    """
    tol_sec = tolerance_ms / 1000.0

    # Match boundaries between ref and est
    # A sequence with N phonemes has N+1 boundaries
    ref_bounds = [ref_intervals[0]["start"]] + [x["end"] for x in ref_intervals]
    est_bounds = [est_intervals[0]["start"]] + [x["end"] for x in est_intervals]

    min_len = min(len(ref_bounds), len(est_bounds))
    ref_b = np.array(ref_bounds[:min_len])
    est_b = np.array(est_bounds[:min_len])

    errors_sec = np.abs(ref_b - est_b)
    errors_ms = errors_sec * 1000.0

    # BER at tolerance (percentage of boundaries exceeding tolerance)
    ber = float(np.mean(errors_sec > tol_sec)) * 100.0
    mae_ms = float(np.mean(errors_ms))
    median_ms = float(np.median(errors_ms))

    # Temporal IoU on phoneme intervals
    min_intervals = min(len(ref_intervals), len(est_intervals))
    ious = []
    for i in range(min_intervals):
        r_start, r_end = ref_intervals[i]["start"], ref_intervals[i]["end"]
        e_start, e_end = est_intervals[i]["start"], est_intervals[i]["end"]

        intersection_start = max(r_start, e_start)
        intersection_end = min(r_end, e_end)
        intersection = max(0.0, intersection_end - intersection_start)

        union_start = min(r_start, e_start)
        union_end = max(r_end, e_end)
        union = max(1e-6, union_end - union_start)

        ious.append(intersection / union)

    mean_iou = float(np.mean(ious)) * 100.0 if ious else 0.0

    return {
        f"BER@{int(tolerance_ms)}ms": round(ber, 2),
        "MAE_ms": round(mae_ms, 2),
        "Median_ms": round(median_ms, 2),
        "Temporal_IoU": round(mean_iou, 2),
        "evaluated_boundaries": min_len,
        "evaluated_phonemes": min_intervals
    }

if __name__ == "__main__":
    # Smoke test
    ref = [{"ph": "a", "start": 0.0, "end": 0.5}, {"ph": "b", "start": 0.5, "end": 1.0}]
    est = [{"ph": "a", "start": 0.0, "end": 0.51}, {"ph": "b", "start": 0.51, "end": 1.0}]
    m = compute_alignment_metrics(ref, est, tolerance_ms=20.0)
    print("Alignment metrics smoke test:", m)

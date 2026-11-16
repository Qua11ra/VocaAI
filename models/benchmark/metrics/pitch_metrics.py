import numpy as np

def hz_to_cents(f, f_ref=10.0):
    """
    Converts frequency in Hz to cents relative to f_ref (default 10 Hz).
    Values <= 0 are mapped to 0 cents.
    """
    f = np.asarray(f, dtype=float)
    cents = np.zeros_like(f)
    valid = f > 0
    cents[valid] = 1200.0 * np.log2(f[valid] / f_ref)
    return cents

def compute_pitch_metrics(ref_time, ref_f0, est_time, est_f0, cent_tol=50.0):
    """
    Computes standard academic pitch tracking metrics:
    - RPA (Raw Pitch Accuracy): proportion of voiced frames where |est - ref| <= 50 cents.
    - RCA (Raw Chroma Accuracy): RPA with octave errors folded into the same pitch class.
    - VDE (Voicing Decision Error): proportion of frames misclassified as voiced/unvoiced.
    - VR (Voicing Recall): correctly detected voiced frames / total voiced frames.
    - VFA (Voicing False Alarm): false voiced frames / total unvoiced frames.

    Args:
        ref_time: 1D array of reference timestamps in seconds
        ref_f0: 1D array of ground truth f0 in Hz (0 indicates unvoiced)
        est_time: 1D array of estimated timestamps in seconds
        est_f0: 1D array of estimated f0 in Hz (0 indicates unvoiced)
        cent_tol: tolerance threshold in cents (standard is 50 cents, i.e. half a semitone)
    """
    ref_f0 = np.asarray(ref_f0, dtype=float)
    est_f0 = np.asarray(est_f0, dtype=float)

    # Interpolate estimated f0 to reference time frames if sample rates or lengths differ
    if len(ref_time) != len(est_time) or not np.allclose(ref_time, est_time, atol=1e-3):
        # Linear interpolation for continuous pitch, nearest for unvoiced masking
        est_interp = np.interp(ref_time, est_time, est_f0, left=0.0, right=0.0)
    else:
        est_interp = est_f0

    ref_voiced = ref_f0 > 0
    est_voiced = est_interp > 0

    # Voicing Decision Error
    vde = float(np.mean(ref_voiced != est_voiced))

    # Voicing Recall and False Alarm Rate
    n_ref_voiced = np.sum(ref_voiced)
    n_ref_unvoiced = np.sum(~ref_voiced)

    vr = float(np.sum(ref_voiced & est_voiced) / n_ref_voiced) if n_ref_voiced > 0 else 1.0
    vfa = float(np.sum((~ref_voiced) & est_voiced) / n_ref_unvoiced) if n_ref_unvoiced > 0 else 0.0

    # For RPA and RCA, evaluate only frames that are voiced in reference
    if n_ref_voiced == 0:
        return {
            "RPA": 1.0,
            "RCA": 1.0,
            "VDE": vde,
            "VR": vr,
            "VFA": vfa,
            "n_voiced_frames": 0,
            "total_frames": len(ref_f0)
        }

    # Evaluate on frames where reference is voiced
    ref_voiced_cents = hz_to_cents(ref_f0[ref_voiced])
    # Where estimate is unvoiced but ref voiced, difference is infinite
    est_voiced_sub = est_interp[ref_voiced]
    valid_est = est_voiced_sub > 0

    diff_cents = np.full(n_ref_voiced, np.inf)
    diff_cents[valid_est] = np.abs(hz_to_cents(est_voiced_sub[valid_est]) - ref_voiced_cents[valid_est])

    # RPA: within cent_tol (50 cents)
    rpa = float(np.sum(diff_cents <= cent_tol) / n_ref_voiced)

    # RCA: Octave wrapping (modulo 1200 cents)
    chroma_diff = np.full(n_ref_voiced, np.inf)
    if np.any(valid_est):
        raw_mod = np.mod(diff_cents[valid_est], 1200.0)
        octave_folded = np.minimum(raw_mod, 1200.0 - raw_mod)
        chroma_diff[valid_est] = octave_folded

    rca = float(np.sum(chroma_diff <= cent_tol) / n_ref_voiced)

    return {
        "RPA": round(rpa * 100, 2),        # in percent
        "RCA": round(rca * 100, 2),        # in percent
        "VDE": round(vde * 100, 2),        # in percent
        "VR": round(vr * 100, 2),          # in percent
        "VFA": round(vfa * 100, 2),        # in percent
        "n_voiced_frames": int(n_ref_voiced),
        "total_frames": len(ref_f0)
    }

if __name__ == "__main__":
    # Smoke test
    t = np.linspace(0, 1, 100)
    ref = np.where(t > 0.2, 440.0, 0.0)
    est = np.where(t > 0.2, 440.0 * (2 ** (20 / 1200)), 0.0)  # shifted by 20 cents
    metrics = compute_pitch_metrics(t, ref, t, est)
    print("Pitch metrics smoke test:", metrics)

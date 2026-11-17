#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VocaAI Batch Processing Script
==============================
Batch runner that takes an audio samples directory and a lyrics directory,
validates file counts and name-matching, and sequentially invokes
`process_vocal.py` for each matched pair.

Requirements:
  1. The count of audio files in `--audios` must match the count of .txt files
     in `--lyrics`. If counts differ, execution is rejected.
  2. Each audio file (e.g. `A.wav`) is matched with a text file sharing the same
     basename (e.g. `A.txt`). If a corresponding text file is missing, that sample
     is skipped.
  3. CLI arguments mirror `process_vocal.py`, with `--audio` replaced by `--audios`.
"""

import os
import sys
import time
import json
import argparse
import subprocess
from typing import List, Tuple, Dict, Any

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROCESS_VOCAL_PY = os.path.join(SCRIPT_DIR, "process_vocal.py")

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def get_audio_files(directory: str) -> List[str]:
    """Returns sorted list of audio filenames in directory, ignoring hidden files."""
    files = [
        f for f in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, f))
        and not f.startswith(".")
        and os.path.splitext(f)[1].lower() in SUPPORTED_AUDIO_EXTENSIONS
    ]
    return sorted(files)


def get_lyrics_files(directory: str) -> List[str]:
    """Returns sorted list of .txt filenames in directory, ignoring hidden files."""
    files = [
        f for f in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, f))
        and not f.startswith(".")
        and f.lower().endswith(".txt")
    ]
    return sorted(files)


def main():
    parser = argparse.ArgumentParser(
        description="VocaAI: Batch Vocal Processing Pipeline for Audio & Lyrics Folders (calls process_vocal.py in a loop)"
    )
    parser.add_argument("--audios", "-a", type=str, required=True,
                        help="Path to folder containing audio sample files (e.g. .wav)")
    parser.add_argument("--lyrics", "-l", type=str, required=True,
                        help="Path to folder containing corresponding .txt lyrics files")
    parser.add_argument("--output", "-o", type=str, default="output",
                        help="Output directory (default: 'output')")
    parser.add_argument("--lang", type=str, default="auto", choices=["auto", "ru", "zh", "ja", "en"],
                        help="Language: 'auto' (default), 'ru' (Russian), 'zh' (Chinese), 'ja' (Japanese), 'en' (English)")
    parser.add_argument("--aligner", type=str, default="sofa", choices=["sofa", "mms"],
                        help="Forced aligner: 'sofa' (singing acoustic model, default) or 'mms' (universal multilingual fallback)")
    parser.add_argument("--pitch", "-p", type=str, default="fcpe", choices=["fcpe", "rmvpe"],
                        help="Pitch extractor: 'fcpe' (3.5x faster, default) or 'rmvpe' (polyphony robust)")
    parser.add_argument("--sofa_ckpt", type=str, default=None,
                        help="Optional explicit SOFA checkpoint path (defaults to language-specific model)")
    parser.add_argument("--stars_ckpt", type=str, default=None,
                        help="Optional explicit STARS checkpoint path (defaults to language-specific model)")
    parser.add_argument("--device", "-d", type=str, default="cpu",
                        help="Device: 'cpu' or 'cuda'")

    args = parser.parse_args()

    audios_dir = os.path.abspath(args.audios)
    lyrics_dir = os.path.abspath(args.lyrics)
    output_dir = os.path.abspath(args.output)

    # 1. Directory existence checks
    if not os.path.isdir(audios_dir):
        print(f"\n[Error] Audios directory does not exist or is not a directory: {audios_dir}\n")
        sys.exit(1)

    if not os.path.isdir(lyrics_dir):
        print(f"\n[Error] Lyrics directory does not exist or is not a directory: {lyrics_dir}\n")
        sys.exit(1)

    if not os.path.isfile(PROCESS_VOCAL_PY):
        print(f"\n[Error] process_vocal.py not found at expected path: {PROCESS_VOCAL_PY}\n")
        sys.exit(1)

    # 2. Collect and count files
    audio_files = get_audio_files(audios_dir)
    lyrics_files = get_lyrics_files(lyrics_dir)
    n_audios = len(audio_files)
    n_lyrics = len(lyrics_files)

    print("==============================================================")
    print("          VOCAAI BATCH VOCAL PROCESSING PIPELINE              ")
    print("==============================================================")
    print(f"Audios folder:   {audios_dir} ({n_audios} files)")
    print(f"Lyrics folder:   {lyrics_dir} ({n_lyrics} files)")
    print(f"Output folder:   {output_dir}")
    print(f"Language:        {args.lang}")
    print(f"Aligner:         {args.aligner}")
    print(f"Pitch:           {args.pitch}")
    print(f"Device:          {args.device}")
    print("==============================================================\n")

    # Condition 1: File counts must match exactly
    if n_audios != n_lyrics:
        print("[Error] File count mismatch:")
        print(f"  - Audios directory contains: {n_audios} file(s)")
        print(f"  - Lyrics directory contains: {n_lyrics} file(s)")
        print("\nExecution rejected: the number of files in the audios folder must exactly match the lyrics folder.")
        sys.exit(1)

    if n_audios == 0:
        print("[Warning] Both directories are empty. Nothing to process.")
        sys.exit(0)

    # Condition 2: Each audio file must have a corresponding .txt file with the exact same name
    matched_pairs: List[Tuple[str, str, str]] = []
    skipped_samples: List[Tuple[str, str]] = []

    for audio_name in audio_files:
        stem = os.path.splitext(audio_name)[0]
        expected_txt_name = f"{stem}.txt"
        expected_txt_path = os.path.join(lyrics_dir, expected_txt_name)
        audio_path = os.path.join(audios_dir, audio_name)

        if os.path.isfile(expected_txt_path):
            matched_pairs.append((audio_path, expected_txt_path, stem))
        else:
            skipped_samples.append((audio_name, expected_txt_name))

    if skipped_samples:
        print(f"[Warning] {len(skipped_samples)} audio file(s) have no matching .txt file and will be skipped:")
        for a_name, exp_txt in skipped_samples:
            print(f"  - Skipping: '{a_name}' (expected '{exp_txt}' in lyrics folder)")
        print()

    if not matched_pairs:
        print("[Error] No matching audio/lyrics pairs found with identical base names.")
        sys.exit(1)

    print(f"[Info] Found {len(matched_pairs)} matched pairs to process.\n")
    os.makedirs(output_dir, exist_ok=True)

    # 3. Sequential loop calling process_vocal.py
    batch_records: List[Dict[str, Any]] = []
    total_start_time = time.perf_counter()

    for idx, (audio_path, txt_path, stem) in enumerate(matched_pairs, 1):
        sample_output_dir = os.path.join(output_dir, stem)
        os.makedirs(sample_output_dir, exist_ok=True)

        print(f"[{idx}/{len(matched_pairs)}] Processing sample: '{stem}'...")
        print(f"       Audio:  {audio_path}")
        print(f"       Lyrics: {txt_path}")
        print(f"       Output: {sample_output_dir}")

        cmd = [
            sys.executable,
            PROCESS_VOCAL_PY,
            "--audio", audio_path,
            "--lyrics", txt_path,
            "--output", sample_output_dir,
            "--lang", args.lang,
            "--aligner", args.aligner,
            "--pitch", args.pitch,
            "--device", args.device,
        ]

        if args.sofa_ckpt:
            cmd.extend(["--sofa_ckpt", args.sofa_ckpt])
        if args.stars_ckpt:
            cmd.extend(["--stars_ckpt", args.stars_ckpt])

        env = dict(os.environ)
        env["PYTHONPATH"] = f"{SCRIPT_DIR}:{env.get('PYTHONPATH', '')}"

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env)
        elapsed = time.perf_counter() - t0

        status = "SUCCESS" if proc.returncode == 0 else f"FAILED (exit code {proc.returncode})"

        # Try to load summary json if produced
        summary_file = os.path.join(sample_output_dir, f"{stem}_pipeline_summary.json")
        details: Dict[str, Any] = {}
        if os.path.exists(summary_file):
            try:
                with open(summary_file, "r", encoding="utf-8") as sf:
                    details = json.load(sf)
            except Exception:
                pass

        record = {
            "index": idx,
            "sample_name": stem,
            "audio_file": os.path.basename(audio_path),
            "lyrics_file": os.path.basename(txt_path),
            "status": status,
            "elapsed_sec": round(elapsed, 2),
            "output_dir": sample_output_dir,
            "notes_count": details.get("transcription_results", {}).get("notes_count", None),
            "detected_style": details.get("transcription_results", {}).get("detected_style", {})
        }
        batch_records.append(record)
        print(f"[{idx}/{len(matched_pairs)}] Finished '{stem}' in {elapsed:.2f}s -> {status}\n")

    total_elapsed = time.perf_counter() - total_start_time

    # 4. Generate batch summary
    successful_count = sum(1 for r in batch_records if r["status"] == "SUCCESS")
    failed_count = sum(1 for r in batch_records if r["status"] != "SUCCESS")

    summary_data = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "audios_dir": audios_dir,
        "lyrics_dir": lyrics_dir,
        "total_audios": n_audios,
        "total_lyrics": n_lyrics,
        "matched_pairs": len(matched_pairs),
        "skipped_samples": [s[0] for s in skipped_samples],
        "successful": successful_count,
        "failed": failed_count,
        "total_time_sec": round(total_elapsed, 2),
        "samples": batch_records
    }

    batch_summary_path = os.path.join(output_dir, "batch_processing_summary.json")
    with open(batch_summary_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, ensure_ascii=False, indent=2)

    # 5. Print final report table
    print("=========================================================================================")
    print("                             BATCH PROCESSING SUMMARY                                    ")
    print("=========================================================================================")
    print(f"{'Idx':<4} | {'Sample Name':<25} | {'Duration':<10} | {'Notes':<6} | {'Gender':<8} | {'Status'}")
    print("-----------------------------------------------------------------------------------------")
    for r in batch_records:
        notes_str = str(r["notes_count"]) if r["notes_count"] is not None else "-"
        gender_str = r.get("detected_style", {}).get("gender", "-")
        time_str = f"{r['elapsed_sec']}s"
        print(f"{r['index']:<4} | {r['sample_name'][:25]:<25} | {time_str:<10} | {notes_str:<6} | {gender_str:<8} | {r['status']}")
    print("=========================================================================================")
    print(f"Total processed: {len(matched_pairs)} | Success: {successful_count} | Failed: {failed_count} | Skipped: {len(skipped_samples)}")
    print(f"Total execution time: {total_elapsed:.2f} s")
    print(f"Batch summary report: {batch_summary_path}\n")


if __name__ == "__main__":
    main()

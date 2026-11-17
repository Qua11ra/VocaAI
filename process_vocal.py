#!/usr/bin/env python3
"""
VocaAI Vocal Processing Pipeline
================================
Hybrid multi-model vocal pipeline combining:
  1. G2P: Language-aware grapheme-to-phoneme conversion (Russian & Chinese)
  2. Forced Alignment (Phonemes & Syllable boundaries):
     - SOFA (Singing-oriented Forced Aligner, fine-tuned on singing acoustic features)
     - MMS (Meta Massively Multilingual Speech Forced Aligner, universal fallback)
  3. Pitch Estimation (F0 contour):
     - FCPE (Default: ultra-fast, RTF ~0.05)
     - RMVPE (polyphony robust, pitch-salience based)
  4. Transcription & Techniques: STARS
     - Generates MIDI notes and detects 9 vocal techniques (vibrato, falsetto, breathy, glissando, etc.)
     - Uses refined phoneme boundaries to ensure accurate note placement.
"""

import os
import sys
import argparse
import json
import shutil
import subprocess
import time
import numpy as np
import soundfile as sf
import textgrid

# Determine VocaAI root and model directories
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")

SOFA_DIR = os.path.join(MODELS_DIR, "SOFA")
FCPE_DIR = os.path.join(MODELS_DIR, "FCPE")
RMVPE_DIR = os.path.join(MODELS_DIR, "RMVPE")
STARS_DIR = os.path.join(MODELS_DIR, "STARS")
VENV_PYTHON = os.path.join(STARS_DIR, ".venv", "bin", "python")

# Add models and root to sys.path
for p in [SCRIPT_DIR, STARS_DIR, FCPE_DIR, SOFA_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from voca_g2p import parse_lyrics, ru_phone_to_stars, detect_language
from voca_aligner import get_aligner, SOFAAligner, MMSAligner


class VocaAIPipeline:
    def __init__(self,
                 aligner="sofa",
                 sofa_ckpt=None,
                 sofa_dict=None,
                 rmvpe_ckpt=os.path.join(RMVPE_DIR, "weights", "rmvpe.pt"),
                 stars_ckpt=None,
                 stars_config=None,
                 stars_phset=None,
                 device="cpu"):
        self.device = device
        self.aligner_type = aligner.lower() if aligner else "sofa"
        self.sofa_ckpt = sofa_ckpt
        self.sofa_dict = sofa_dict
        self.rmvpe_ckpt = rmvpe_ckpt
        self.stars_ckpt = stars_ckpt
        self.stars_config = stars_config
        self.stars_phset = stars_phset

        # Verify checkpoint paths if provided
        for name, ckpt in [("SOFA", sofa_ckpt), ("RMVPE", rmvpe_ckpt), ("STARS", stars_ckpt)]:
            if ckpt and not os.path.exists(ckpt):
                print(f"[Warning] {name} checkpoint not found at: {ckpt}")

    def resolve_stars_resources(self, lang="ru"):
        """
        Resolves the appropriate STARS model checkpoint, config, and phone set.
        Prioritizes native Russian checkpoint when processing Russian singing.
        """
        if self.stars_ckpt is not None:
            ckpt = self.stars_ckpt
            cfg = self.stars_config or os.path.join(STARS_DIR, "configs", "stars_chinese.yaml")
            phset = self.stars_phset or os.path.join(STARS_DIR, "chinese_phone_set.json")
            return ckpt, cfg, phset, False

        # If Japanese language, check for native Japanese STARS model
        if lang in ("ja", "jp"):
            ja_ckpt_dir = os.path.join(STARS_DIR, "checkpoints", "stars_japanese")
            best_ckpt = os.path.join(ja_ckpt_dir, "model_ckpt_best.pt")
            if os.path.exists(best_ckpt):
                ja_ckpt = best_ckpt
            else:
                step_ckpts = [
                    os.path.join(ja_ckpt_dir, f)
                    for f in os.listdir(ja_ckpt_dir)
                    if f.startswith("model_ckpt_steps_") and f.endswith(".ckpt")
                ] if os.path.exists(ja_ckpt_dir) else []
                if step_ckpts:
                    step_ckpts.sort(key=lambda x: int(os.path.splitext(os.path.basename(x))[0].split("_")[-1]))
                    ja_ckpt = step_ckpts[-1]
                else:
                    ja_ckpt = None

            if ja_ckpt and os.path.exists(ja_ckpt):
                ja_cfg = os.path.join(STARS_DIR, "configs", "stars_japanese.yaml")
                ja_phset = os.path.join(STARS_DIR, "data", "processed", "japanese", "phone_set.json")
                if os.path.exists(ja_cfg) and os.path.exists(ja_phset):
                    return ja_ckpt, ja_cfg, ja_phset, True

        # If Russian language, check for native Russian STARS model
        if lang == "ru":
            ru_ckpt_dir = os.path.join(STARS_DIR, "checkpoints", "stars_russian")
            best_ckpt = os.path.join(ru_ckpt_dir, "model_ckpt_best.pt")
            if os.path.exists(best_ckpt):
                ru_ckpt = best_ckpt
            else:
                step_ckpts = [
                    os.path.join(ru_ckpt_dir, f)
                    for f in os.listdir(ru_ckpt_dir)
                    if f.startswith("model_ckpt_steps_") and f.endswith(".ckpt")
                ] if os.path.exists(ru_ckpt_dir) else []
                if step_ckpts:
                    step_ckpts.sort(key=lambda x: int(os.path.splitext(os.path.basename(x))[0].split("_")[-1]))
                    ru_ckpt = step_ckpts[-1]
                else:
                    ru_ckpt = None

            if ru_ckpt and os.path.exists(ru_ckpt):
                ru_cfg = os.path.join(STARS_DIR, "configs", "stars_russian.yaml")
                ru_phset = os.path.join(STARS_DIR, "data", "processed", "russian", "phone_set.json")
                if os.path.exists(ru_cfg) and os.path.exists(ru_phset):
                    return ru_ckpt, ru_cfg, ru_phset, True

        # Default fallback: Chinese STARS model
        zh_ckpt = os.path.join(STARS_DIR, "checkpoints", "stars_chinese", "model_ckpt_steps_200000.ckpt")
        zh_cfg = os.path.join(STARS_DIR, "configs", "stars_chinese.yaml")
        zh_phset = os.path.join(STARS_DIR, "chinese_phone_set.json")
        return zh_ckpt, zh_cfg, zh_phset, False

    def run_pitch_extraction(self, wav_path, method="fcpe", hop_size=160):
        """
        Extracts F0 contour using FCPE (fast) or RMVPE (polyphony-robust).
        """
        audio, sr = sf.read(wav_path)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        t_start = time.perf_counter()
        if method.lower() == "fcpe":
            import torch
            from torchfcpe import spawn_bundled_infer_model
            model = spawn_bundled_infer_model(device=self.device)
            audio_len = len(audio)
            f0_target_len = (audio_len // hop_size) + 1
            audio_tensor = torch.from_numpy(audio).float().unsqueeze(0).unsqueeze(-1).to(self.device)

            with torch.no_grad():
                f0 = model.infer(
                    audio_tensor,
                    sr=sr,
                    decoder_mode="local_argmax",
                    threshold=0.006,
                    f0_min=50,
                    f0_max=1100,
                    interp_uv=False,
                    output_interp_target_length=f0_target_len
                )
            f0_np = f0.squeeze().cpu().numpy()
            time_stamps = np.arange(len(f0_np)) * (hop_size / sr)
        else:
            from modules.pe.rmvpe import RMVPE
            model = RMVPE(self.rmvpe_ckpt, device=self.device)
            f0_np = model.infer_from_audio(audio.astype(np.float32), sample_rate=sr, thred=0.03)
            time_stamps = np.arange(len(f0_np)) * (hop_size / 16000)

        elapsed = time.perf_counter() - t_start
        audio_dur = len(audio) / sr
        rtf = elapsed / max(audio_dur, 1e-4)

        return {
            "method": method.upper(),
            "time": time_stamps,
            "f0": f0_np,
            "elapsed_sec": elapsed,
            "RTF": rtf
        }

    def run_sofa_alignment(self, wav_path, phonemes, temp_dir, sofa_ckpt=None):
        """
        Direct wrapper for SOFA forced alignment.
        """
        aligner = get_aligner("sofa", sofa_ckpt=sofa_ckpt or self.sofa_ckpt)
        return aligner.align(wav_path, phonemes, temp_dir, ckpt_path=sofa_ckpt)

    def run_mms_alignment(self, wav_path, phonemes, words, ph2words, temp_dir):
        """
        Direct wrapper for Meta MMS forced alignment.
        """
        aligner = get_aligner("mms", device=self.device)
        return aligner.align(wav_path, phonemes, words=words, ph2words=ph2words, temp_dir=temp_dir)

    def run_stars_transcription(self, wav_path, phonemes, characters, ph2words_input, intervals, output_dir, lang="zh"):
        """
        Runs STARS to extract MIDI notes and predict singing techniques.
        """
        stars_input_dir = os.path.join(output_dir, "stars_temp")
        os.makedirs(stars_input_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(wav_path))[0]

        # Calculate phoneme durations from intervals (clamped to min 20ms to prevent BinarizationError)
        ph_durs = [max(itv["dur"], 0.02) for itv in intervals]
        ph_names = [itv["ph"] for itv in intervals]

        # Resolve active STARS resources
        active_stars_ckpt, active_stars_config, active_stars_phset, is_native_lang = self.resolve_stars_resources(lang)
        if is_native_lang:
            model_type = "Native Japanese" if lang in ("ja", "jp") else "Native Russian"
        else:
            model_type = "Cross-Lingual Chinese"
        print(f"      Using STARS model: {os.path.basename(active_stars_ckpt)} ({model_type})")

        # Map phonemes: if native lang (Russian/Japanese), keep phone names directly
        if is_native_lang:
            stars_ph_names = []
            for p in ph_names:
                if p in ("SP", "<SP>"):
                    stars_ph_names.append("<SP>")
                elif p in ("AP", "<AP>"):
                    stars_ph_names.append("<AP>")
                else:
                    stars_ph_names.append(p)
        elif lang in ("ja", "jp"):
            stars_ph_names = [ja_phone_to_stars(p) for p in ph_names]
        elif lang == "ru":
            stars_ph_names = [ru_phone_to_stars(p) for p in ph_names]
        else:
            stars_ph_names = []
            for p in ph_names:
                if p == "SP":
                    stars_ph_names.append("<SP>")
                elif p == "AP":
                    stars_ph_names.append("<AP>")
                else:
                    stars_ph_names.append(p)

        # Ensure ph2words matches length of ph_names
        if ph2words_input and len(ph2words_input) == len(stars_ph_names):
            ph2words = ph2words_input
        else:
            ph2words = []
            char_idx = 0
            for ph in stars_ph_names:
                ph2words.append(min(char_idx, len(characters) - 1) if characters else 0)
                if ph not in ("<SP>", "<AP>", "SP", "AP"):
                    char_idx = min(char_idx + 1, len(characters) - 1)

        meta_item = {
            "item_name": base_name,
            "wav_fn": os.path.abspath(wav_path),
            "ph": stars_ph_names,
            "word": characters if characters else stars_ph_names,
            "words": characters if characters else stars_ph_names,
            "ph2words": ph2words,
            "ph_durs": ph_durs,
            "word_durs": [sum(ph_durs) / max(len(characters), 1)] * len(characters) if characters else ph_durs
        }

        meta_json_path = os.path.abspath(os.path.join(stars_input_dir, "metadata.json"))
        with open(meta_json_path, "w", encoding="utf-8") as f:
            json.dump([meta_item], f, ensure_ascii=False, indent=2)

        output_dir = os.path.abspath(output_dir)
        cmd = [
            VENV_PYTHON,
            os.path.join(STARS_DIR, "inference", "stars.py"),
            "--ckpt", active_stars_ckpt,
            "--config", active_stars_config,
            "--phset", active_stars_phset,
            "--metadata", meta_json_path,
            "-o", output_dir,
            "--bsz", "1",
            "--ds_workers", "0",
            "--save_plot"
        ]

        env = dict(os.environ)
        env["PYTHONPATH"] = f"{STARS_DIR}:{RMVPE_DIR}"
        env["MPLCONFIGDIR"] = "/tmp"

        t_start = time.perf_counter()
        proc = subprocess.run(cmd, env=env, cwd=STARS_DIR, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        elapsed = time.perf_counter() - t_start

        if proc.returncode != 0:
            print("[STARS Error Output]:\n", proc.stderr)
            raise RuntimeError(f"STARS failed with code {proc.returncode}: {proc.stderr}")

        return elapsed

    def process(self, wav_path, lyrics, output_dir, aligner_type=None, pitch_method="fcpe", lang="auto", sofa_ckpt=None):
        """
        Executes the full hybrid pipeline:
          1. G2P conversion (Russian singing phonemes or Opencpop, Auto-detected)
          2. Forced alignment (SOFA singing aligner or Meta MMS universal fallback)
          3. Pitch extraction (FCPE/RMVPE)
          4. STARS MIDI transcription & technique detection
          5. Aggregated report generation
        """
        output_dir = os.path.abspath(output_dir)
        wav_path = os.path.abspath(wav_path)
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(wav_path))[0]

        lyrics_file = None
        if os.path.isfile(lyrics):
            lyrics_file = os.path.abspath(lyrics)
            with open(lyrics_file, "r", encoding="utf-8") as f:
                lyrics_text = f.read().strip()
        else:
            lyrics_text = str(lyrics).strip()

        # Language resolution
        target_lang = lang if lang != "auto" else detect_language(lyrics_text)
        active_aligner = (aligner_type or self.aligner_type).lower()

        # Dynamic selection of SOFA checkpoint & dictionary based on language
        chosen_sofa_ckpt = sofa_ckpt or self.sofa_ckpt
        chosen_sofa_dict = self.sofa_dict
        if chosen_sofa_ckpt is None:
            if target_lang in ("ja", "jp"):
                jp_ckpt = os.path.join(SOFA_DIR, "ckpt", "v1.0.0_japanese_singing.ckpt")
                if not os.path.exists(jp_ckpt):
                    jp_ckpt = os.path.join(SOFA_DIR, "ckpt", "japanese_singing.ckpt")
                if os.path.exists(jp_ckpt):
                    chosen_sofa_ckpt = jp_ckpt
                else:
                    chosen_sofa_ckpt = os.path.join(SOFA_DIR, "ckpt", "v1.0.0_mandarin_singing.ckpt")
            elif target_lang == "ru":
                ru_ckpt = os.path.join(SOFA_DIR, "ckpt", "v1.0.0_russian_singing.ckpt")
                if not os.path.exists(ru_ckpt):
                    ru_ckpt = os.path.join(SOFA_DIR, "ckpt", "russian_singing.ckpt")
                if os.path.exists(ru_ckpt):
                    chosen_sofa_ckpt = ru_ckpt
                else:
                    chosen_sofa_ckpt = os.path.join(SOFA_DIR, "ckpt", "v1.0.0_mandarin_singing.ckpt")
            else:
                chosen_sofa_ckpt = os.path.join(SOFA_DIR, "ckpt", "v1.0.0_mandarin_singing.ckpt")

        if chosen_sofa_dict is None:
            if target_lang in ("ja", "jp"):
                chosen_sofa_dict = os.path.join(SOFA_DIR, "dictionary", "japanese_singing.txt")
            elif target_lang == "ru":
                chosen_sofa_dict = os.path.join(SOFA_DIR, "dictionary", "russian_singing.txt")
            else:
                chosen_sofa_dict = os.path.join(SOFA_DIR, "dictionary", "opencpop-extension.txt")

        # Determine G2P mode
        if "japanese" in os.path.basename(chosen_sofa_ckpt).lower() or target_lang in ("ja", "jp"):
            g2p_mode = "sofa_ja"
        elif "russian" in os.path.basename(chosen_sofa_ckpt).lower() or target_lang == "ru":
            g2p_mode = "sofa_ru"
        else:
            g2p_mode = "opencpop"

        print(f"\n[1/4] Parsing lyrics and phonemes...")
        if lyrics_file:
            print(f"      Lyrics file: {lyrics_file}")
        phonemes, characters, ph2words, detected_lang = parse_lyrics(
            lyrics_text, lang=lang, dictionary_path=chosen_sofa_dict, g2p_mode=g2p_mode
        )
        print(f"      Language: {detected_lang.upper()} (mode: {lang}, g2p: {g2p_mode})")
        print(f"      Lyrics preview: '{lyrics_text[:100]}...'")
        print(f"      Words ({len(characters)}): {' '.join(characters[:15])}...")
        print(f"      Phonemes ({len(phonemes)}): {' '.join(phonemes[:30])}...")

        # Step 2: Forced Alignment (SOFA or MMS)
        if active_aligner == "sofa":
            print(f"\n[2/4] Running Forced Alignment (SOFA: {os.path.basename(chosen_sofa_ckpt)})...")
            align_intervals, align_time, tg_path = self.run_sofa_alignment(
                wav_path, phonemes, output_dir, sofa_ckpt=chosen_sofa_ckpt
            )
            aligner_desc = f"SOFA ({os.path.basename(chosen_sofa_ckpt)})"
        elif active_aligner in ("mms", "mms_fa"):
            print(f"\n[2/4] Running Forced Alignment (Meta MMS Forced Aligner - Universal Fallback)...")
            align_intervals, align_time, tg_path = self.run_mms_alignment(
                wav_path, phonemes, words=characters, ph2words=ph2words, temp_dir=output_dir
            )
            aligner_desc = "Meta MMS-FA (Multilingual CTC)"
        else:
            raise ValueError(f"Unsupported aligner: {active_aligner}. Choose 'sofa' or 'mms'.")

        print(f"      {active_aligner.upper()} completed in {align_time:.2f}s, found {len(align_intervals)} intervals.")

        # Save TextGrid to final output
        final_align_tg = os.path.join(output_dir, f"{base_name}_{active_aligner}_alignment.TextGrid")
        if tg_path != final_align_tg and os.path.exists(tg_path):
            shutil.copy(tg_path, final_align_tg)

        print(f"\n[3/4] Running Pitch Extraction ({pitch_method.upper()})...")
        pitch_res = self.run_pitch_extraction(wav_path, method=pitch_method)
        print(f"      Pitch ({pitch_res['method']}) finished in {pitch_res['elapsed_sec']:.2f}s (RTF: {pitch_res['RTF']:.4f}).")

        # Save F0 contour
        f0_output_csv = os.path.join(output_dir, f"{base_name}_f0.csv")
        np.savetxt(f0_output_csv, np.column_stack((pitch_res["time"], pitch_res["f0"])),
                   delimiter=",", header="time_s,f0_hz", comments="")

        print(f"\n[4/4] Running STARS MIDI Transcription & Singing Techniques...")
        stars_time = self.run_stars_transcription(
            wav_path, phonemes, characters, ph2words, align_intervals, output_dir, lang=detected_lang
        )
        print(f"      STARS completed in {stars_time:.2f}s.")

        # Parse final techniques and notes if generated
        tg_stars_path = os.path.join(output_dir, "textgrid", f"{base_name}.TextGrid")
        detected_techniques = {}
        if os.path.exists(tg_stars_path):
            tg_stars = textgrid.TextGrid.fromFile(tg_stars_path)
            for tier in tg_stars.tiers:
                if tier.name not in ("words", "phones"):
                    tech_active = [itv.mark for itv in tier if itv.mark and itv.mark != "0"]
                    if tech_active:
                        detected_techniques[tier.name] = len(tech_active)

        stars_json_out = os.path.join(output_dir, "output.json")
        note_count = 0
        detected_style = {}
        if os.path.exists(stars_json_out):
            try:
                with open(stars_json_out, "r", encoding="utf-8") as f:
                    stars_res_list = json.load(f)
                if stars_res_list:
                    item_res = stars_res_list[0]
                    note_count = len(item_res.get("note_list", item_res.get("note_durs", [])))
                    detected_style = item_res.get("style", {})
                    tech_names = ['bubble', 'breathe', 'pharyngeal', 'vibrato', 'glissando', 'mixed', 'falsetto', 'weak', 'strong']
                    for tech in tech_names:
                        tech_key = f"{tech}_tech"
                        if tech_key in item_res:
                            actives = sum(1 for val in item_res[tech_key] if val > 0)
                            if actives > 0:
                                detected_techniques[tech] = actives
            except Exception as e:
                print(f"Warning: Failed to parse stars output.json: {e}")

        # Build pipeline summary
        summary = {
            "item_name": base_name,
            "language": detected_lang,
            "wav_fn": os.path.abspath(wav_path),
            "lyrics_file": lyrics_file,
            "lyrics": lyrics_text,
            "words_count": len(characters),
            "phonemes_count": len(phonemes),
            "phonemes": phonemes,
            "pipeline_architecture": {
                "g2p": f"VocaG2P ({detected_lang.upper()}, mode: {g2p_mode})",
                "forced_alignment": aligner_desc,
                "pitch_tracking": f"{pitch_res['method']} (RTF: {pitch_res['RTF']:.4f})",
                "transcription_and_style": "STARS Unified Framework"
            },
            "performance": {
                "alignment_sec": round(align_time, 2),
                "pitch_extraction_sec": round(pitch_res["elapsed_sec"], 2),
                "stars_transcription_sec": round(stars_time, 2),
                "total_processing_sec": round(align_time + pitch_res["elapsed_sec"] + stars_time, 2)
            },
            "transcription_results": {
                "notes_count": note_count,
                "detected_techniques": detected_techniques,
                "detected_style": detected_style
            },
            "output_files": {
                "alignment_textgrid": final_align_tg,
                "f0_contour_csv": f0_output_csv,
                "stars_textgrid": tg_stars_path if os.path.exists(tg_stars_path) else None,
                "stars_midi_dir": os.path.join(output_dir, "midi"),
                "stars_json": stars_json_out if os.path.exists(stars_json_out) else None
            }
        }

        summary_json = os.path.join(output_dir, f"{base_name}_pipeline_summary.json")
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print("\n==============================================================")
        print("          HYBRID PIPELINE PROCESSING COMPLETED                ")
        print("==============================================================")
        print(f"Language:        {detected_lang.upper()}")
        print(f"Aligner:         {aligner_desc}")
        print(f"Total Time:      {summary['performance']['total_processing_sec']} s")
        print(f"Notes Detected:  {note_count}")
        print(f"Alignment TG:    {final_align_tg}")
        print(f"F0 Contour:      {f0_output_csv}")
        print(f"MIDI & Plots:    {os.path.join(output_dir, 'midi')}")
        print(f"Summary JSON:    {summary_json}")
        print("==============================================================\n")
        return summary


def main():
    parser = argparse.ArgumentParser(
        description="VocaAI: Hybrid Multi-Model Vocal Processing Pipeline (G2P + SOFA/MMS + FCPE/RMVPE + STARS)"
    )
    parser.add_argument("--audio", "-a", type=str, required=True, help="Path to input audio .wav file")
    parser.add_argument("--lyrics", "-l", type=str, required=True, help="Path to .txt file containing song lyrics")
    parser.add_argument("--output", "-o", type=str, default="output", help="Output directory")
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
    parser.add_argument("--device", "-d", type=str, default="cpu", help="Device: 'cpu' or 'cuda'")

    args = parser.parse_args()

    if not os.path.isfile(args.lyrics):
        raise FileNotFoundError(f"Lyrics file not found: {args.lyrics}")

    pipeline = VocaAIPipeline(
        aligner=args.aligner,
        sofa_ckpt=args.sofa_ckpt,
        stars_ckpt=args.stars_ckpt,
        device=args.device
    )
    pipeline.process(
        wav_path=args.audio,
        lyrics=args.lyrics,
        output_dir=args.output,
        aligner_type=args.aligner,
        pitch_method=args.pitch,
        lang=args.lang,
        sofa_ckpt=args.sofa_ckpt
    )


if __name__ == "__main__":
    main()

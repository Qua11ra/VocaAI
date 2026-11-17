"""
MMS Forced Aligner Module
=========================
Wrapper for Meta MMS (Massively Multilingual Speech) Forced Aligner.
Uses torchaudio.pipelines.MMS_FA and uroman for universal multilingual forced alignment.
Serves as an out-of-the-box fallback and universal aligner.
"""

import os
import re
import time
import textgrid
import torch
import torchaudio


class MMSAligner:
    def __init__(self, device="cpu"):
        self.device = device
        self._bundle = None
        self._model = None
        self._tokenizer = None
        self._aligner = None
        self._uroman = None

    def _lazy_init(self):
        if self._model is None:
            import uroman
            self._bundle = torchaudio.pipelines.MMS_FA
            self._model = self._bundle.get_model().to(self.device)
            self._model.eval()
            self._tokenizer = self._bundle.get_tokenizer()
            self._aligner = self._bundle.get_aligner()
            self._uroman = uroman.Uroman()

    def align(self, wav_path, phonemes, words=None, ph2words=None, temp_dir="."):
        """
        Runs MMS forced alignment and returns phone/token intervals with start/end in seconds.

        Args:
            wav_path: path to input .wav file
            phonemes: list of phoneme strings (e.g. from G2P)
            words: list of word/character strings
            ph2words: list mapping each phoneme in `phonemes` to an index in `words`
            temp_dir: directory to store the output TextGrid

        Returns:
            intervals: list of dicts with keys 'ph', 'start', 'end', 'dur'
            elapsed: float duration in seconds
            tg_path: path to generated TextGrid file
        """
        self._lazy_init()
        os.makedirs(temp_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(wav_path))[0]
        t_start = time.perf_counter()

        # 1. Load and resample audio to 16kHz mono using soundfile
        import soundfile as sf
        audio_np, sr = sf.read(wav_path, dtype="float32")
        if audio_np.ndim == 1:
            waveform = torch.from_numpy(audio_np).unsqueeze(0)
        elif audio_np.ndim == 2:
            # sf.read returns (frames, channels)
            waveform = torch.from_numpy(audio_np.T)
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        else:
            waveform = torch.from_numpy(audio_np).unsqueeze(0)

        if sr != self._bundle.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self._bundle.sample_rate)

        total_dur = waveform.shape[1] / self._bundle.sample_rate

        # 2. Extract log-softmax emissions
        with torch.no_grad():
            emissions, _ = self._model(waveform.to(self.device))
            emissions = torch.log_softmax(emissions, dim=-1)
        emission = emissions[0].cpu().detach()
        num_frames = emission.size(0)
        frame_ratio = total_dur / max(num_frames, 1)

        # 3. Clean and romanize words
        words_list = words if words else [p for p in phonemes if p not in ("SP", "<SP>", "AP", "<AP>")]
        valid_words = []
        valid_chars = set(self._bundle.get_dict().keys()) - {'-', '*'}

        for w_idx, w in enumerate(words_list):
            clean_w = re.sub(r"[^\w\s]", "", str(w)).strip()
            if clean_w:
                rom = self._uroman.romanize_string(clean_w).lower()
                rom_clean = "".join([c for c in rom if c in valid_chars])
                if rom_clean:
                    valid_words.append((w_idx, w, rom_clean))

        # 4. Perform alignment using Meta MMS emission
        word_spans = []
        if valid_words:
            tokens = self._tokenizer([item[2] for item in valid_words])
            try:
                spans_per_word = self._aligner(emission, tokens)
                for (w_idx, orig_w, rom_w), spans in zip(valid_words, spans_per_word):
                    if spans:
                        s_time = spans[0].start * frame_ratio
                        e_time = spans[-1].end * frame_ratio
                        word_spans.append({
                            "word_idx": w_idx,
                            "word": orig_w,
                            "start": max(0.0, s_time),
                            "end": min(total_dur, max(s_time + 0.05, e_time))
                        })
            except Exception as e:
                print(f"[Warning] MMS Aligner token alignment warning: {e}. Falling back to even distribution.")

        # VAD-guided Intelligent Span Extension
        # MMS emissions locate vowel/consonant acoustic centers (often 20-50ms spikes).
        # We extend each word to cover its full sustained singing duration up to the next word or end of voice.
        if word_spans:
            try:
                import librosa
                import numpy as np
                rms = librosa.feature.rms(y=audio_np if audio_np.ndim == 1 else audio_np.mean(axis=0), hop_length=256)[0]
                times = librosa.times_like(rms, sr=sr, hop_length=256)
                vad_mask = rms > (np.max(rms) * 0.08)
                vad_times = times[vad_mask]
                vad_start = float(vad_times[0]) if len(vad_times) else 0.0
                vad_end = float(vad_times[-1]) if len(vad_times) else total_dur

                for i in range(len(word_spans)):
                    cur = word_spans[i]
                    if i + 1 < len(word_spans):
                        next_s = word_spans[i + 1]["start"]
                        cur["end"] = max(cur["end"], next_s)
                    else:
                        cur["end"] = max(cur["end"], min(total_dur, vad_end))
            except Exception as e:
                pass

        # If no words could be aligned, fallback to uniform span
        if not word_spans and len(words_list) > 0:
            step = total_dur / len(words_list)
            for idx, w in enumerate(words_list):
                word_spans.append({
                    "word_idx": idx,
                    "word": w,
                    "start": idx * step,
                    "end": (idx + 1) * step
                })

        # 5. Distribute phonemes across aligned word segments
        constructed_intervals = []
        last_end = 0.0

        for w_info in word_spans:
            w_idx = w_info["word_idx"]
            w_start = w_info["start"]
            w_end = w_info["end"]

            # Inter-word silence / SP
            if w_start > last_end + 0.03:
                constructed_intervals.append({
                    "ph": "<SP>",
                    "start": round(last_end, 4),
                    "end": round(w_start, 4),
                    "dur": max(round(w_start - last_end, 4), 0.02)
                })

            # Identify phonemes belonging to this word
            if ph2words is not None:
                w_ph_list = [
                    phonemes[p_i] for p_i, mapped_idx in enumerate(ph2words)
                    if mapped_idx == w_idx and phonemes[p_i] not in ("SP", "<SP>", "AP", "<AP>")
                ]
            else:
                w_ph_list = [w_info["word"]]

            if not w_ph_list:
                w_ph_list = [w_info["word"]]

            n_ph = len(w_ph_list)
            ph_dur = (w_end - w_start) / max(n_ph, 1)

            for j, ph in enumerate(w_ph_list):
                p_s = w_start + j * ph_dur
                p_e = p_s + ph_dur
                constructed_intervals.append({
                    "ph": ph,
                    "start": round(p_s, 4),
                    "end": round(p_e, 4),
                    "dur": max(round(ph_dur, 4), 0.02)
                })

            last_end = w_end

        # Trailing silence
        if total_dur > last_end + 0.005:
            constructed_intervals.append({
                "ph": "<SP>",
                "start": round(last_end, 4),
                "end": round(total_dur, 4),
                "dur": max(round(total_dur - last_end, 4), 0.02)
            })
            last_end = total_dur

        # If phonemes list had specific boundaries or was empty, ensure safety
        if not constructed_intervals:
            constructed_intervals.append({
                "ph": "<SP>",
                "start": 0.0,
                "end": round(total_dur, 4),
                "dur": round(total_dur, 4)
            })

        # 6. Generate Praat TextGrid
        max_time = round(total_dur, 4)
        tg = textgrid.TextGrid(minTime=0.0, maxTime=max_time)
        word_tier = textgrid.IntervalTier(name="words", minTime=0.0, maxTime=max_time)
        
        # Add word intervals and fill gaps with silence
        cur_w_t = 0.0
        for w_info in word_spans:
            w_s = round(w_info["start"], 4)
            w_e = round(w_info["end"], 4)
            if w_s > cur_w_t + 0.005:
                word_tier.add(cur_w_t, w_s, "")
            word_tier.add(w_s, w_e, str(w_info["word"]))
            cur_w_t = w_e
        if cur_w_t < max_time - 0.005:
            word_tier.add(cur_w_t, max_time, "")

        phone_tier = textgrid.IntervalTier(name="phones", minTime=0.0, maxTime=max_time)
        cur_p_t = 0.0
        for itv in constructed_intervals:
            p_s = round(itv["start"], 4)
            p_e = round(itv["end"], 4)
            if p_s > cur_p_t + 0.005:
                phone_tier.add(cur_p_t, p_s, "<SP>")
            phone_tier.add(p_s, p_e, str(itv["ph"]))
            cur_p_t = p_e
        if cur_p_t < max_time - 0.005:
            phone_tier.add(cur_p_t, max_time, "<SP>")

        tg.tiers.append(word_tier)
        tg.tiers.append(phone_tier)

        tg_path = os.path.join(temp_dir, f"{base_name}_mms_alignment.TextGrid")
        tg.write(tg_path)

        elapsed = time.perf_counter() - t_start
        return constructed_intervals, elapsed, tg_path

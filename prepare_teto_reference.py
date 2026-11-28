#!/usr/bin/env python3
"""
prepare_teto_reference.py
Собирает референс-файл тембра из сэмплов Kasane Teto (или любого другого голоса).

Запуск:
  python prepare_teto_reference.py \
      --samples-dir ../samples/teto \
      --output teto_reference.wav \
      --min-rms -38 \
      --target-duration 25 \
      --exclude-breath
"""

import argparse
import os
import wave
import struct
import math
import random

# ──────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────

def read_wav(path):
    """Читает WAV, возвращает (samples: list[float], sr: int, nch: int)."""
    with wave.open(path, 'rb') as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        sw = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    fmt = {1: 'b', 2: 'h', 4: 'i'}[sw]
    samples = list(struct.unpack(f'<{len(raw)//sw}{fmt}', raw))
    maxval = 2 ** (8 * sw - 1)
    samples = [s / maxval for s in samples]
    return samples, sr, nch


def mono_mix(samples, nch):
    """Смешивает каналы в моно."""
    if nch == 1:
        return samples
    return [sum(samples[i:i+nch]) / nch for i in range(0, len(samples), nch)]


def rms_dbfs(samples):
    if not samples:
        return -math.inf
    mean_sq = sum(s*s for s in samples) / len(samples)
    if mean_sq == 0:
        return -math.inf
    return 20 * math.log10(math.sqrt(mean_sq))


def resample_linear(samples, src_sr, dst_sr):
    """Простой линейный ресемплинг (без зависимостей)."""
    if src_sr == dst_sr:
        return samples
    ratio = src_sr / dst_sr
    out_len = int(len(samples) / ratio)
    out = []
    for i in range(out_len):
        pos = i * ratio
        lo = int(pos)
        hi = min(lo + 1, len(samples) - 1)
        frac = pos - lo
        out.append(samples[lo] * (1 - frac) + samples[hi] * frac)
    return out


def normalize(samples, target_dbfs=-20.0):
    """Нормализует амплитуду."""
    cur = rms_dbfs(samples)
    if cur == -math.inf:
        return samples
    gain = 10 ** ((target_dbfs - cur) / 20)
    return [min(1.0, max(-1.0, s * gain)) for s in samples]


def write_wav(path, samples, sr):
    """Сохраняет WAV 16-bit PCM mono."""
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        clipped = [max(-32768, min(32767, int(s * 32767))) for s in samples]
        w.writeframes(struct.pack(f'<{len(clipped)}h', *clipped))


# ──────────────────────────────────────────────────
# main
# ──────────────────────────────────────────────────

BREATH_PATTERNS = ['_息', 'bre', 'abre', 'arebre']


def is_breath(name):
    low = name.lower()
    return any(p in low for p in BREATH_PATTERNS)


def main():
    parser = argparse.ArgumentParser(
        description='Prepare voice reference from voicebank samples')
    parser.add_argument('--samples-dir', required=True,
                        help='Путь к папке с .wav сэмплами (напр. ../samples/teto)')
    parser.add_argument('--output', required=True,
                        help='Путь к выходному референс-файлу (напр. teto_reference.wav)')
    parser.add_argument('--min-rms', type=float, default=-38.0,
                        help='Минимальный RMS dBFS для включения файла (default: -38)')
    parser.add_argument('--target-duration', type=float, default=25.0,
                        help='Целевая длительность референса в секундах (default: 25)')
    parser.add_argument('--exclude-breath', action='store_true',
                        help='Исключить файлы дыхания (_息, bre*)')
    parser.add_argument('--target-sr', type=int, default=44100,
                        help='Частота дискретизации выходного файла (default: 44100)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Seed для воспроизводимой выборки файлов')
    args = parser.parse_args()

    random.seed(args.seed)

    if not os.path.isdir(args.samples_dir):
        print(f'[ERROR] Папка не найдена: {args.samples_dir}')
        return 1

    wav_files = sorted([
        os.path.join(args.samples_dir, f)
        for f in os.listdir(args.samples_dir)
        if f.lower().endswith('.wav')
    ])
    print(f'[INFO] Найдено .wav файлов: {len(wav_files)}')

    # Фильтрация
    candidates = []
    skipped_breath = 0
    skipped_quiet = 0
    skipped_short = 0

    for path in wav_files:
        name = os.path.basename(path)
        if args.exclude_breath and is_breath(name):
            skipped_breath += 1
            continue
        try:
            samples, sr, nch = read_wav(path)
        except Exception as e:
            print(f'[WARN] Не удалось прочитать {name}: {e}')
            continue
        mono = mono_mix(samples, nch)
        dur = len(mono) / sr
        if dur < 0.3:
            skipped_short += 1
            continue
        rms = rms_dbfs(mono)
        if rms < args.min_rms:
            skipped_quiet += 1
            continue
        candidates.append((path, mono, sr, dur, rms))

    print(f'[INFO] Пропущено: дыхание={skipped_breath}, тихие={skipped_quiet}, короткие={skipped_short}')
    print(f'[INFO] Кандидатов для конкатенации: {len(candidates)}')

    if not candidates:
        print('[ERROR] Нет подходящих файлов. Смягчите --min-rms или уберите фильтры.')
        return 1

    # Сортируем по RMS (лучшие первые), перемешиваем лучшую половину
    candidates.sort(key=lambda x: x[4], reverse=True)
    top = candidates[:max(len(candidates)//2, 30)]
    random.shuffle(top)

    # Набираем нужную длительность
    combined = []
    gap_samples = int(args.target_sr * 0.05)  # 50 мс тишина между сэмплами
    gap = [0.0] * gap_samples
    total_dur = 0.0
    used = 0

    for path, mono, sr, dur, rms in top:
        if total_dur >= args.target_duration:
            break
        resampled = resample_linear(mono, sr, args.target_sr)
        combined += resampled + gap
        total_dur += dur
        used += 1

    print(f'[INFO] Использовано файлов: {used}, суммарная длительность: {total_dur:.1f} сек')

    # Нормализация
    combined = normalize(combined, target_dbfs=-20.0)

    # Обрезаем точно до target_duration
    max_samples = int(args.target_duration * args.target_sr)
    combined = combined[:max_samples]

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    write_wav(args.output, combined, args.target_sr)
    actual_dur = len(combined) / args.target_sr
    print(f'[OK] Референс сохранён: {args.output}  ({actual_dur:.1f} сек, {args.target_sr} Hz)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

#!/usr/bin/env python3
"""
prepare_reference.py — Подготовка референсного аудио тембра из папки с сэмплами.

Собирает чистые вокальные сэмплы (отфильтровывая тишину и дыхание),
конкатенирует их и сохраняет единый файл-референс для Seed-VC.

Использование:
    python prepare_reference.py --source-dir ./samples/teto --output teto_reference.wav
    python prepare_reference.py --source-dir ./samples/teto --output ref.wav --target-duration 25 --min-rms -38
"""

import argparse
import os
import sys
import wave
import struct
import math
import random
import array

EXCLUDE_PATTERNS = ["息", "bre", "abre", "arebre"]


def compute_rms_db(frames: bytes, sampwidth: int) -> float:
    """Вычислить RMS уровень в dBFS."""
    if sampwidth == 2:
        fmt = f"{len(frames) // 2}h"
        samples = struct.unpack(fmt, frames)
    elif sampwidth == 1:
        samples = [b - 128 for b in frames]
    else:
        return -99.0
    sq_sum = sum(s * s for s in samples)
    if sq_sum == 0:
        return -99.0
    rms = math.sqrt(sq_sum / len(samples))
    max_val = 32767 if sampwidth == 2 else 128
    db = 20 * math.log10(rms / max_val)
    return db


def resample_frames(frames: bytes, src_sr: int, dst_sr: int, sampwidth: int) -> bytes:
    """Простой линейный ресэмплинг (только если sr отличается)."""
    if src_sr == dst_sr:
        return frames
    # Используем python array для простого линейного ресэмплинга
    if sampwidth == 2:
        src = array.array('h', frames)
    else:
        src = array.array('B', frames)
    ratio = dst_sr / src_sr
    dst_len = int(len(src) * ratio)
    dst = array.array(src.typecode, [0] * dst_len)
    for i in range(dst_len):
        src_idx = i / ratio
        lo = int(src_idx)
        hi = min(lo + 1, len(src) - 1)
        frac = src_idx - lo
        dst[i] = int(src[lo] * (1 - frac) + src[hi] * frac)
    return bytes(dst)


def load_wav_info(path: str):
    """Загрузить метаданные wav файла."""
    with wave.open(path, 'rb') as w:
        return {
            'sr': w.getframerate(),
            'channels': w.getnchannels(),
            'sampwidth': w.getsampwidth(),
            'nframes': w.getnframes(),
            'duration': w.getnframes() / w.getframerate(),
        }


def load_wav_frames(path: str, target_sr: int = 44100) -> tuple[bytes, int, int]:
    """Загрузить аудиоданные wav, конвертировать в mono если нужно."""
    with wave.open(path, 'rb') as w:
        sr = w.getframerate()
        ch = w.getnchannels()
        sw = w.getsampwidth()
        frames = w.readframes(w.getnframes())

    # Конвертация в mono (усреднение каналов)
    if ch == 2 and sw == 2:
        samples = struct.unpack(f'{len(frames) // 2}h', frames)
        mono = [(samples[i] + samples[i + 1]) // 2 for i in range(0, len(samples), 2)]
        frames = struct.pack(f'{len(mono)}h', *mono)

    # Ресэмплинг если нужно
    if sr != target_sr:
        frames = resample_frames(frames, sr, target_sr, sw)
        sr = target_sr

    return frames, sr, sw


def is_excluded(filename: str) -> bool:
    """Проверить, относится ли файл к шаблонам дыхания/пауз."""
    name = os.path.basename(filename).lower()
    return any(pat in name for pat in EXCLUDE_PATTERNS)


def collect_candidates(source_dir: str, min_rms_db: float, min_duration: float) -> list[dict]:
    """Собрать список подходящих wav файлов."""
    candidates = []
    for root, _, files in os.walk(source_dir):
        for fname in sorted(files):
            if not fname.lower().endswith('.wav'):
                continue
            path = os.path.join(root, fname)
            if is_excluded(fname):
                continue
            try:
                info = load_wav_info(path)
                if info['duration'] < min_duration:
                    continue
                with wave.open(path, 'rb') as w:
                    frames = w.readframes(w.getnframes())
                rms = compute_rms_db(frames, info['sampwidth'])
                if rms < min_rms_db:
                    continue
                candidates.append({
                    'path': path,
                    'duration': info['duration'],
                    'rms': rms,
                    'sr': info['sr'],
                })
            except Exception as e:
                print(f"  [skip] {fname}: {e}", file=sys.stderr)

    # Сортировка по RMS (лучший сигнал вперёд)
    candidates.sort(key=lambda x: x['rms'], reverse=True)
    return candidates


def build_reference(
    source_dir: str,
    output_path: str,
    target_duration: float,
    min_rms_db: float,
    min_duration: float,
    target_sr: int,
    shuffle: bool,
    gap_ms: int,
):
    """Собрать и сохранить референсный файл."""
    print(f"Сканирование: {source_dir}")
    candidates = collect_candidates(source_dir, min_rms_db, min_duration)
    if not candidates:
        print("ОШИБКА: не найдено подходящих файлов!", file=sys.stderr)
        sys.exit(1)

    print(f"  Подходящих файлов: {len(candidates)}")

    if shuffle:
        random.shuffle(candidates)

    # Набираем нужную суммарную длительность
    selected = []
    total_dur = 0.0
    for c in candidates:
        selected.append(c)
        total_dur += c['duration']
        if total_dur >= target_duration:
            break

    if total_dur < 5.0:
        print(f"  ПРЕДУПРЕЖДЕНИЕ: суммарная длительность только {total_dur:.1f}с — мало для референса.")

    print(f"  Выбрано файлов: {len(selected)} ({total_dur:.1f}с)")

    # Silence gap между сэмплами
    gap_frames_count = int(target_sr * gap_ms / 1000)
    gap_bytes = bytes(gap_frames_count * 2)  # 16-bit silence

    # Конкатенация
    all_frames = []
    for c in selected:
        frames, sr, sw = load_wav_frames(c['path'], target_sr)
        all_frames.append(frames)
        all_frames.append(gap_bytes)

    combined = b''.join(all_frames)

    # Нормализация амплитуды до -3 dBFS
    if len(combined) > 0:
        samples = struct.unpack(f'{len(combined) // 2}h', combined)
        peak = max(abs(s) for s in samples)
        if peak > 0:
            target_peak = int(32767 * 10 ** (-3 / 20))
            gain = target_peak / peak
            gain = min(gain, 4.0)  # ограничение усиления
            samples = tuple(max(-32768, min(32767, int(s * gain))) for s in samples)
            combined = struct.pack(f'{len(samples)}h', *samples)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with wave.open(output_path, 'wb') as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(target_sr)
        out.writeframes(combined)

    final_dur = len(combined) / 2 / target_sr
    print(f"  Референс сохранён: {output_path} ({final_dur:.1f}с, {target_sr}Hz)")


def main():
    parser = argparse.ArgumentParser(
        description="Подготовка референсного аудио тембра для Seed-VC из папки с сэмплами.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--source-dir", "-s", required=True,
        help="Папка с исходными wav-сэмплами референсного голоса (напр. ./samples/teto)."
    )
    parser.add_argument(
        "--output", "-o", default="reference.wav",
        help="Путь к выходному референсному wav-файлу."
    )
    parser.add_argument(
        "--target-duration", type=float, default=25.0,
        help="Целевая длительность референса в секундах (Seed-VC берёт первые 25с)."
    )
    parser.add_argument(
        "--min-rms", type=float, default=-40.0,
        help="Минимальный RMS уровень в dBFS — фильтр тишины."
    )
    parser.add_argument(
        "--min-duration", type=float, default=0.5,
        help="Минимальная длительность одного сэмпла в секундах."
    )
    parser.add_argument(
        "--target-sr", type=int, default=44100,
        help="Целевая частота дискретизации выходного файла."
    )
    parser.add_argument(
        "--shuffle", action="store_true",
        help="Перемешать сэмплы случайно (вместо сортировки по RMS)."
    )
    parser.add_argument(
        "--gap-ms", type=int, default=50,
        help="Длина тишины между сэмплами в миллисекундах."
    )
    parser.add_argument(
        "--exclude", nargs="*", default=None,
        help="Дополнительные паттерны для исключения из имён файлов."
    )

    args = parser.parse_args()

    if args.exclude:
        EXCLUDE_PATTERNS.extend(args.exclude)

    if not os.path.isdir(args.source_dir):
        print(f"ОШИБКА: папка не найдена: {args.source_dir}", file=sys.stderr)
        sys.exit(1)

    build_reference(
        source_dir=args.source_dir,
        output_path=args.output,
        target_duration=args.target_duration,
        min_rms_db=args.min_rms,
        min_duration=args.min_duration,
        target_sr=args.target_sr,
        shuffle=args.shuffle,
        gap_ms=args.gap_ms,
    )


if __name__ == "__main__":
    main()

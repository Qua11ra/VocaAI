#!/usr/bin/env python3
"""
convert_single.py
Конвертация одного .wav файла через Seed-VC v2 (hubert-bsqvae).
Автоматически выбирает CUDA если доступна, иначе CPU.

Запуск:
  python convert_single.py \
      --source  path/to/awata_sample.wav \
      --reference  path/to/teto_reference.wav \
      --output  path/to/output.wav \
      [--diffusion-steps 30] \
      [--similarity-cfg-rate 0.7] \
      [--intelligibility-cfg-rate 0.7] \
      [--convert-style False] \
      [--top-p 0.9] \
      [--temperature 1.0] \
      [--repetition-penalty 1.0] \
      [--cfm-checkpoint None] \
      [--ar-checkpoint None]
"""

import argparse
import os
import sys
import time

import torch

# ──────────────────────────────────────────────────
# Определение устройства
# ──────────────────────────────────────────────────
def detect_device():
    if torch.cuda.is_available():
        dev = torch.device('cuda')
        name = torch.cuda.get_device_name(0)
        print(f'[DEVICE] CUDA обнаружен: {name}')
    elif torch.backends.mps.is_available():
        dev = torch.device('mps')
        print('[DEVICE] Apple MPS обнаружен')
    else:
        dev = torch.device('cpu')
        print('[DEVICE] CUDA не найдена — используется CPU')
    return dev


# ──────────────────────────────────────────────────
# Загрузка модели v2
# ──────────────────────────────────────────────────
def load_v2_model(args, device):
    """Загружает Seed-VC v2 (hubert-bsqvae)."""
    seed_vc_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'seed-vc')
    if not os.path.isdir(seed_vc_dir):
        print(f'[ERROR] Не найдена директория seed-vc: {seed_vc_dir}')
        sys.exit(1)

    orig_dir = os.getcwd()
    os.chdir(seed_vc_dir)
    if seed_vc_dir not in sys.path:
        sys.path.insert(0, seed_vc_dir)

    try:
        import yaml
        from hydra.utils import instantiate
        from omegaconf import DictConfig

        cfg_path = os.path.join('configs', 'v2', 'vc_wrapper.yaml')
        cfg = DictConfig(yaml.safe_load(open(cfg_path, 'r')))
        vc_wrapper = instantiate(cfg)
        vc_wrapper.load_checkpoints(
            ar_checkpoint_path=args.ar_checkpoint if args.ar_checkpoint else None,
            cfm_checkpoint_path=args.cfm_checkpoint if args.cfm_checkpoint else None,
        )
        dtype = torch.float16 if device.type in ('cuda', 'mps') else torch.float32
        vc_wrapper.to(device)
        vc_wrapper.eval()
        vc_wrapper.setup_ar_caches(
            max_batch_size=1, max_seq_len=4096, dtype=dtype, device=device
        )
        print('[INFO] Модель Seed-VC v2 загружена')
    finally:
        os.chdir(orig_dir)

    return vc_wrapper, dtype, seed_vc_dir


# ──────────────────────────────────────────────────
# Конвертация одного файла
# ──────────────────────────────────────────────────
def convert_one(vc_wrapper, source_path, reference_path, output_path, args, device, dtype, seed_vc_dir):
    orig_dir = os.getcwd()
    os.chdir(seed_vc_dir)
    try:
        import soundfile as sf

        print(f'[RUN] {os.path.basename(source_path)} → converting...')
        t0 = time.time()

        generator = vc_wrapper.convert_voice_with_streaming(
            source_audio_path=source_path,
            target_audio_path=reference_path,
            diffusion_steps=args.diffusion_steps,
            length_adjust=args.length_adjust,
            intelligebility_cfg_rate=args.intelligibility_cfg_rate,
            similarity_cfg_rate=args.similarity_cfg_rate,
            top_p=args.top_p,
            temperature=args.temperature,
            repetition_penalty=args.repetition_penalty,
            convert_style=args.convert_style,
            anonymization_only=False,
            device=device,
            dtype=dtype,
            stream_output=True,
        )

        full_audio = None
        for _, full_audio in generator:
            pass

        elapsed = time.time() - t0

        if full_audio is None:
            print('[ERROR] Конвертация не вернула аудио')
            return False

        save_sr, audio_data = full_audio
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        sf.write(output_path, audio_data, save_sr)
        print(f'[OK]   Сохранено: {output_path}  ({elapsed:.1f} сек)')
        return True
    finally:
        os.chdir(orig_dir)


# ──────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────
def str2bool(v):
    return str(v).lower() in ('true', '1', 'yes', 'y')


def main():
    parser = argparse.ArgumentParser(
        description='Seed-VC v2: конвертация одного файла',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # Обязательные
    parser.add_argument('--source', required=True,
                        help='Путь к исходному .wav (сэмпл войсбанка)')
    parser.add_argument('--reference', required=True,
                        help='Путь к референс .wav (голос цели, 15–25 сек)')
    parser.add_argument('--output', required=True,
                        help='Путь к выходному .wav')

    # Параметры Seed-VC v2
    parser.add_argument('--diffusion-steps', type=int, default=30,
                        help='Шаги диффузии (25–50 для качества, 4–10 для скорости) [default: 30]')
    parser.add_argument('--length-adjust', type=float, default=1.0,
                        help='Корректировка длины (<1 быстрее, >1 медленнее) [default: 1.0]')
    parser.add_argument('--intelligibility-cfg-rate', type=float, default=0.7,
                        help='CFG разборчивости контента [default: 0.7]')
    parser.add_argument('--similarity-cfg-rate', type=float, default=0.7,
                        help='CFG схожести с референсом [default: 0.7]')
    parser.add_argument('--convert-style', type=str2bool, default=False,
                        help='Конвертировать акцент/стиль через AR-модель [default: False]')
    parser.add_argument('--top-p', type=float, default=0.9,
                        help='Top-p для AR-сэмплирования [default: 0.9]')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Температура AR-сэмплирования [default: 1.0]')
    parser.add_argument('--repetition-penalty', type=float, default=1.0,
                        help='Штраф за повторения в AR [default: 1.0]')

    # Кастомные чекпоинты (опционально)
    parser.add_argument('--cfm-checkpoint', type=str, default=None,
                        help='Путь к CFM-чекпоинту (None = авто-загрузка с HuggingFace)')
    parser.add_argument('--ar-checkpoint', type=str, default=None,
                        help='Путь к AR-чекпоинту (None = авто-загрузка с HuggingFace)')

    args = parser.parse_args()

    # Валидация входных файлов
    if not os.path.isfile(args.source):
        print(f'[ERROR] Исходный файл не найден: {args.source}')
        return 1
    if not os.path.isfile(args.reference):
        print(f'[ERROR] Референс-файл не найден: {args.reference}')
        return 1

    device = detect_device()
    vc_wrapper, dtype, seed_vc_dir = load_v2_model(args, device)
    ok = convert_one(vc_wrapper, args.source, args.reference, args.output,
                     args, device, dtype, seed_vc_dir)
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())

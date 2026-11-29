#!/usr/bin/env python3
"""
convert_single.py
Конвертация одного .wav файла с поддержкой переключения моделей:
  - 'v2'     : Seed-VC v2 (hubert-bsqvae, 22.05 kHz, AR + CFM) [default]
  - 'v1-svc' : Seed-VC v1.0 Singing Voice Conversion (Whisper-base + F0, 44.1 kHz)
  - 'v1-vc'  : Seed-VC v1.0 Voice Conversion (Whisper-small, 22.05 kHz)
  - 'rvc'    : RVC (Retrieval-based VC) через обученный .pth чекпоинт

Автоматически выбирает CUDA если доступна, иначе CPU.

Примеры запуска:
  # Запуск через v2 (по умолчанию):
  python convert_single.py \\
      --source models/benchmark/data/Awata_Weak_CVC_Rus/a3n/a.wav \\
      --reference teto_reference.wav \\
      --output test_output/a_v2.wav

  # Запуск через v1-svc (44.1 kHz, чистое удержание ноты F0 и четкие русские буквы):
  python convert_single.py \\
      --source models/benchmark/data/Awata_Weak_CVC_Rus/a3n/a.wav \\
      --reference teto_reference.wav \\
      --output test_output/a_v1_svc.wav \\
      --model-version v1-svc \\
      --diffusion-steps 30

  # Запуск через RVC (обученный чекпоинт, --reference игнорируется):
  python convert_single.py \\
      --source models/benchmark/data/Awata_Weak_CVC_Rus/a3n/a.wav \\
      --reference teto_reference.wav \\
      --output test_output/a_rvc.wav \\
      --model-version rvc \\
      --rvc-model-path models/TETO_RVC/KasaneTeto.pth \\
      --rvc-index-path models/TETO_RVC/KasaneTeto.index
"""

import argparse
import os
import sys
import time

from vc_engine import VoiceConverter, detect_device


def str2bool(v):
    return str(v).lower() in ('true', '1', 'yes', 'y')


def main():
    parser = argparse.ArgumentParser(
        description='Seed-VC: конвертация одного аудиофайла с выбором модели',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    # Основные аргументы
    parser.add_argument('--source', required=True,
                        help='Путь к исходному .wav (сэмпл войсбанка)')
    parser.add_argument('--reference', required=True,
                        help='Путь к референс .wav (голос цели, 15–25 сек)')
    parser.add_argument('--output', required=True,
                        help='Путь к выходному .wav')

    # Выбор модели
    parser.add_argument('--model-version', type=str, default='v2',
                        choices=['v2', 'v1-svc', 'v1-vc', 'v2.0', 'svc', 'vc', 'rvc'],
                        help="Версия модели: 'v2' (hubert-bsqvae 22k), 'v1-svc' (Singing F0 44.1k), 'v1-vc' (Speech 22k), 'rvc' (обученный чекпоинт) [default: v2]")

    # Общие параметры генерации
    parser.add_argument('--diffusion-steps', type=int, default=30,
                        help='Шаги диффузии (25–50 для качества, 4–10 для скорости) [default: 30]')
    parser.add_argument('--length-adjust', type=float, default=1.0,
                        help='Корректировка длины (<1 быстрее, >1 медленнее) [default: 1.0]')
    parser.add_argument('--similarity-cfg-rate', type=float, default=0.7,
                        help='CFG схожести с референсом (в v1: inference-cfg-rate) [default: 0.7]')
    parser.add_argument('--inference-cfg-rate', type=float, default=None,
                        help='CFG для v1 (если указан, имеет приоритет над similarity-cfg-rate)')

    # Параметры специфичные для Seed-VC v2
    parser.add_argument('--intelligibility-cfg-rate', type=float, default=0.7,
                        help='[v2] CFG разборчивости контента [default: 0.7]')
    parser.add_argument('--convert-style', type=str2bool, default=False,
                        help='[v2] Конвертировать акцент/стиль через AR-модель [default: False]')
    parser.add_argument('--top-p', type=float, default=0.9,
                        help='[v2] Top-p для AR-сэмплирования [default: 0.9]')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='[v2] Температура AR-сэмплирования [default: 1.0]')
    parser.add_argument('--repetition-penalty', type=float, default=1.0,
                        help='[v2] Штраф за повторения в AR [default: 1.0]')
    parser.add_argument('--cfm-checkpoint', type=str, default=None,
                        help='[v2] Путь к кастомному CFM-чекпоинту')
    parser.add_argument('--ar-checkpoint', type=str, default=None,
                        help='[v2] Путь к кастомному AR-чекпоинту')

    # Параметры специфичные для Seed-VC v1
    parser.add_argument('--f0-condition', type=str2bool, default=None,
                        help='[v1] Принудительно включить/выключить F0 (по умолчанию True для v1-svc, False для v1-vc)')
    parser.add_argument('--auto-f0-adjust', type=str2bool, default=False,
                        help='[v1] Авто-подстройка F0 под референс [default: False]')
    parser.add_argument('--semi-tone-shift', type=int, default=0,
                        help='[v1] Сдвиг высоты тона в полутонах [default: 0]')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='[v1] Путь к кастомному чекпоинту DiT')
    parser.add_argument('--config', type=str, default=None,
                        help='[v1] Путь к кастомному YAML конфигу')
    parser.add_argument('--fp16', type=str2bool, default=True,
                        help='[v1] Использовать float16 при наличии GPU [default: True]')

    # Параметры специфичные для RVC
    parser.add_argument('--rvc-model-path', type=str, default=None,
                        help='[rvc] Путь к обученному .pth чекпоинту RVC (обязательно для --model-version rvc)')
    parser.add_argument('--rvc-index-path', type=str, default=None,
                        help='[rvc] Путь к .index FAISS-файлу (опционально, улучшает качество)')
    parser.add_argument('--hubert-path', type=str, default=None,
                        help='[rvc] Путь к hubert_base.pt (если не найден автоматически)')
    parser.add_argument('--f0-method', type=str, default='rmvpe',
                        choices=['rmvpe', 'harvest', 'pm', 'crepe'],
                        help='[rvc] Алгоритм pitch-трекинга [default: rmvpe]')
    parser.add_argument('--index-rate', type=float, default=0.75,
                        help='[rvc] Вес FAISS-поиска 0.0–1.0 [default: 0.75]')
    parser.add_argument('--filter-radius', type=int, default=3,
                        help='[rvc] Радиус медианного фильтра F0 [default: 3]')
    parser.add_argument('--resample-sr', type=int, default=0,
                        help='[rvc] Ресемплинг выходного аудио (0 = авто до 44100) [default: 0]')
    parser.add_argument('--rms-mix-rate', type=float, default=0.25,
                        help='[rvc] Смешение огибающей громкости [default: 0.25]')
    parser.add_argument('--protect', type=float, default=0.33,
                        help='[rvc] Защита глухих согласных и пауз [default: 0.33]')

    args = parser.parse_args()

    # Абсолютные пути
    args.source = os.path.abspath(args.source)
    args.reference = os.path.abspath(args.reference)
    args.output = os.path.abspath(args.output)
    if args.rvc_model_path:
        args.rvc_model_path = os.path.abspath(args.rvc_model_path)
    if args.rvc_index_path:
        args.rvc_index_path = os.path.abspath(args.rvc_index_path)
    if args.hubert_path:
        args.hubert_path = os.path.abspath(args.hubert_path)

    if not os.path.isfile(args.source):
        print(f"[ERROR] Исходный файл не найден: {args.source}")
        return 1
    if not os.path.isfile(args.reference):
        print(f"[ERROR] Референс-файл не найден: {args.reference}")
        return 1

    device = detect_device()
    converter = VoiceConverter(model_version=args.model_version, device=device, args=args)

    params = {
        # Seed-VC параметры
        'diffusion_steps': args.diffusion_steps,
        'length_adjust': args.length_adjust,
        'similarity_cfg_rate': args.similarity_cfg_rate,
        'inference_cfg_rate': args.inference_cfg_rate if args.inference_cfg_rate is not None else args.similarity_cfg_rate,
        'intelligibility_cfg_rate': args.intelligibility_cfg_rate,
        'convert_style': args.convert_style,
        'top_p': args.top_p,
        'temperature': args.temperature,
        'repetition_penalty': args.repetition_penalty,
        'auto_f0_adjust': args.auto_f0_adjust,
        'semi_tone_shift': args.semi_tone_shift,
        # RVC параметры
        'f0_method': args.f0_method,
        'index_rate': args.index_rate,
        'filter_radius': args.filter_radius,
        'resample_sr': args.resample_sr,
        'rms_mix_rate': args.rms_mix_rate,
        'protect': args.protect,
        'f0_up_key': args.semi_tone_shift,  # общий transpose
    }

    print(f"[RUN] Конвертация ({converter.model_version}): {os.path.basename(args.source)}...")
    t0 = time.time()
    ok, err = converter.convert_file(args.source, args.reference, args.output, params)
    elapsed = time.time() - t0

    if not ok:
        print(f"[ERROR] Ошибка конвертации: {err}")
        return 1

    print(f"[OK] Сохранено: {args.output} ({elapsed:.2f} сек)")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

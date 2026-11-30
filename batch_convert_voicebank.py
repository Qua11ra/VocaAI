#!/usr/bin/env python3
"""
batch_convert_voicebank.py
Пакетная конвертация всего войсбанка Awata_Weak_CVC_Rus в тембр целевого голоса
с возможностью выбора модели:
  - 'v2'     : Seed-VC v2 (hubert-bsqvae, 22.05 kHz) [default]
  - 'v1-svc' : Seed-VC v1.0 Singing Voice Conversion (Whisper-base + F0, 44.1 kHz)
  - 'v1-vc'  : Seed-VC v1.0 Voice Conversion (Whisper-small, 22.05 kHz)
  - 'rvc'    : RVC (Retrieval-based VC) через обученный .pth чекпоинт

Автоматически:
  - Определяет CUDA / CPU
  - Загружает выбранную модель ОДИН раз
  - Обходит все питч-папки (a3n, a3p, ..., c5s)
  - Конвертирует каждый .wav, сохраняя исходную структуру
  - Копирует oto.ini из оригинальных папок
  - Удаляет устаревшие .frq
  - Копирует/обновляет character.txt, character.yaml, prefix.map, изображения
  - Поддерживает resume (пропускает уже готовые файлы)
  - Пишет прогресс-бар и лог ошибок

Примеры запуска:
  # Запуск через RVC (рекомендуется, быстро, чёткие фонемы):
  python batch_convert_voicebank.py \\
      --voicebank models/benchmark/data/Awata_Weak_CVC_Rus \\
      --reference teto_reference.wav \\
      --output output/Teto_CVC_Rus_rvc \\
      --model-version rvc \\
      --rvc-model-path models/TETO_RVC/KasaneTeto.pth \\
      --rvc-index-path models/TETO_RVC/KasaneTeto.index \\
      --char-name "Kasane Teto CVC Rus (RVC)" \\
      --resume

  # Запуск через v1-svc (44.1 kHz, чистое удержание ноты F0 и четкие русские буквы):
  python batch_convert_voicebank.py \\
      --voicebank models/benchmark/data/Awata_Weak_CVC_Rus \\
      --reference teto_reference.wav \\
      --output output/Teto_CVC_Rus_v1 \\
      --model-version v1-svc \\
      --char-name "Kasane Teto CVC Rus (v1-svc)" \\
      --resume

  # Запуск через v2 (по умолчанию):
  python batch_convert_voicebank.py \\
      --voicebank models/benchmark/data/Awata_Weak_CVC_Rus \\
      --reference teto_reference.wav \\
      --output output/Teto_CVC_Rus_v2 \\
      --model-version v2 \\
      --char-name "Kasane Teto CVC Rus (v2)" \\
      --resume
"""

import argparse
import os
import sys
import shutil
import time

import torch
# Совместимость с PyTorch 2.6+ (где weights_only=True по умолчанию ломает fairseq/hubert)
_orig_torch_load = torch.load
def _compat_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_torch_load(*args, **kwargs)
torch.load = _compat_torch_load

try:
    import fairseq.data.dictionary
    if hasattr(torch.serialization, 'add_safe_globals'):
        torch.serialization.add_safe_globals([fairseq.data.dictionary.Dictionary])
except Exception:
    pass

from vc_engine import VoiceConverter, detect_device

BREATH_PATTERNS = ('_息', 'bre', 'abre', 'arebre')


def is_breath(name: str) -> bool:
    low = name.lower()
    return any(p in low for p in BREATH_PATTERNS)


def str2bool(v):
    return str(v).lower() in ('true', '1', 'yes', 'y')


def update_metadata(src_vb: str, dst_vb: str, char_name: str, model_version: str):
    """Копирует и обновляет character.txt, character.yaml, prefix.map, изображения."""
    # Изображения
    for img in ('image.bmp', 'full.png'):
        s = os.path.join(src_vb, img)
        if os.path.isfile(s):
            shutil.copy2(s, os.path.join(dst_vb, img))
            print(f"[META] Скопировано: {img}")

    # prefix.map
    pmap = os.path.join(src_vb, 'prefix.map')
    if os.path.isfile(pmap):
        shutil.copy2(pmap, os.path.join(dst_vb, 'prefix.map'))
        print("[META] Скопировано: prefix.map")

    # character.txt
    char_txt = os.path.join(src_vb, 'character.txt')
    if os.path.isfile(char_txt):
        with open(char_txt, 'r', encoding='utf-8-sig') as f:
            lines = f.readlines()
        new_lines = []
        for line in lines:
            if line.lower().startswith('name='):
                new_lines.append(f'name={char_name}\r\n')
            elif line.lower().startswith('voice='):
                new_lines.append(f'Voice: AI converted by Seed-VC ({model_version})\r\n')
            else:
                new_lines.append(line)
        with open(os.path.join(dst_vb, 'character.txt'), 'w', encoding='utf-8') as f:
            f.writelines(new_lines)
        print("[META] Обновлено: character.txt")

    # character.yaml
    char_yaml = os.path.join(src_vb, 'character.yaml')
    if os.path.isfile(char_yaml):
        shutil.copy2(char_yaml, os.path.join(dst_vb, 'character.yaml'))
        print("[META] Скопировано: character.yaml (subbanks сохранены)")

    # Readme
    for rm in ('readme.txt', 'readme_ru.txt'):
        s = os.path.join(src_vb, rm)
        if os.path.isfile(s):
            shutil.copy2(s, os.path.join(dst_vb, rm))

    # $read
    read_src = os.path.join(src_vb, '$read')
    read_dst = os.path.join(dst_vb, '$read')
    if os.path.isdir(read_src):
        shutil.copytree(read_src, read_dst, dirs_exist_ok=True)


def progress_bar(done, total, width=40, elapsed=0.0):
    frac = done / total if total > 0 else 0
    filled = int(frac * width)
    bar = '█' * filled + '░' * (width - filled)
    eta = ''
    if done > 0 and elapsed > 0:
        per_file = elapsed / done
        remaining = (total - done) * per_file
        h, m = divmod(int(remaining), 3600)
        m, s = divmod(m, 60)
        eta = f"  ETA {h:02d}:{m:02d}:{s:02d}"
    pct = frac * 100
    print(f"\r  [{bar}] {done}/{total} ({pct:.1f}%){eta}", end='', flush=True)


def run_batch(args):
    src_vb = os.path.abspath(args.voicebank)
    dst_vb = os.path.abspath(args.output)
    reference = os.path.abspath(args.reference)
    if args.rvc_model_path:
        args.rvc_model_path = os.path.abspath(args.rvc_model_path)
    if args.rvc_index_path:
        args.rvc_index_path = os.path.abspath(args.rvc_index_path)
    if args.hubert_path:
        args.hubert_path = os.path.abspath(args.hubert_path)

    if not os.path.isdir(src_vb):
        print(f"[ERROR] Войсбанк не найден: {src_vb}")
        return 1
    if not os.path.isfile(reference):
        print(f"[ERROR] Референс-файл не найден: {reference}")
        return 1

    os.makedirs(dst_vb, exist_ok=True)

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
        'f0_up_key': args.semi_tone_shift,
    }

    # Поиск файлов для конвертации
    tasks = []
    pitch_folders = sorted([
        d for d in os.listdir(src_vb)
        if os.path.isdir(os.path.join(src_vb, d)) and d != '$read'
    ])

    print(f"\n[SCAN] Обнаружены питч-папки: {pitch_folders}")

    for folder in pitch_folders:
        src_folder = os.path.join(src_vb, folder)
        dst_folder = os.path.join(dst_vb, folder)
        os.makedirs(dst_folder, exist_ok=True)

        # Копируем oto.ini
        oto = os.path.join(src_folder, 'oto.ini')
        if os.path.isfile(oto):
            shutil.copy2(oto, os.path.join(dst_folder, 'oto.ini'))

        for fname in os.listdir(src_folder):
            if not fname.lower().endswith('.wav'):
                continue
            # Файлы дыхания
            if not args.convert_breath and is_breath(fname):
                shutil.copy2(os.path.join(src_folder, fname), os.path.join(dst_folder, fname))
                continue
            tasks.append((
                os.path.join(src_folder, fname),
                os.path.join(dst_folder, fname),
                folder,
            ))

    total = len(tasks)
    print(f"[SCAN] Файлов для конвертации: {total}")
    print(f"[MODEL] Выбрана модель: {converter.model_version}")
    print(f"[OUT]   Выходная папка: {dst_vb}\n")

    log_path = os.path.join(dst_vb, 'conversion_errors.log')
    errors = []
    done = 0
    skipped = 0
    t_start = time.time()

    for src_wav, dst_wav, folder in tasks:
        if args.resume and os.path.isfile(dst_wav):
            skipped += 1
            done += 1
            continue

        fname = os.path.basename(src_wav)
        ok, err = converter.convert_file(src_wav, reference, dst_wav, params)
        done += 1

        if not ok:
            errors.append(f"{folder}/{fname}: {err}")
            print(f"\n[FAIL] {folder}/{fname}")
        else:
            # Удаляем старый .frq если остался
            frq_path = dst_wav.replace('.wav', '_wav.frq')
            if os.path.isfile(frq_path):
                os.remove(frq_path)

        elapsed = time.time() - t_start
        progress_bar(done, total, elapsed=elapsed)

    print()

    # Удаляем все оставшиеся .frq в dst_vb
    for root, _, files in os.walk(dst_vb):
        for f in files:
            if f.endswith('_wav.frq'):
                os.remove(os.path.join(root, f))

    # Обновление метаданных
    print("\n[META] Обновление метаданных войсбанка...")
    update_metadata(src_vb, dst_vb, args.char_name, converter.model_version)

    elapsed_total = time.time() - t_start
    h, m = divmod(int(elapsed_total), 3600)
    m, s = divmod(m, 60)
    success = done - len(errors) - skipped

    print(f"\n{'─'*60}")
    print(f"[DONE] Завершено за {h:02d}:{m:02d}:{s:02d}")
    print(f"       Модель:   {converter.model_version}")
    print(f"       Успешно:  {success}")
    print(f"       Пропущено (resume): {skipped}")
    print(f"       Ошибок:   {len(errors)}")
    print(f"       Результат: {dst_vb}")

    if errors:
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(errors))
        print(f"[WARN] Лог ошибок сохранен: {log_path}")

    print("\n[NEXT] Откройте войсбанк в OpenUtau — кэш .frq сгенерируется автоматически.")
    return 0 if not errors else 2


def main():
    parser = argparse.ArgumentParser(
        description='Seed-VC: пакетная конвертация войсбанка с выбором модели',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    # Обязательные пути
    parser.add_argument('--voicebank', required=True,
                        help='Путь к исходному войсбанку (напр. models/benchmark/data/Awata_Weak_CVC_Rus)')
    parser.add_argument('--reference', required=True,
                        help='Путь к референс .wav (голос цели, 15–25 сек)')
    parser.add_argument('--output', required=True,
                        help='Путь к выходной папке нового войсбанка (напр. output/Teto_CVC_Rus)')

    # Выбор модели
    parser.add_argument('--model-version', type=str, default='v2',
                        choices=['v2', 'v1-svc', 'v1-vc', 'v2.0', 'svc', 'vc', 'rvc'],
                        help="Версия модели: 'v2' (hubert-bsqvae 22k), 'v1-svc' (Singing F0 44.1k), 'v1-vc' (Speech 22k), 'rvc' (обученный чекпоинт) [default: v2]")

    # Метаданные
    parser.add_argument('--char-name', type=str, default='Converted CVC Rus',
                        help='Имя персонажа для character.txt [default: "Converted CVC Rus"]')

    # Общие параметры генерации
    parser.add_argument('--diffusion-steps', type=int, default=30,
                        help='Шаги диффузии (25–50 для качества, 4–10 для скорости) [default: 30]')
    parser.add_argument('--length-adjust', type=float, default=1.0,
                        help='Корректировка длины [default: 1.0]')
    parser.add_argument('--similarity-cfg-rate', type=float, default=0.7,
                        help='CFG схожести с референсом (в v1: inference-cfg-rate) [default: 0.7]')
    parser.add_argument('--inference-cfg-rate', type=float, default=None,
                        help='CFG для v1 (если указан, имеет приоритет над similarity-cfg-rate)')

    # Параметры специфичные для Seed-VC v2
    parser.add_argument('--intelligibility-cfg-rate', type=float, default=0.7,
                        help='[v2] CFG разборчивости контента [default: 0.7]')
    parser.add_argument('--convert-style', type=str2bool, default=False,
                        help='[v2] AR акцент/стиль конвертация [default: False]')
    parser.add_argument('--top-p', type=float, default=0.9,
                        help='[v2] Top-p AR-сэмплирования [default: 0.9]')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='[v2] Температура AR [default: 1.0]')
    parser.add_argument('--repetition-penalty', type=float, default=1.0,
                        help='[v2] Штраф повторений AR [default: 1.0]')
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

    # Поведение батча
    parser.add_argument('--resume', action='store_true',
                        help='Пропускать уже готовые файлы')
    parser.add_argument('--convert-breath', action='store_true',
                        help='Конвертировать файлы дыхания; иначе копируются как есть')

    args = parser.parse_args()
    return run_batch(args)


if __name__ == '__main__':
    raise SystemExit(main())

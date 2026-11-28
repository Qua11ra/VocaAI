#!/usr/bin/env python3
"""
batch_convert_voicebank.py
Пакетная конвертация всего войсбанка Awata_Weak_CVC_Rus в тембр целевого голоса
через Seed-VC v2 (hubert-bsqvae).

Автоматически:
  - Определяет CUDA / CPU
  - Обходит все питч-папки (a3n, a3p, ..., c5s)
  - Конвертирует каждый .wav, сохраняет в выходную папку с той же структурой
  - Копирует oto.ini из оригинальных папок
  - Удаляет устаревшие .frq
  - Копирует/обновляет character.txt, character.yaml, prefix.map, изображения
  - Поддерживает resume (пропускает уже готовые файлы)
  - Пишет лог ошибок

Запуск:
  python batch_convert_voicebank.py \
      --voicebank  models/benchmark/data/Awata_Weak_CVC_Rus \
      --reference  teto_reference.wav \
      --output     output/Teto_CVC_Rus \
      --char-name  "Kasane Teto CVC Rus" \
      [--diffusion-steps 30] \
      [--similarity-cfg-rate 0.7] \
      [--intelligibility-cfg-rate 0.7] \
      [--convert-style False] \
      [--top-p 0.9] \
      [--temperature 1.0] \
      [--repetition-penalty 1.0] \
      [--cfm-checkpoint None] \
      [--ar-checkpoint None] \
      [--resume] \
      [--convert-breath]
"""

import argparse
import os
import sys
import shutil
import time
import traceback

import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
SEED_VC_DIR = os.path.join(THIS_DIR, 'models', 'seed-vc')

# ──────────────────────────────────────────────────
# Утилиты
# ──────────────────────────────────────────────────

BREATH_PATTERNS = ('_息', 'bre', 'abre', 'arebre')


def is_breath(name: str) -> bool:
    low = name.lower()
    return any(p in low for p in BREATH_PATTERNS)


def detect_device() -> torch.device:
    if torch.cuda.is_available():
        dev = torch.device('cuda')
        print(f'[DEVICE] CUDA обнаружен: {torch.cuda.get_device_name(0)}')
    elif torch.backends.mps.is_available():
        dev = torch.device('mps')
        print('[DEVICE] Apple MPS обнаружен')
    else:
        dev = torch.device('cpu')
        print('[DEVICE] CUDA не найдена — используется CPU (медленно!)')
    return dev


def str2bool(v):
    return str(v).lower() in ('true', '1', 'yes', 'y')


# ──────────────────────────────────────────────────
# Загрузка модели v2
# ──────────────────────────────────────────────────

def load_v2_model(args, device):
    if not os.path.isdir(SEED_VC_DIR):
        print(f'[ERROR] Не найдена директория seed-vc: {SEED_VC_DIR}')
        sys.exit(1)

    orig_dir = os.getcwd()
    os.chdir(SEED_VC_DIR)
    if SEED_VC_DIR not in sys.path:
        sys.path.insert(0, SEED_VC_DIR)

    print('[INFO] Загрузка Seed-VC v2 (hubert-bsqvae)...')
    try:
        import yaml
        from hydra.utils import instantiate
        from omegaconf import DictConfig

        cfg = DictConfig(yaml.safe_load(open('configs/v2/vc_wrapper.yaml', 'r')))
        vc_wrapper = instantiate(cfg)
        vc_wrapper.load_checkpoints(
            ar_checkpoint_path=args.ar_checkpoint if args.ar_checkpoint else None,
            cfm_checkpoint_path=args.cfm_checkpoint if args.cfm_checkpoint else None,
        )
        dtype = torch.float16 if device.type in ('cuda', 'mps') else torch.float32
        vc_wrapper.to(device)
        vc_wrapper.eval()
        vc_wrapper.setup_ar_caches(max_batch_size=1, max_seq_len=4096, dtype=dtype, device=device)
        print('[INFO] Модель загружена успешно')
    finally:
        os.chdir(orig_dir)

    return vc_wrapper, dtype


# ──────────────────────────────────────────────────
# Конвертация одного файла
# ──────────────────────────────────────────────────

def convert_one(vc_wrapper, source_path, reference_path, output_path, args, device, dtype):
    orig_dir = os.getcwd()
    os.chdir(SEED_VC_DIR)
    try:
        import soundfile as sf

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

        if full_audio is None:
            return False, 'No audio returned'

        save_sr, audio_data = full_audio
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        sf.write(output_path, audio_data, save_sr)
        return True, None
    except Exception as e:
        return False, traceback.format_exc()
    finally:
        os.chdir(orig_dir)


# ──────────────────────────────────────────────────
# Обновление метаданных
# ──────────────────────────────────────────────────

def update_metadata(src_vb: str, dst_vb: str, char_name: str):
    """Копирует и обновляет character.txt, character.yaml, prefix.map, изображения."""
    # Копируем изображения без изменений
    for img in ('image.bmp', 'full.png'):
        s = os.path.join(src_vb, img)
        if os.path.isfile(s):
            shutil.copy2(s, os.path.join(dst_vb, img))
            print(f'[META] Скопировано: {img}')

    # prefix.map — без изменений
    pmap = os.path.join(src_vb, 'prefix.map')
    if os.path.isfile(pmap):
        shutil.copy2(pmap, os.path.join(dst_vb, 'prefix.map'))
        print('[META] Скопировано: prefix.map')

    # character.txt — обновляем имя, сохраняем остальное
    char_txt = os.path.join(src_vb, 'character.txt')
    if os.path.isfile(char_txt):
        with open(char_txt, 'r', encoding='utf-8-sig') as f:
            lines = f.readlines()
        new_lines = []
        for line in lines:
            if line.lower().startswith('name='):
                new_lines.append(f'name={char_name}\r\n')
            elif line.lower().startswith('voice='):
                new_lines.append(f'Voice: AI converted by Seed-VC v2\r\n')
            else:
                new_lines.append(line)
        with open(os.path.join(dst_vb, 'character.txt'), 'w', encoding='utf-8') as f:
            f.writelines(new_lines)
        print('[META] Обновлено: character.txt')

    # character.yaml — subbanks и portrait остаются теми же
    char_yaml = os.path.join(src_vb, 'character.yaml')
    if os.path.isfile(char_yaml):
        shutil.copy2(char_yaml, os.path.join(dst_vb, 'character.yaml'))
        print('[META] Скопировано: character.yaml (subbanks сохранены)')

    # readme
    for rm in ('readme.txt', 'readme_ru.txt'):
        s = os.path.join(src_vb, rm)
        if os.path.isfile(s):
            shutil.copy2(s, os.path.join(dst_vb, rm))

    # $read (инфо-папка)
    read_src = os.path.join(src_vb, '$read')
    read_dst = os.path.join(dst_vb, '$read')
    if os.path.isdir(read_src):
        shutil.copytree(read_src, read_dst, dirs_exist_ok=True)


# ──────────────────────────────────────────────────
# Прогресс-бар
# ──────────────────────────────────────────────────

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
        eta = f'  ETA {h:02d}:{m:02d}:{s:02d}'
    pct = frac * 100
    print(f'\r  [{bar}] {done}/{total} ({pct:.1f}%){eta}', end='', flush=True)


# ──────────────────────────────────────────────────
# Главная функция батча
# ──────────────────────────────────────────────────

def run_batch(args):
    src_vb = os.path.abspath(args.voicebank)
    dst_vb = os.path.abspath(args.output)
    reference = os.path.abspath(args.reference)

    # Проверки
    if not os.path.isdir(src_vb):
        print(f'[ERROR] Войсбанк не найден: {src_vb}')
        return 1
    if not os.path.isfile(reference):
        print(f'[ERROR] Референс-файл не найден: {reference}')
        return 1

    os.makedirs(dst_vb, exist_ok=True)

    # Инициализация устройства и модели
    device = detect_device()
    vc_wrapper, dtype = load_v2_model(args, device)

    # Собираем все .wav задания
    tasks = []  # (src_wav, dst_wav, folder_name)
    pitch_folders = sorted([
        d for d in os.listdir(src_vb)
        if os.path.isdir(os.path.join(src_vb, d)) and d != '$read'
    ])

    print(f'\n[SCAN] Питч-папки: {pitch_folders}')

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
            # Пропускаем файлы дыхания если не нужно конвертировать
            if not args.convert_breath and is_breath(fname):
                # Копируем оригинал
                shutil.copy2(os.path.join(src_folder, fname),
                             os.path.join(dst_folder, fname))
                continue
            tasks.append((
                os.path.join(src_folder, fname),
                os.path.join(dst_folder, fname),
                folder,
            ))

    total = len(tasks)
    print(f'[SCAN] Файлов для конвертации: {total}')
    print(f'[OUT]  Выходная папка: {dst_vb}\n')

    # Лог ошибок
    log_path = os.path.join(dst_vb, 'conversion_errors.log')
    errors = []
    done = 0
    skipped = 0
    t_start = time.time()

    for src_wav, dst_wav, folder in tasks:
        # Resume: пропустить если уже есть
        if args.resume and os.path.isfile(dst_wav):
            skipped += 1
            done += 1
            continue

        fname = os.path.basename(src_wav)
        ok, err = convert_one(vc_wrapper, src_wav, reference, dst_wav,
                              args, device, dtype)
        done += 1

        if not ok:
            errors.append(f'{folder}/{fname}: {err}')
            print(f'\n[FAIL] {folder}/{fname}')
        else:
            # Удаляем .frq (устарел после замены аудио)
            frq_path = dst_wav.replace('.wav', '_wav.frq')
            if os.path.isfile(frq_path):
                os.remove(frq_path)

        elapsed = time.time() - t_start
        progress_bar(done, total, elapsed=elapsed)

    print()  # newline после progress bar

    # Удаляем все .frq в dst_vb на всякий случай
    for root, _, files in os.walk(dst_vb):
        for f in files:
            if f.endswith('_wav.frq'):
                os.remove(os.path.join(root, f))

    # Обновляем метаданные
    print('\n[META] Обновление метаданных...')
    update_metadata(src_vb, dst_vb, args.char_name)

    # Итог
    elapsed_total = time.time() - t_start
    h, m = divmod(int(elapsed_total), 3600)
    m, s = divmod(m, 60)
    success = done - len(errors) - skipped
    print(f'\n{"─"*60}')
    print(f'[DONE] Завершено за {h:02d}:{m:02d}:{s:02d}')
    print(f'       Успешно:  {success}')
    print(f'       Пропущено (resume): {skipped}')
    print(f'       Ошибок:  {len(errors)}')
    print(f'       Результат: {dst_vb}')

    if errors:
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(errors))
        print(f'[WARN] Лог ошибок: {log_path}')

    print('\n[NEXT] Откройте войсбанк в OpenUtau — .frq сгенерируются автоматически.')
    return 0 if not errors else 2


# ──────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Seed-VC v2: пакетная конвертация войсбанка',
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

    # Метаданные
    parser.add_argument('--char-name', type=str, default='Converted CVC Rus',
                        help='Имя персонажа для character.txt [default: "Converted CVC Rus"]')

    # Параметры Seed-VC v2
    parser.add_argument('--diffusion-steps', type=int, default=30,
                        help='Шаги диффузии (25–50 качество, 4–10 скорость) [default: 30]')
    parser.add_argument('--length-adjust', type=float, default=1.0,
                        help='Корректировка длины [default: 1.0]')
    parser.add_argument('--intelligibility-cfg-rate', type=float, default=0.7,
                        help='CFG разборчивости [default: 0.7]')
    parser.add_argument('--similarity-cfg-rate', type=float, default=0.7,
                        help='CFG схожести с референсом [default: 0.7]')
    parser.add_argument('--convert-style', type=str2bool, default=False,
                        help='AR акцент/стиль конвертация [default: False]')
    parser.add_argument('--top-p', type=float, default=0.9,
                        help='Top-p AR-сэмплирования [default: 0.9]')
    parser.add_argument('--temperature', type=float, default=1.0,
                        help='Температура AR [default: 1.0]')
    parser.add_argument('--repetition-penalty', type=float, default=1.0,
                        help='Штраф повторений AR [default: 1.0]')

    # Кастомные чекпоинты
    parser.add_argument('--cfm-checkpoint', type=str, default=None,
                        help='Путь к CFM-чекпоинту (None = авто-загрузка с HF)')
    parser.add_argument('--ar-checkpoint', type=str, default=None,
                        help='Путь к AR-чекпоинту (None = авто-загрузка с HF)')

    # Поведение батча
    parser.add_argument('--resume', action='store_true',
                        help='Пропускать уже конвертированные файлы (resume после прерывания)')
    parser.add_argument('--convert-breath', action='store_true',
                        help='Конвертировать файлы дыхания (_息, bre*); иначе копируются как есть')

    args = parser.parse_args()
    return run_batch(args)


if __name__ == '__main__':
    raise SystemExit(main())

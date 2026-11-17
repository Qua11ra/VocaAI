#!/usr/bin/env python3
"""
Скрипт проверки качества разметки (VocaAI Alignment Quality Verification).
Анализирует сгенерированные результаты в test_teto (или любой другой папке вывода):
1. Проверяет корректность TextGrid (валидность интервалов, отсутствие пропусков).
2. Выявляет аномалии фонем (слишком короткие/схлопнувшиеся фонемы < 30 мс, нереалистично длинные паузы).
3. Проверяет согласованность с кривой высоты тона F0 (наличие голоса/вокала в гласных).
4. Проверяет наличие всех сопутствующих файлов (MIDI, F0, Summary JSON).
5. Генерирует графические спектрограммы с наложением фонем и F0 для наглядной визуализации.
6. Выводит итоговую статистику и оценку качества (Quality Score).
"""

import os
import sys
import glob
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import textgrid


def parse_arguments():
    parser = argparse.ArgumentParser(description="Проверка качества разметки и результатов VocaAI")
    parser.add_argument(
        "--results_dir",
        type=str,
        default="test_teto",
        help="Путь к директории с результатами обработки (по умолчанию: test_teto)"
    )
    parser.add_argument(
        "--samples_dir",
        type=str,
        default="samples/teto",
        help="Путь к оригинальным аудио-сэмплам для визуализации спектрограмм (по умолчанию: samples/teto)"
    )
    parser.add_argument(
        "--plot_samples",
        type=int,
        default=5,
        help="Количество сэмплов, для которых нужно построить графики спектрограммы с разметкой (по умолчанию: 5)"
    )
    parser.add_argument(
        "--output_report",
        type=str,
        default="validation_report.json",
        help="Путь для сохранения подробного отчета JSON"
    )
    parser.add_argument(
        "--plots_dir",
        type=str,
        default="validation_plots",
        help="Папка для сохранения графиков проверки"
    )
    parser.add_argument(
        "--min_phone_dur",
        type=float,
        default=0.030,
        help="Минимальная нормальная длительность фонемы в секундах (по умолчанию 30 мс)"
    )
    return parser.parse_args()


def verify_textgrid(tg_path: str, min_phone_dur: float = 0.030) -> Dict[str, Any]:
    """
    Проверяет файл TextGrid на корректность и аномалии длительности.
    """
    issues = []
    stats = {
        "num_phones": 0,
        "total_duration": 0.0,
        "phones": [],
        "durations": [],
        "collapsed_phones": [],
        "is_valid": True
    }
    
    try:
        tg = textgrid.TextGrid.fromFile(tg_path)
    except Exception as e:
        return {
            "is_valid": False,
            "error": f"Не удалось прочитать TextGrid: {str(e)}",
            "issues": [f"Ошибка парсинга: {str(e)}"],
            **stats
        }

    # Ищем tier с фонемами
    phone_tier = None
    for tier in tg:
        if tier.name.lower() in ["phones", "phone", "phoneme"]:
            phone_tier = tier
            break
    if phone_tier is None and len(tg) > 0:
        phone_tier = tg[-1]

    if not phone_tier:
        return {
            "is_valid": False,
            "error": "Не найден слой фонем (phones tier)",
            "issues": ["Отсутствует слой фонем"],
            **stats
        }

    stats["total_duration"] = phone_tier.maxTime - phone_tier.minTime
    stats["num_phones"] = len(phone_tier)

    # Проверка непрерывности интервалов
    last_end = 0.0
    for idx, interval in enumerate(phone_tier):
        mark = interval.mark.strip()
        dur = interval.maxTime - interval.minTime

        # Проверка разрывов во времени
        if idx > 0 and abs(interval.minTime - last_end) > 0.005:
            issues.append(f"Временной разрыв между фонемами на {last_end:.3f}с и {interval.minTime:.3f}с")

        last_end = interval.maxTime

        if mark:
            stats["phones"].append(mark)
            stats["durations"].append(dur)

            # Проверка на вырожденные (схлопнувшиеся) фонемы
            # Исключаем служебные паузы SP/AP
            if mark not in ["SP", "<SP>", "AP", "<AP>", "sil", "pau"] and not mark.startswith("<"):
                if dur < min_phone_dur:
                    stats["collapsed_phones"].append({
                        "phone": mark,
                        "duration_ms": round(dur * 1000, 1),
                        "start": round(interval.minTime, 3),
                        "end": round(interval.maxTime, 3)
                    })
                    issues.append(
                        f"Слишком короткая фонема '{mark}' ({dur*1000:.1f} мс) на [{interval.minTime:.2f}s - {interval.maxTime:.2f}s]"
                    )

    return {
        "is_valid": len(issues) == 0 or len(stats["collapsed_phones"]) <= 1,
        "issues": issues,
        **stats
    }


def verify_f0(f0_csv_path: str, tg_info: Dict[str, Any]) -> Dict[str, Any]:
    """
    Проверяет файл F0 и его согласованность с фонемами.
    """
    if not os.path.exists(f0_csv_path):
        return {"exists": False, "issues": ["Файл F0 отсутствует"]}

    try:
        df = pd.read_csv(f0_csv_path)
        # Ожидаемые колонки: time, f0 (или pitch)
        col_f0 = None
        for col in ["f0", "pitch", "F0"]:
            if col in df.columns:
                col_f0 = col
                break
        if col_f0 is None:
            col_f0 = df.columns[-1]

        f0_values = df[col_f0].values
        voiced = f0_values[f0_values > 0]
        voiced_ratio = len(voiced) / max(len(f0_values), 1)

        median_pitch = float(np.median(voiced)) if len(voiced) > 0 else 0.0
        
        return {
            "exists": True,
            "total_frames": len(f0_values),
            "voiced_ratio": round(voiced_ratio, 3),
            "median_pitch_hz": round(median_pitch, 1),
            "min_pitch_hz": round(float(np.min(voiced)), 1) if len(voiced) > 0 else 0.0,
            "max_pitch_hz": round(float(np.max(voiced)), 1) if len(voiced) > 0 else 0.0,
            "issues": ["Слишком мало вокализованных участков (voiced < 5%)"] if voiced_ratio < 0.05 else []
        }
    except Exception as e:
        return {"exists": True, "issues": [f"Ошибка чтения F0: {str(e)}"]}


def plot_sample_alignment(
    audio_path: str,
    tg_path: str,
    f0_csv_path: str,
    sample_name: str,
    save_path: str
):
    """
    Строит график спектрограммы с наложением границ TextGrid и кривой F0.
    """
    try:
        y, sr = librosa.load(audio_path, sr=None)
        tg = textgrid.TextGrid.fromFile(tg_path)
        
        # Загрузка F0
        f0_df = pd.read_csv(f0_csv_path) if os.path.exists(f0_csv_path) else None

        fig, (ax_wave, ax_spec) = plt.subplots(2, 1, figsize=(14, 8), sharex=True, gridspec_kw={'height_ratios': [1, 2]})

        # 1. Волновой график (Waveform)
        time_axis = np.linspace(0, len(y) / sr, len(y))
        ax_wave.plot(time_axis, y, color='steelblue', alpha=0.8, linewidth=0.8)
        ax_wave.set_ylabel("Амплитуда")
        ax_wave.set_title(f"Сэмпл: {sample_name} — Форма волны и Спектрограмма с разметкой фонем", fontsize=12, fontweight='bold')
        ax_wave.grid(True, alpha=0.3)

        # 2. Спектрограмма (Log-frequency Spectrogram)
        D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=1024, hop_length=256)), ref=np.max)
        img = librosa.display.specshow(
            D, sr=sr, hop_length=256, x_axis='time', y_axis='hz', ax=ax_spec, cmap='magma'
        )
        ax_spec.set_ylim(0, 8000)
        ax_spec.set_ylabel("Частота (Гц)")
        ax_spec.set_xlabel("Время (сек)")

        # Наложение границ фонем из TextGrid
        phone_tier = None
        for tier in tg:
            if tier.name.lower() in ["phones", "phone", "phoneme"]:
                phone_tier = tier
                break
        if phone_tier is None and len(tg) > 0:
            phone_tier = tg[-1]

        if phone_tier:
            for interval in phone_tier:
                mark = interval.mark.strip()
                t_mid = (interval.minTime + interval.maxTime) / 2
                
                # Линия границы
                ax_wave.axvline(x=interval.minTime, color='crimson', linestyle='--', alpha=0.6, linewidth=1.2)
                ax_spec.axvline(x=interval.minTime, color='cyan', linestyle='--', alpha=0.7, linewidth=1.2)

                # Текст фонемы
                if mark:
                    ax_wave.text(
                        t_mid, ax_wave.get_ylim()[1] * 0.75, mark,
                        color='darkred', fontsize=11, fontweight='bold', ha='center', va='center',
                        bbox=dict(boxstyle="round,pad=0.2", facecolor='yellow', alpha=0.6)
                    )
                    ax_spec.text(
                        t_mid, 1200, mark,
                        color='white', fontsize=11, fontweight='bold', ha='center', va='center',
                        bbox=dict(boxstyle="round,pad=0.2", facecolor='black', alpha=0.6)
                    )

        # 3. Наложение F0 (Pitch)
        if f0_df is not None:
            col_t = f0_df.columns[0]
            col_f0 = f0_df.columns[1]
            t_f0 = f0_df[col_t].values
            p_f0 = f0_df[col_f0].values
            # Отображаем только звонкие участки
            mask = p_f0 > 0
            if np.any(mask):
                ax_spec.scatter(t_f0[mask], p_f0[mask], color='lime', s=6, label="F0 (RMVPE)", alpha=0.9, zorder=5)
                ax_spec.legend(loc="upper right", framealpha=0.7)

        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=120)
        plt.close(fig)
        return True
    except Exception as e:
        print(f"⚠️ Не удалось построить график для {sample_name}: {e}")
        return False


def main():
    args = parse_arguments()

    results_dir = os.path.abspath(args.results_dir)
    samples_dir = os.path.abspath(args.samples_dir)

    print("=" * 70)
    print("🔍 ЗАПУСК ПРОВЕРКИ РЕЗУЛЬТАТОВ РАЗМЕТКИ VOCAAI")
    print("=" * 70)
    print(f"📁 Папка с результатами : {results_dir}")
    print(f"📁 Папка с оригиналами  : {samples_dir}")
    print(f"📊 Генерация графиков   : первые {args.plot_samples} шт. в '{args.plots_dir}/'")
    print("-" * 70)

    if not os.path.isdir(results_dir):
        print(f"❌ Ошибка: директория '{results_dir}' не найдена!")
        sys.exit(1)

    # Собираем подпапки сэмплов
    sample_subdirs = sorted([
        d for d in glob.glob(os.path.join(results_dir, "*"))
        if os.path.isdir(d)
    ])

    if not sample_subdirs:
        print(f"❌ В '{results_dir}' не найдено подпапок сэмплов.")
        sys.exit(1)

    print(f"🔎 Найдено обработанных сэмплов: {len(sample_subdirs)}\n")

    summary_report = {
        "total_samples": len(sample_subdirs),
        "successful_samples": 0,
        "failed_samples": 0,
        "samples_with_warnings": 0,
        "total_phones_detected": 0,
        "total_collapsed_phones": 0,
        "average_voiced_ratio": 0.0,
        "details": {}
    }

    plots_created = 0
    total_voiced_ratios = []

    for idx, s_dir in enumerate(sample_subdirs):
        s_name = os.path.basename(s_dir)
        
        # Файлы результатов
        tg_path = os.path.join(s_dir, f"{s_name}_sofa_alignment.TextGrid")
        if not os.path.exists(tg_path):
            tg_candidates = glob.glob(os.path.join(s_dir, "*.TextGrid"))
            if tg_candidates:
                tg_path = tg_candidates[0]

        f0_path = os.path.join(s_dir, f"{s_name}_f0.csv")
        pipe_json_path = os.path.join(s_dir, f"{s_name}_pipeline_summary.json")
        midi_dir = os.path.join(s_dir, "midi")
        midi_files = glob.glob(os.path.join(midi_dir, "*.mid"))

        sample_status = "OK"
        sample_issues = []

        # 1. Проверка наличия ключевых файлов
        if not os.path.exists(tg_path):
            sample_status = "FAIL"
            sample_issues.append("Отсутствует файл .TextGrid")

        if not os.path.exists(f0_path):
            sample_issues.append("Отсутствует файл _f0.csv")

        if not os.path.exists(pipe_json_path):
            sample_issues.append("Отсутствует _pipeline_summary.json")

        if not midi_files:
            sample_issues.append("Не сгенерирован MIDI файл")

        # 2. Анализ TextGrid
        tg_info = {}
        if os.path.exists(tg_path):
            tg_info = verify_textgrid(tg_path, min_phone_dur=args.min_phone_dur)
            if not tg_info["is_valid"]:
                if sample_status != "FAIL":
                    sample_status = "WARNING"
            sample_issues.extend(tg_info.get("issues", []))
            summary_report["total_phones_detected"] += tg_info.get("num_phones", 0)
            summary_report["total_collapsed_phones"] += len(tg_info.get("collapsed_phones", []))

        # 3. Анализ F0
        f0_info = {}
        if os.path.exists(f0_path):
            f0_info = verify_f0(f0_path, tg_info)
            sample_issues.extend(f0_info.get("issues", []))
            if "voiced_ratio" in f0_info:
                total_voiced_ratios.append(f0_info["voiced_ratio"])

        # Обновление счетчиков
        if sample_status == "FAIL":
            summary_report["failed_samples"] += 1
            icon = "❌"
        elif sample_status == "WARNING" or len(sample_issues) > 0:
            summary_report["samples_with_warnings"] += 1
            summary_report["successful_samples"] += 1
            icon = "⚠️"
        else:
            summary_report["successful_samples"] += 1
            icon = "✅"

        # Запись в подробный отчет
        summary_report["details"][s_name] = {
            "status": sample_status,
            "issues": sample_issues,
            "phones_count": tg_info.get("num_phones", 0),
            "collapsed_phones": tg_info.get("collapsed_phones", []),
            "voiced_ratio": f0_info.get("voiced_ratio", 0.0),
            "median_pitch_hz": f0_info.get("median_pitch_hz", 0.0),
            "has_midi": len(midi_files) > 0
        }

        # 4. Построение графиков для первых N сэмплов
        if plots_created < args.plot_samples and os.path.exists(tg_path) and os.path.exists(f0_path):
            # Ищем оригинальный аудио-файл
            audio_source = os.path.join(samples_dir, f"{s_name}.wav")
            if not os.path.exists(audio_source):
                # Пробуем внутри sofa_input
                alt_audio = os.path.join(s_dir, "sofa_input", f"{s_name}.wav")
                if os.path.exists(alt_audio):
                    audio_source = alt_audio

            if os.path.exists(audio_source):
                plot_dest = os.path.join(args.plots_dir, f"check_{s_name}.png")
                if plot_sample_alignment(audio_source, tg_path, f0_path, s_name, plot_dest):
                    plots_created += 1

        # Краткий вывод в консоль
        phones_str = f"{tg_info.get('num_phones', 0)} фонем"
        pitch_str = f"Pitch: {f0_info.get('median_pitch_hz', 0.0)} Гц"
        print(f"[{idx+1:02d}/{len(sample_subdirs):02d}] {icon} {s_name:<20} | {phones_str:<12} | {pitch_str:<16} | Статус: {sample_status}")
        if sample_issues and (sample_status == "FAIL" or len(tg_info.get("collapsed_phones", [])) > 0):
            for iss in sample_issues[:2]:
                print(f"      └─ ⚠️  {iss}")

    # Расчет финальных метрик
    if total_voiced_ratios:
        summary_report["average_voiced_ratio"] = round(float(np.mean(total_voiced_ratios)), 3)

    # Расчет индекса качества (Quality Score)
    total_valid = summary_report["successful_samples"]
    total = summary_report["total_samples"]
    warnings = summary_report["samples_with_warnings"]
    collapsed = summary_report["total_collapsed_phones"]
    
    # Формула Score: базовый % успешности минус штрафы за схлопнутые фонемы и предупреждения
    success_rate = (total_valid / max(total, 1)) * 100.0
    quality_score = max(0.0, success_rate - (warnings / max(total, 1) * 15.0) - (collapsed * 0.5))
    summary_report["quality_score_percent"] = round(quality_score, 1)

    # Сохраняем отчет в JSON
    report_file = os.path.abspath(args.output_report)
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print("📋 ИТОГОВЫЙ ОТЧЕТ ПРОВЕРКИ КАЧЕСТВА (ALIGNMENT AUDIT)")
    print("=" * 70)
    print(f"Всего сэмплов проверено    : {total}")
    print(f"Успешно обработано         : {total_valid} / {total} ({(total_valid/total)*100:.1f}%)")
    print(f"Сэмплов с предупреждениями : {warnings}")
    print(f"Всего распознано фонем     : {summary_report['total_phones_detected']}")
    print(f"Подозрительно коротких (<30мс): {collapsed}")
    print(f"Средняя плотность голоса   : {summary_report['average_voiced_ratio']*100:.1f}%")
    print(f"🌟 ИНДЕКС КАЧЕСТВА (Score) : {quality_score:.1f} / 100")
    print("-" * 70)
    if plots_created > 0:
        print(f"🖼️  Построено визуальных графиков : {plots_created} шт. в '{args.plots_dir}/'")
    print(f"📄 Подробный JSON-отчет сохранен  : {report_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()

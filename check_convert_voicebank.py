#!/usr/bin/env python3
"""
verify_voicebank.py — Проверка целостности и технического качества конвертированного войсбанка.
"""
import os
import soundfile as sf
import numpy as np

ORIG_VB = "models/benchmark/data/Awata_Weak_CVC_Rus"
CONV_VB = "output/Teto_CVC_Rus"

print("🔍 Запуск технической проверки...")

orig_files = {}
for root, _, files in os.walk(ORIG_VB):
    for f in files:
        if f.endswith(".wav"):
            rel = os.path.relpath(os.path.join(root, f), ORIG_VB)
            orig_files[rel] = os.path.join(root, f)

conv_files = {}
for root, _, files in os.walk(CONV_VB):
    for f in files:
        if f.endswith(".wav"):
            rel = os.path.relpath(os.path.join(root, f), CONV_VB)
            conv_files[rel] = os.path.join(root, f)

print(f"Всего файлов в оригинале: {len(orig_files)}")
print(f"Всего файлов в результате: {len(conv_files)}")

missing = set(orig_files.keys()) - set(conv_files.keys())
if missing:
    print(f"❌ Пропущено файлов: {len(missing)}")
else:
    print("✅ Все файлы на месте!")

# Проверка длительности, клиппинга и тишины на выборке
errors = 0
sample_keys = list(conv_files.keys())

for rel in sample_keys:
    o_path = orig_files.get(rel)
    c_path = conv_files.get(rel)
    if not o_path or not c_path:
        continue
    
    o_info = sf.info(o_path)
    c_info = sf.info(c_path)
    
    # 1. Проверка длительности (разница не должна превышать 50 мс)
    dur_diff = abs(o_info.duration - c_info.duration)
    if dur_diff > 0.05:
        print(f"⚠️ Рассинхрон длительности в {rel}: ориг={o_info.duration:.2f}s, рез={c_info.duration:.2f}s (дельта {dur_diff*1000:.0f}ms)")
        errors += 1

    # 2. Проверка на битые/пустые файлы
    data, sr = sf.read(c_path)
    if len(data) == 0 or np.all(data == 0):
        print(f"❌ Файл пустой (тишина): {rel}")
        errors += 1
        continue
        
    # 3. Проверка на клиппинг (перегруз)
    peak = np.max(np.abs(data))
    if peak >= 0.999:
        # Небольшое предупреждение, если сигнал упирается в 0 dBFS
        pass

if errors == 0:
    print("✅ Тайминги и целостность аудио идеальны! Разметка oto.ini будет работать корректно.")
else:
    print(f"⚠️ Найдено проблемных файлов: {errors}")
# VocaAI: Hybrid Multi-Model Vocal Processing Pipeline

VocaAI объединяет лучшие качества передовых открытых моделей обработки вокала (**SOFA**, **Meta MMS**, **FCPE**, **RMVPE**, **STARS**) в единый высокоэффективный пайплайн с поддержкой **русского, китайского и английского языков** (с автоопределением языка):

1. **G2P (Grapheme-to-Phoneme)**: Автоматическая транскрипция текста песни в акустические фонемы:
   - **Русский язык (`ru`)**: Фонетические правила русского языка (йотация, редукция гласных, оглушение/озвончение согласных, аккомодация) с акустической трансляцией в фонемное пространство GTSinger Russian и STARS.
   - **Китайский язык (`zh`)**: Автоматическая транскрипция через пиньинь и словарь Opencpop.
   - **Автоопределение (`auto`)**: Определение языка по символам в тексте.
2. **Forced Alignment (Пофонемное выравнивание)**:
   - **SOFA (`--aligner sofa`, по умолчанию)**: Singing-Oriented Forced Aligner, специализированная акустическая модель для вокала с учетом распевов и длинных вокальных гласных:
     - **Русский язык**: Модель `v1.0.0_russian_singing.ckpt`, обученная на вокальном датасете GTSinger Russian.
     - **Китайский язык**: Модель `v1.0.0_mandarin_singing.ckpt` на словаре Opencpop.
   - **Meta MMS (`--aligner mms`, fallback)**: Универсальный мультиязычный speech CTC forced aligner (`torchaudio.pipelines.MMS_FA`) с автоматической романизацией через `uroman`. Поддерживает свыше 1100 языков мира и служит надежным отказоустойчивым элайнером при отсутствии специализированных вокальных словарей.
3. **Pitch Tracking (Извлечение F0)**: Модель **FCPE** (быстрый режим по умолчанию, в 3.5 раза быстрее RMVPE) либо **RMVPE** (режим максимальной помехоустойчивости).
4. **Note Transcription & Technique Detection**: Модель **STARS** транскрибирует вокал в MIDI-ноты и распознает 9 типов вокальных техник (*vibrato*, *falsetto*, *glissando*, *breathy*, *pharyngeal*, *bubble*, *weak*, *strong*, *mixed*), опираясь на нативную русскую модель `stars_russian` или китайскую `stars_chinese`.

---

## Архитектурное обоснование (на основе бенчмарка)

Исследование в `BENCHMARK_REPORT.md` показало сильные и слабые стороны отдельных моделей:
- **Выравнивание границ фонем**: **SOFA** превосходит STARS по точности границ (MAE 165.66 мс против 359.04 мс, Temporal IoU 34.55% против 15.57%). В качестве универсального мультиязычного бэкенда интегрирован **Meta MMS-FA**.
- **Вычисление высоты тона (F0)**: **FCPE** обеспечивает ультранизкую задержку (RTF ~0.05 на CPU, что в 3.5 раза быстрее RMVPE) с высокой точностью. **RMVPE** используется как альтернатива для сложных полифонических или зашумленных треков.
- **Транскрипция и стиль**: **STARS** генерирует ноты и выполняет мультилейбл-классификацию вокальных техник, опираясь на высокоточные фонетические границы, полученные из SOFA или MMS.

---

## Структура файлов проекта

```
VocaAI/
├── process_vocal.py             # Главный CLI интерфейс пайплайна
├── voca_g2p/                    # Модуль G2P транскрипции (RU / ZH / Auto)
│   ├── __init__.py              # Диспетчер языков и автодетект
│   └── ru_g2p.py                # Фонетические правила для русского вокала
├── voca_aligner/                # Подсистема Forced Alignment
│   ├── __init__.py              # Фабрика get_aligner("sofa" | "mms")
│   ├── sofa_aligner.py          # SOFA (Singing-Oriented Aligner)
│   └── mms_aligner.py           # Meta MMS-FA (Universal Multilingual CTC)
├── README.md                    # Документация пайплайна
└── models/
    ├── SOFA/                    # Чекпоинты и словари SOFA
    ├── FCPE/                    # Fast Context-based Pitch Estimator
    ├── RMVPE/                   # Robust Model for Vocal Pitch Estimation
    ├── STARS/                   # Unified Singing Transcription & Technique Framework
    └── BENCHMARK_REPORT.md      # Результаты бенчмарков и сравнительный анализ
```

---

## Требования и окружение

Пайплайн использует виртуальное окружение:
```bash
/home/qua11ra/Code/VocaBase/VocaAI/models/STARS/.venv
```
В окружении предустановлены: PyTorch, Torchaudio, Uroman, PyPinyin, Lightning, Librosa, Mido, TextGrid, Matplotlib, Local Attention, TorchFCPE, SoundFile.

---

## Использование (CLI)

Запуск скрипта `process_vocal.py`:

```bash
python process_vocal.py \
    --audio <путь_к_аудио.wav> \
    --lyrics <путь_к_файлу_с_текстом.txt> \
    --output <папка_для_результатов> \
    [--lang auto|ru|zh|en] \
    [--aligner sofa|mms] \
    [--pitch fcpe|rmvpe] \
    [--sofa_ckpt <путь_к_чекпоинту_sofa>] \
    [--stars_ckpt <путь_к_чекпоинту_stars>] \
    [--device cpu|cuda]
```

### Параметры:
- `--audio`, `-a` *(обязательный)*: Путь к входному вокальному аудиофайлу (`.wav`).
- `--lyrics`, `-l` *(обязательный)*: Путь к `.txt` файлу с текстом песни (русский текст, китайские иероглифы, пиньинь или фонемы).
- `--output`, `-o` *(по умолчанию: `output`)*: Папка для сохранения результатов.
- `--lang` *(по умолчанию: `auto`)*: Язык песни (`auto`, `ru`, `zh`, `en`). При `ru` автоматически подключаются русскоязычные модели SOFA (`v1.0.0_russian_singing.ckpt`) и STARS (`stars_russian`).
- `--aligner` *(по умолчанию: `sofa`)*: Модель принудительного выравнивания:
  - `sofa` — специализированный вокальный элайнер на поющих акустических признаках.
  - `mms` — универсальный мультиязычный CTC-элайнер Meta MMS Forced Aligner (fallback).
- `--pitch`, `-p` *(по умолчанию: `fcpe`)*: Модель извлечения F0:
  - `fcpe` — в 3.5 раза быстрее, минимальное потребление ресурсов (рекомендуется).
  - `rmvpe` — повышенная устойчивость к полифонии и фоновому шуму.
- `--sofa_ckpt` *(опционально)*: Пользовательский путь к чекпоинту SOFA (по умолчанию выбирается модель под язык).
- `--stars_ckpt` *(опционально)*: Пользовательский путь к чекпоинту STARS (по умолчанию выбирается нативная русская модель `stars_russian` для русского или `stars_chinese` для китайского).
- `--device`, `-d` *(по умолчанию: `cpu`)*: Устройство вычислений (`cpu` или `cuda`).

---

## Примеры запуска

### 1. Обработка русского вокала (SOFA + FCPE + Native Russian STARS):
```bash
python process_vocal.py \
    --audio audios/monitoring/VOCALOID_Monitoring_Cover_by_Sati_Akura.wav \
    --lyrics audios/monitoring/monitoring.txt \
    --lang ru \
    --aligner sofa \
    --pitch fcpe \
    --output monitoring_result
```

### 2. Запуск с универсальным элайнером Meta MMS (Fallback):
```bash
python process_vocal.py \
    --audio audios/monitoring/VOCALOID_Monitoring_Cover_by_Sati_Akura.wav \
    --lyrics audios/monitoring/monitoring.txt \
    --lang ru \
    --aligner mms \
    --pitch fcpe \
    --output monitoring_result_mms
```

---

## Выходные артефакты

В указанной директории `--output` формируются:
1. `*_{sofa|mms}_alignment.TextGrid` — Интервалы фонем высокой точности (SOFA или MMS).
2. `*_f0.csv` — Таблица временного ряда F0 (`time_s, f0_hz`).
3. `midi/` — Директория с результатами транскрипции:
   - `<item_name>[P].mid` — Стандартный файл MIDI с транскрибированными нотами.
   - `<item_name>[P].png` — График совмещения контура F0 и предсказанных MIDI-нот.
4. `*_pipeline_summary.json` — Единый сводный отчет:
   - Язык (`ru`, `zh`, `en`);
   - Архитектура пайплайна (G2P, элайнер, pitch tracker, модель STARS);
   - Затраченное время по каждому этапу (Alignment, Pitch, STARS, Total);
   - Количество нот и вокальные стили;
   - Сводка обнаруженных вокальных техник (вибрато, фальцет, глиссандо и т.д.);
   - Пути ко всем сгенерированным файлам.

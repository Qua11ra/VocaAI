# 🎤 VocaBase — Адаптация войсбанка на новый язык (Voice Conversion)

> **Задача:** Перенести тембр целевого голоса (напр. Kasane Teto) на все сэмплы русскоязычного войсбанка `Awata_Weak_CVC_Rus` через Seed-VC v2 — без акцента, с сохранением русской фонетики.

---

## 📂 Структура данных

```
VocaAI/
├── samples/
│   └── teto/               # 857 .wav — японский войсбанк (44100 Hz, mono)
│                           # → ИСТОЧНИК ТЕМБРА (референс голоса)
│
├── models/
│   └── seed-vc/            # Seed-VC — движок конвертации голоса
│       ├── inference_v2.py # Одиночный запуск v2 (оригинальный)
│       ├── configs/
│       │   └── v2/vc_wrapper.yaml  # Конфиг модели v2
│       └── modules/v2/     # Код модели hubert-bsqvae
│
├── models/benchmark/data/
│   └── Awata_Weak_CVC_Rus/ # Русский войсбанк CVC (целевой язык)
│       ├── a3n/ a3p/ a3s/  # Нота A3: Normal / Power / Soft
│       ├── d4n/ d4p/ d4s/  # Нота D4: Normal / Power / Soft
│       ├── g4n/ g4p/ g4s/  # Нота G4: Normal / Power / Soft
│       ├── c5n/ c5p/ c5s/  # Нота C5: Normal / Power / Soft
│       │   └── oto.ini     # Разметка фонем (сохраняется без изменений)
│       ├── character.txt   # Метаданные персонажа
│       ├── character.yaml  # Конфиг суббанков для OpenUtau
│       └── prefix.map      # Карта суффиксов нот
│
├── prepare_teto_reference.py   # Скрипт 1: сборка референса
├── convert_single.py           # Скрипт 2: одиночная конвертация
└── batch_convert_voicebank.py  # Скрипт 3: пакетный батч
```

**Итого в Awata:** 2975 `.wav` + 2975 `.frq` по 12 питч-папкам (4 ноты × 3 динамики)

---

## 🏗️ Архитектурный анализ

### Выбор модели: Seed-VC v2 vs Seed-VC v1-svc vs RVC

| Параметр | Seed-VC v1.0 SVC | Seed-VC v2.0 (hubert-bsqvae) | **RVC (Retrieval-based)** ← с чекпоинтом |
|---|---|---|---|
| Частота | 44100 Hz | 22050 Hz | До 48000 Hz (ресемплинг в 44100 Hz) |
| Парадигма | Zero-shot (по WAV-референсу) | Zero-shot (по WAV-референсу) | **Fine-tuned (.pth чекпоинт + .index)** |
| Контент-энкодер | Whisper-base | HuBERT-large + ASTRAL-Q | HuBERT-base (16 kHz) |
| Скорость | Медленно (CFM диффузия) | Медленно (CFM диффузия) | **Ультра-быстро (прямой проход GAN)** |
| Четкость фонем CVC | Хорошая | Средняя (сглаживание) | **Высокая** (защита согласных `--protect`) |
| Сохранение F0 ноты | Встроенный RMVPE | Неявный F0 | **Нативный RMVPE / Harvest** |

> [!NOTE]
> v2 использует 22050 Hz — Awata (44100 Hz) будет автоматически ресемплирован librosa внутри `convert_voice_with_streaming`. Выходной файл будет в 22050 Hz. Это нормально для OpenUtau/UTAU.

> [!IMPORTANT]
> **CUDA автоматически определяется.** Если GPU недоступна — скрипты работают на CPU (значительно медленнее). На CPU с 2975 файлами батч может занять 24–48+ часов.

### Почему oto.ini не нужно трогать

Seed-VC v2 сохраняет временну́ю структуру аудио (`length_adjust=1.0`). Координаты в `oto.ini` (Offset, Consonant, Cutoff, Preutterance, Overlap) привязаны ко времени в миллисекундах — они будут совпадать с конвертированным аудио.

### Файлы дыхания (`bre*.wav`, `_息*`)

По умолчанию **копируются без конвертации** (флаг `--convert-breath` не задан). Тембр дыхания Teto на безвысотном шуме звучит неестественно. Если нужно — добавьте `--convert-breath`.

---

## 🚀 Пошаговый план выполнения

### Шаг 0. Установка зависимостей (разово)

```bash
cd models/seed-vc
pip install -r requirements.txt
# Дополнительно для v2:
pip install hydra-core omegaconf soundfile
```

> [!NOTE]
> Чекпоинты модели (~500MB CFM + ~300MB AR) скачиваются с HuggingFace автоматически при первом запуске. Нужен интернет. Если HF недоступен — добавьте `HF_ENDPOINT=https://hf-mirror.com` перед командой.

---

### Шаг 1. Подготовка референса тембра

```bash
# Из корня VocaAI/
python prepare_teto_reference.py \
    --samples-dir samples/teto \
    --output teto_reference.wav \
    --min-rms -38 \
    --target-duration 25 \
    --exclude-breath
```

**Аргументы:**

| Аргумент | По умолчанию | Описание |
|---|---|---|
| `--samples-dir` | *(обязательный)* | Папка с .wav сэмплами голоса-цели |
| `--output` | *(обязательный)* | Путь к выходному референс-файлу |
| `--min-rms` | `-38` | Минимальный RMS dBFS (отсеивает тишину) |
| `--target-duration` | `25` | Целевая длительность референса (сек) |
| `--exclude-breath` | *флаг* | Исключить файлы дыхания из референса |
| `--target-sr` | `44100` | Sample rate выходного файла |
| `--seed` | `42` | Seed для воспроизводимой выборки |

**Результат:** `teto_reference.wav` — ~25 сек чистого вокала Teto.

---

### Шаг 2. Тестовая конвертация (один файл)

Перед запуском батча — проверьте качество на одном файле:

```bash
python convert_single.py \
    --source  models/benchmark/data/Awata_Weak_CVC_Rus/a3n/a.wav \
    --reference  teto_reference.wav \
    --output  test_output/a_converted.wav \
    --diffusion-steps 30 \
    --similarity-cfg-rate 0.7 \
    --intelligibility-cfg-rate 0.7 \
    --convert-style False
```

**Все аргументы `convert_single.py`:**

| Аргумент | По умолчанию | Описание |
|---|---|---|
| `--source` | *(обязательный)* | Исходный .wav файл |
| `--reference` | *(обязательный)* | Референс .wav (15–25 сек) |
| `--output` | *(обязательный)* | Путь к выходному .wav |
| `--model-version` | `'v2'` | Выбор модели: `v2` (22kHz), `v1-svc` (Singing F0 44.1kHz), `v1-vc` (Speech 22kHz) |
| `--diffusion-steps` | `30` | Шаги диффузии (25–50 = качество, 4–10 = скорость) |
| `--length-adjust` | `1.0` | Не менять длительность |
| `--similarity-cfg-rate` | `0.7` | CFG схожести с референсом (в v1: `inference-cfg-rate`) |
| `--intelligibility-cfg-rate` | `0.7` | `[v2]` CFG разборчивости контента |
| `--convert-style` | `False` | `[v2]` Конвертация акцента/стиля через AR |
| `--top-p` | `0.9` | `[v2]` Top-p AR-сэмплирования |
| `--temperature` | `1.0` | `[v2]` Температура AR |
| `--repetition-penalty` | `1.0` | `[v2]` Штраф повторений AR |
| `--f0-condition` | `None` | `[v1]` Принудительно включить F0 (для v1-svc по умолчанию True) |
| `--auto-f0-adjust` | `False` | `[v1]` Авто-подстройка F0 под референс |
| `--semi-tone-shift` | `0` | `[v1]` Сдвиг тона в полутонах |
| `--cfm-checkpoint` | `None` | `[v2]` Путь к CFM .pth |
| `--ar-checkpoint` | `None` | `[v2]` Путь к AR .pth |
| `--checkpoint` | `None` | `[v1]` Путь к DiT .pth |
| `--config` | `None` | `[v1]` Путь к YAML конфигу |

> [!TIP]
> Прослушайте `test_output/a_converted.wav`. Если тембр хороший — запускайте батч. Если слишком похож на оригинал → увеличьте `--similarity-cfg-rate` до 0.9. Если плохая разборчивость → увеличьте `--intelligibility-cfg-rate`.

---

### Шаг 3. Пакетная конвертация (весь войсбанк)

```bash
python batch_convert_voicebank.py \
    --voicebank  models/benchmark/data/Awata_Weak_CVC_Rus \
    --reference  teto_reference.wav \
    --output     output/Teto_CVC_Rus \
    --char-name  "Kasane Teto CVC Rus" \
    --diffusion-steps 30 \
    --similarity-cfg-rate 0.7 \
    --intelligibility-cfg-rate 0.7 \
    --convert-style False \
    --resume
```

**Все аргументы `batch_convert_voicebank.py`:**

| Аргумент | По умолчанию | Описание |
|---|---|---|
| `--voicebank` | *(обязательный)* | Путь к исходному войсбанку |
| `--reference` | *(обязательный)* | Референс .wav |
| `--output` | *(обязательный)* | Выходная папка нового войсбанка |
| `--model-version` | `'v2'` | Выбор модели: `v2` (22kHz), `v1-svc` (Singing F0 44.1kHz), `v1-vc` (Speech 22kHz) |
| `--char-name` | `"Converted CVC Rus"` | Имя персонажа в character.txt |
| `--diffusion-steps` | `30` | Шаги диффузии |
| `--length-adjust` | `1.0` | Корректировка длины |
| `--similarity-cfg-rate` | `0.7` | CFG схожести (в v1: `inference-cfg-rate`) |
| `--intelligibility-cfg-rate` | `0.7` | `[v2]` CFG разборчивости |
| `--convert-style` | `False` | `[v2]` AR акцент/стиль |
| `--top-p` | `0.9` | `[v2]` Top-p AR |
| `--temperature` | `1.0` | `[v2]` Температура AR |
| `--repetition-penalty` | `1.0` | `[v2]` Штраф повторений AR |
| `--f0-condition` | `None` | `[v1]` Принудительно включить F0 (для v1-svc по умолчанию True) |
| `--auto-f0-adjust` | `False` | `[v1]` Авто-подстройка F0 под референс |
| `--semi-tone-shift` | `0` | `[v1]` Сдвиг высоты тона в полутонах |
| `--resume` | *флаг* | Пропустить уже готовые файлы |
| `--convert-breath` | *флаг* | Конвертировать файлы дыхания |

**Что делает батч автоматически:**
- ✅ Определяет CUDA / CPU
- ✅ Создаёт выходную структуру папок
- ✅ Копирует `oto.ini` из каждой папки Awata
- ✅ Удаляет устаревшие `*_wav.frq`
- ✅ Обновляет `character.txt` (имя персонажа)
- ✅ Копирует `character.yaml`, `prefix.map`, изображения
- ✅ Пишет прогресс-бар с ETA
- ✅ Сохраняет лог ошибок `conversion_errors.log`

---

### Шаг 4. Регенерация .frq (автоматически)

`.frq` файлы — кэш F0 для ресемплеров UTAU. Батч их удаляет.

**Автоматически:** OpenUtau генерирует `.frq` при первом открытии войсбанка.

**Вручную** (если нужно до открытия в UTAU):
```bash
# Пример с moresampler (если установлен):
find output/Teto_CVC_Rus -name "*.wav" -exec moresampler {} \;
```

---

### Шаг 5. Финальная проверка в OpenUtau

1. File → Open → выбрать `output/Teto_CVC_Rus`
2. Создать тестовый паттерн с несколькими нотами
3. Проверить тембр, разборчивость, переходы между фонемами

---

## ⚙️ Рекомендуемые параметры по ситуации

| Ситуация | `--diffusion-steps` | `--similarity-cfg-rate` | `--convert-style` |
|---|---|---|---|
| Быстрый тест | 10 | 0.7 | False |
| Оптимальное качество | 30 | 0.75 | False |
| Максимальное качество | 50 | 0.8 | True |
| Только тембр, без AR | 30 | 0.7 | False |

> [!WARNING]
> `--convert-style True` включает AR-модель для конвертации акцента и эмоций. Это медленнее (AR + CFM) и может изменить длительность слогов. Для войсбанка рекомендуется `False` — только тембровая конвертация через CFM.

---

## 🔄 Схема пайплайна

```mermaid
flowchart TD
    A["samples/teto/*.wav\n(857 файлов, JP, 44100Hz)"] --> B["prepare_teto_reference.py"]
    B --> C["teto_reference.wav\n(25 сек, 44100Hz)"]

    D["Awata_Weak_CVC_Rus/\n(2975 wav, 12 папок)"] --> E["batch_convert_voicebank.py"]
    C --> E

    E --> F{"CUDA доступна?"}
    F -- "Да" --> G["torch.device('cuda')\ndtype=float16"]
    F -- "Нет" --> H["torch.device('cpu')\ndtype=float32"]
    G --> I["Seed-VC v2\nhubert-bsqvae\ndiffusion-steps=30"]
    H --> I

    I --> J["output/Teto_CVC_Rus/\n(2975 wav конвертированных)"]
    J --> K["Копировать oto.ini\nиз каждой папки Awata"]
    K --> L["Удалить *_wav.frq"]
    L --> M["Обновить character.txt\nchar-name=аргумент"]
    M --> N["Копировать character.yaml\nprefix.map, изображения"]
    N --> O["OpenUtau:\nАвто-регенерация .frq"]
    O --> P["✅ Готовый войсбанк\nTeto × Russian CVC"]
```

---

## ⚠️ Известные ограничения и решения

> [!WARNING]
> **v2 выдаёт 22050 Hz**, а оригинальный Awata — 44100 Hz. Для OpenUtau это некритично (он поддерживает оба SR). Для UTAU Classic может потребоваться апсемплинг до 44100 Hz.

> [!WARNING]
> **Файлы с апострофом** в имени (`'a.wav`, `d'ad'ad'.wav`) — Python `os.path` обрабатывает корректно. Не запускайте через `bash -c "..."` без экранирования.

> [!NOTE]
> **Короткие файлы** (< 0.3 сек): некоторые сэмплы дыхания очень коротки. Seed-VC v2 обработает их, но качество может быть низким — именно поэтому они по умолчанию копируются без конвертации.

> [!TIP]
> При прерывании батча запустите снова с флагом `--resume` — уже конвертированные файлы будут пропущены.

---

## ✅ Чек-лист выполнения

### Подготовка
- [ ] Установлены зависимости (`pip install -r models/seed-vc/requirements.txt`)
- [ ] Установлены доп. пакеты (`hydra-core omegaconf soundfile`)
- [ ] Есть доступ к интернету (или локальные чекпоинты указаны через `--cfm-checkpoint` / `--ar-checkpoint`)
- [ ] Определено имя нового персонажа (`--char-name`)
- [ ] Выбрана выходная папка (`--output`)

### Шаг 1: Референс
- [ ] Запущен `prepare_teto_reference.py`
- [ ] Создан `teto_reference.wav` (~25 сек)
- [ ] Референс прослушан — чистый, без пауз, нормальная громкость

### Шаг 2: Тест
- [ ] Запущен `convert_single.py` на 1–2 файлах
- [ ] Прослушан результат — тембр принят
- [ ] При необходимости скорректированы `--similarity-cfg-rate` / `--diffusion-steps`

### Шаг 3: Батч
- [ ] Запущен `batch_convert_voicebank.py`
- [ ] Прогресс завершён без критических ошибок
- [ ] `conversion_errors.log` проверен (если создан)

### Шаг 4: Проверка результата
- [ ] В `output/Teto_CVC_Rus/` есть все 12 питч-папок
- [ ] В каждой папке есть `oto.ini`
- [ ] В корне есть `character.txt`, `character.yaml`, `prefix.map`
- [ ] Файлы `*_wav.frq` отсутствуют
- [ ] Войсбанк открыт в OpenUtau / UTAU
- [ ] `.frq` сгенерированы автоматически
- [ ] Тестовый паттерн пропет — звучит корректно

---

## 📌 Быстрый старт (все команды)

```bash
# 0. Перейти в корень VocaAI
cd /home/qua11ra/Code/VocaBase/VocaAI

# 1. Собрать референс Teto
python prepare_teto_reference.py \
    --samples-dir samples/teto \
    --output teto_reference.wav \
    --exclude-breath

# 2. Тест на одном файле
python convert_single.py \
    --source models/benchmark/data/Awata_Weak_CVC_Rus/a3n/a.wav \
    --reference teto_reference.wav \
    --output test_output/a_test.wav

# 3. Полный батч (Вариант А: RVC — обученный чекпоинт, максимальная скорость и четкость)
python batch_convert_voicebank.py \
    --voicebank models/benchmark/data/Awata_Weak_CVC_Rus \
    --reference teto_reference.wav \
    --output output/Teto_CVC_Rus_rvc \
    --model-version rvc \
    --rvc-model-path models/TETO_RVC/KasaneTeto.pth \
    --rvc-index-path models/TETO_RVC/KasaneTeto.index \
    --char-name "Kasane Teto CVC Rus (RVC)" \
    --resume

# 3. Полный батч (Вариант Б: Seed-VC v1-svc — zero-shot 44.1k F0)
python batch_convert_voicebank.py \
    --voicebank models/benchmark/data/Awata_Weak_CVC_Rus \
    --reference teto_reference.wav \
    --output output/Teto_CVC_Rus_v1 \
    --model-version v1-svc \
    --char-name "Kasane Teto CVC Rus (v1-svc)" \
    --resume
```

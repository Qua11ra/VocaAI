# Инструкция по запуску тестов (Benchmark Test Suite)

Тесты структурированы в папке `tests/` и покрывают все критерии из `criteria.md`:
1. **Точность позиционирования (Accuracy):** границы фонем (BER@20ms, MAE, Temporal IoU) и трекинг высоты тона (RPA, RCA, VDE).
2. **Устойчивость к специфике пения (Robustness):** поведение при полифонии, шуме, вибрато, фальцете, субтоне, глиссандо.
3. **Производительность и ресурсы (Efficiency / RTF):** фактор реального времени (Real-Time Factor, RTF).
4. **Степень автоматизации (Pipeline vs End-to-End):** узкоспециализированные модели (SOFA, FCPE, RMVPE) против комплексного End-to-End решения (STARS).

---

## 1. Быстрый запуск всех тестов разом

Для последовательного запуска всей тестовой серии запустите:

```bash
cd /home/qua11ra/Code/VocaBase
source STARS/.venv/bin/activate
export PYTHONPATH="/home/qua11ra/Code/VocaBase:/home/qua11ra/Code/VocaBase/STARS:/home/qua11ra/Code/VocaBase/SOFA"
export MPLCONFIGDIR="/tmp"

python tests/run_all_tests.py
```

---

## 2. Раздельный запуск отдельных тестов

### Тест 1: Сравнение высоты тона на чистом вокале (FCPE vs RMVPE)
Проверяет точность извлечения тона на академическом датасете чистого пения Opencpop.
```bash
python tests/test_pitch_clean.py
```
* **Отчет:** `tests/reports/test1_pitch_clean_report.json`
* **Ключевые метрики:**
  - `RTF`: Скорость инференса (FCPE в ~3.5 раза быстрее RMVPE).
  - `mean_agreement_rpa`: Процент совпадения предсказаний тона в пределах 50 центов.

---

### Тест 2: Стресс-тест на устойчивость к полифонии и аккомпанементу
Сравнивает устойчивость моделей при наличии аккордового сопровождения и фонового шума (SNR 5 dB и 15 dB).
```bash
python tests/test_pitch_polyphony_stress.py
```
* **Отчет:** `tests/reports/test2_pitch_polyphony_stress_report.json`
* **Ключевые метрики:**
  - `VDE (Voicing Decision Error)`: Насколько сильно аккомпанемент сбивает детекцию «голос/тишина».
  - `RPA / RCA`: Устойчивость U-Net (RMVPE) против сверточного FCPE.

---

### Тест 3: Тестирование на вокальных техниках (GTSinger)
Проверяет трекинг питча на сложных участках с вибрато, фальцетом, придыханием (breathy) и глиссандо на китайском, английском и русском языках.
```bash
python tests/test_pitch_techniques_gtsinger.py
```
* **Отчет:** `tests/reports/test3_pitch_techniques_report.json`
* **Ключевые метрики:**
  - Разница между `RPA` и `RCA` показывает частоту октавных срывов на фальцете и крайних регистрах.

---

### Тест 4: Фонетическое выравнивание и End-to-End транскрипция (STARS)
Запускает модель STARS для выравнивания границ фонем по тексту и аудио с генерацией `TextGrid` и `MIDI`.
```bash
python tests/test_stars_alignment.py
```
* **Отчет:** `tests/reports/test4_stars_alignment_report.json`
* **Файлы разметки:** `tests/reports/stars_alignment_out/textgrid/*.TextGrid`

---

### Тест 5: Прямое сравнение Forced Alignment: SOFA vs STARS
Сравнивает специализированный вокальный выравниватель **SOFA** с модулем выравнивания комплексной модели **STARS** на идентичных данных.
```bash
python tests/test_alignment_sofa_vs_stars.py
```
* **Отчет:** `tests/reports/test5_alignment_sofa_vs_stars_report.json`
* **Ключевые метрики:**
  - `BER@20ms`: Процент границ фонем с ошибкой более 20 миллисекунд (у SOFA заметно ниже, чем у STARS).
  - `MAE_ms`: Средняя абсолютная ошибка определения границ в мс (SOFA точнее более чем в 2 раза).
  - `Temporal IoU`: Процент перекрытия временного интервала фонем с эталонной разметкой (у SOFA выше более чем в 2 раза).
  - `RTF`: Фактор реального времени (SOFA работает быстрее).

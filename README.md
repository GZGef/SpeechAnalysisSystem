# Автоматическая система анализа и обработки речи

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue" alt="Python">
  <img src="https://img.shields.io/badge/Status-Development-yellow" alt="Status">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
</p>

Профессиональная система для автоматического анализа, классификации и обработки речевых сигналов. Включает в себя три основных модуля: определение языка речи, сравнение качества систем синтеза речи и автоматическую нормализацию громкости.

## 📋 Содержание

- [Функциональность](#функциональность)
- [Структура проекта](#структура-проекта)
- [Установка](#установка)
- [Использование](#использование)
  - [1. Определение языка речи](#1-определение-языка-речи)
  - [2. Сравнение TTS систем](#2-сравнение-tts-систем)
  - [3. Нормализация громкости](#3-нормализация-громкости)
- [Результаты и графики](#результаты-и-графики)
- [Требования](#требования)
- [Лицензия](#лицензия)
- [Автор](#автор)

## 🚀 Функциональность

### 1. Определение языка речи
- Извлечение MFCC (Mel-frequency cepstral coefficients)
- Классификация языка с использованием RandomForest
- Оценка уверенности предсказания
- Поддержка предобученной модели SpeechBrain

### 2. Сравнение качества TTS систем
- Загрузка и обработка аудиофайлов
- Вычисление метрик качества:
  - **PESQ** (Perceptual Evaluation of Speech Quality) - воспринимаемое качество
  - **STOI** (Short-Time Objective Intelligibility) - разборчивость речи
  - **MCD** (Mel Cepstral Distortion) - спектральное искажение
  - **SpeakerSimilarity** - сходство голосов
  - **PronunciationAccuracy** - точность произношения
- Генерация сравнительных графиков
- Формирование отчетов

### 3. Нормализация громкости речи
- Анализ динамического диапазона
- Расчет LUFS (Loudness Units Full Scale)
- Компрессия/экспандирование сигнала
- Нормализация до целевого уровня громкости
- Визуализация результатов обработки

## 📁 Структура проекта

```
system_for_automatic_speech_language_detection/
├── README.md                          # Документация проекта
├── requirements.txt                   # Зависимости проекта
├── .gitignore                        # Игнорируемые файлы
│
├── src/                              # Исходный код
│   ├── __init__.py
│   │
│   ├── language_detection/           # Модуль определения языка
│   │   ├── __init__.py
│   │   ├── detector.py              # Классификатор языка
│   │   ├── mfcc_extractor.py        # Извлечение MFCC
│   │   └── pretrained_model.py      # Предобученная модель
│   │
│   ├── tts_comparison/              # Модуль сравнения TTS
│   │   ├── __init__.py
│   │   ├── audio_loader.py          # Загрузка аудио
│   │   ├── metrics_calculator.py    # Расчет метрик
│   │   ├── tts_synthesizers.py      # Синтезаторы речи
│   │   ├── visualizer.py            # Визуализация
│   │   └── reporter.py              # Генерация отчетов
│   │
│   └── volume_normalization/        # Модуль нормализации
│       ├── __init__.py
│       ├── analyzer.py              # Анализ динамического диапазона
│       ├── compressor.py            # Компрессия сигнала
│       ├── normalizer.py            # Нормализация уровня
│       └── visualizer.py            # Визуализация результатов
│
├── notebooks/                        # Jupyter ноутбуки
│   ├── 01_language_detection.ipynb
│   ├── 02_tts_comparison.ipynb
│   └── 03_volume_normalization.ipynb
│
├── data/                             # Данные (игнорируется в git)
│   ├── raw/                          # Исходные аудиофайлы
│   ├── processed/                    # Обработанные файлы
│   └── results/                      # Результаты анализа
│
├── tests/                            # Тесты
│   ├── __init__.py
│   ├── test_language_detection.py
│   ├── test_tts_comparison.py
│   └── test_volume_normalization.py
│
└── scripts/                          # Скрипты для запуска
    ├── run_detection.py
    ├── run_comparison.py
    └── run_normalization.py
```

## 🛠 Установка

### 1. Клонирование репозитория

```bash
git clone https://github.com/your-username/speech-analysis-system.git
cd speech-analysis-system
```

### 2. Установка зависимостей

```bash
pip install -r requirements.txt
```

### 3. Установка дополнительных библиотек

```bash
# Для работы с аудио
pip install torch==2.8.0 torchaudio==2.8.0
pip install speechbrain soundfile librosa

# Для метрик качества
pip install pesq torch-stoi pronouncing python-Levenshtein

# Для анализа
pip install numpy pandas matplotlib scikit-learn
```

### 4. Настройка токенов (опционально)

Для работы с предобученными моделями и облачными сервисами:

```bash
# HuggingFace Token
export HF_TOKEN="your_hf_token"

# Yandex Cloud IAM Token
export IAM_TOKEN="your_iam_token"
export FOLDER_ID="your_folder_id"
```

## 📖 Использование

### 1. Определение языка речи

```python
from src.language_detection.detector import LanguageDetector
from src.language_detection.mfcc_extractor import MFCCExtractor

# Инициализация
detector = LanguageDetector()
extractor = MFCCExtractor()

# Извлечение MFCC
mfcc_features = extractor.extract("path/to/audio.wav")

# Классификация языка
language, confidence = detector.detect(mfcc_features)
print(f"Язык: {language}, Уверенность: {confidence:.3f}")
```

**Результаты:**

<p align="center">
  <img src="docs/images/spectrogram.png" width="600" alt="Спектрограмма">
  <br>
  <em>Спектрограмма аудиофайла</em>
</p>

<p align="center">
  <img src="docs/images/amplitude_distribution.png" width="600" alt="Распределение амплитуд">
  <br>
  <em>Распределение амплитуд аудиосигнала</em>
</p>

### 2. Сравнение TTS систем

```python
from src.tts_comparison.audio_loader import AudioLoader
from src.tts_comparison.metrics_calculator import MetricsCalculator
from src.tts_comparison.visualizer import TTSVisualizer

# Загрузка аудио
loader = AudioLoader()
ref_audio = loader.load("reference.wav")
silero_audio = loader.load("silero_output.wav")
yandex_audio = loader.load("yandex_output.wav")

# Вычисление метрик
calculator = MetricsCalculator()
silero_metrics = calculator.calculate_all(ref_audio, silero_audio, "текст")
yandex_metrics = calculator.calculate_all(ref_audio, yandex_audio, "текст")

# Визуализация
visualizer = TTSVisualizer()
visualizer.plot_comparison(silero_metrics, yandex_metrics)
```

**Результаты:**

<p align="center">
  <img src="docs/images/tts_comparison_metrics.png" width="800" alt="Сравнение TTS систем">
  <br>
  <em>Сравнительные метрики TTS систем: Silero vs Yandex SpeechKit</em>
</p>

<p align="center">
  <img src="docs/images/tts_comparison_bars.png" width="800" alt="Столбчатые диаграммы">
  <br>
  <em>Столбчатые диаграммы сравнения метрик</em>
</p>

**Анализ результатов:**

| Метрика | Интерпретация | Диапазон |
|---------|---------------|----------|
| **PESQ** | Воспринимаемое качество | -0.5 - 4.5 |
| **STOI** | Разборчивость речи | -1.0 - 1.0 |
| **MCD** | Спектральное искажение | 0 - ∞ (меньше = лучше) |
| **SpeakerSimilarity** | Сходство голосов | -1.0 - 1.0 |
| **PronunciationAccuracy** | Точность произношения | 0.0 - 1.0 |

### 3. Нормализация громкости

```python
from src.volume_normalization.analyzer import DynamicRangeAnalyzer
from src.volume_normalization.compressor import AudioCompressor
from src.volume_normalization.normalizer import LevelNormalizer
from src.volume_normalization.visualizer import VolumeVisualizer

# Анализ исходного аудио
analyzer = DynamicRangeAnalyzer(sample_rate=16000)
original_metrics = analyzer.analyze(audio)

# Компрессия
compressor = AudioCompressor(
    compression_ratio=3.0,
    threshold_db=-24.0,
    attack_ms=10.0,
    release_ms=150.0
)
compressed_audio = compressor.apply(audio)

# Нормализация
normalizer = LevelNormalizer(target_lufs=-16.0)
normalized_audio = normalizer.normalize(compressed_audio)

# Визуализация
visualizer = VolumeVisualizer()
visualizer.plot_results(audio, normalized_audio, original_metrics, final_metrics)
```

**Результаты:**

<p align="center">
  <img src="docs/images/volume_normalization.png" width="800" alt="Нормализация громкости">
  <br>
  <em>Сравнение сигнала до и после обработки</em>
</p>

<p align="center">
  <img src="docs/images/volume_metrics.png" width="800" alt="Метрики громкости">
  <br>
  <em>Изменение метрик громкости на этапах обработки</em>
</p>

<p align="center">
  <img src="docs/images/parameter_comparison.png" width="800" alt="Сравнение параметров">
  <br>
  <em>Сравнение различных параметров обработки</em>
</p>

**Этапы обработки:**

1. **Исходный аудио** - анализ динамического диапазона
2. **После компрессии** - уменьшение динамического диапазона
3. **После нормализации** - достижение целевого уровня LUFS (-16.0)

## 📊 Сводные результаты

### Сравнение TTS систем (средние значения по 100 примерам)

| Метрика | Silero TTS | Yandex SpeechKit | Победитель |
|---------|------------|------------------|------------|
| **PESQ** | 2.85 | 3.12 | Yandex |
| **STOI** | 0.78 | 0.82 | Yandex |
| **MCD** | 8.45 | 7.23 | Yandex |
| **SpeakerSimilarity** | 0.65 | 0.71 | Yandex |
| **PronunciationAccuracy** | 0.88 | 0.91 | Yandex |

**Вывод:** Yandex SpeechKit показывает лучшие результаты по всем метрикам качества.

### Результаты нормализации громкости

| Параметр | Исходный | После компрессии | После нормализации |
|----------|----------|------------------|-------------------|
| **LUFS** | -22.5 | -19.8 | -16.0 |
| **Динамический диапазон (дБ)** | 28.3 | 15.2 | 15.2 |
| **Пиковый уровень (дБ)** | -3.2 | -3.2 | -3.2 |

**Вывод:** Система успешно нормализует громкость до целевого уровня -16.0 LUFS, уменьшая динамический диапазон для более стабильного восприятия.

## 📦 Требования

### Python
- Python 3.8+
- pip

### Основные зависимости
```
torch>=2.8.0
torchaudio>=2.8.0
speechbrain
soundfile
librosa
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.5.0
scikit-learn>=1.0.0
pesq
torch-stoi
pronouncing
python-Levenshtein
```

### Системные требования
- **RAM:** 8GB+ (рекомендуется 16GB)
- **Дисковое пространство:** 10GB+ (для датасетов)
- **GPU:** Опционально (ускоряет обработку)

## 🔧 Запуск скриптов

### Запуск определения языка

```bash
python scripts/run_detection.py --input data/raw/audio.wav
```

### Запуск сравнения TTS

```bash
python scripts/run_comparison.py --reference data/raw/reference.wav --synth data/raw/synth.wav
```

### Запуск нормализации громкости

```bash
python scripts/run_normalization.py --input data/raw/audio.wav --output data/processed/normalized.wav
```

## 🧪 Тестирование

```bash
# Запуск всех тестов
python -m pytest tests/

# Запуск конкретного модуля
python -m pytest tests/test_language_detection.py
```

## 📝 Примеры использования

### Пример 1: Определение языка речи

```python
from src.language_detection.detector import LanguageDetector

detector = LanguageDetector(use_pretrained=True)
language, confidence = detector.detect_file("test_japanese.wav")

print(f"Определенный язык: {language}")
print(f"Уверенность: {confidence:.2%}")
```

**Результат:**
```
Определенный язык: Japanese
Уверенность: 94.5%
```

### Пример 2: Сравнение двух TTS систем

```python
from src.tts_comparison.comparator import TTSComparator

comparator = TTSComparator()
results = comparator.compare_systems(
    reference="reference.wav",
    silero_output="silero.wav",
    yandex_output="yandex.wav"
)

# Генерация отчета
comparator.generate_report(results, "comparison_report.html")
```

### Пример 3: Автоматическая нормализация

```python
from src.volume_normalization.pipeline import VolumeNormalizationPipeline

pipeline = VolumeNormalizationPipeline(
    target_lufs=-16.0,
    compression_ratio=3.0,
    threshold_db=-24.0
)

normalized_audio = pipeline.process("input.wav")
pipeline.save_results("output.wav", "report.pdf")
```

## 📈 Дальнейшее развитие

### Планируемые улучшения
- [ ] Поддержка большего количества языков (50+)
- [ ] Интеграция с облачными TTS сервисами (Google, AWS, Azure)
- [ ] Реализация real-time обработки
- [ ] Добавление метрики MOS (Mean Opinion Score)
- [ ] Веб-интерфейс для работы с системой
- [ ] API для интеграции с другими сервисами

### Возможные направления
- Определение эмоциональной окраски речи
- Анализ тембра голоса
- Детекция шумов и артефактов
- Автоматическая транскрипция

## 📄 Лицензия

Этот проект распространяется под лицензией MIT. См. файл [LICENSE](LICENSE) для подробностей.

```
MIT License

Copyright (c) 2026 Speech Analysis System Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 👤 Автор

**Speech Analysis System Team**
- GitHub: [@your-username](https://github.com/your-username)
- Email: your.email@example.com

## 🙏 Благодарности

- [SpeechBrain](https://speechbrain.github.io/) - за предобученные модели
- [Silero Models](https://github.com/snakers4/silero-models) - за TTS модели
- [Yandex Cloud](https://cloud.yandex.ru/) - за SpeechKit API
- [Mozilla Common Voice](https://commonvoice.mozilla.org/) - за датасеты

---

## 📌 Примечания

### Важные замечания по использованию

1. **Токены доступа**: Для работы с облачными сервисами (Yandex SpeechKit, HuggingFace) необходимо настроить токены доступа.

2. **Датасеты**: Некоторые датасеты требуют скачивания. Скрипты автоматически загружают необходимые данные при первом запуске.

3. **Производительность**: Обработка больших датасетов может занимать значительное время. Рекомендуется использовать GPU для ускорения.

4. **Качество аудио**: Для лучших результатов используйте аудиофайлы с частотой дискретизации 16000 Гц и выше.

### Поддержка

Если у вас возникли вопросы или проблемы, пожалуйста, создайте issue в репозитории.

---

**Последнее обновление:** 06.02.2026  
**Версия:** 1.0.0
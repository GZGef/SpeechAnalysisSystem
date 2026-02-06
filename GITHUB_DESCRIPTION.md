# Описание проекта для GitHub

## Короткое описание (160 символов)

Профессиональная система анализа и обработки речи: определение языка, сравнение TTS, нормализация громкости

## Описание для GitHub (500 символов)

SpeechAnalysisSystem - профессиональная система для автоматического анализа и обработки речевых сигналов. Включает три модуля: определение языка речи, сравнение качества TTS систем (Silero, Yandex), нормализация громкости. Поддерживает предобученные модели, вычисление метрик (PESQ, STOI, MCD), визуализацию и генерацию отчетов. Полностью на русском, с примерами и Jupyter ноутбуками.

## Полное описание

### 🎯 О проекте

SpeechAnalysisSystem - это профессиональная система для автоматического анализа и обработки речевых сигналов. Проект включает в себя три независимых модуля, которые могут использоваться как вместе, так и по отдельности.

### 🚀 Возможности

**1. Определение языка речи**
- Извлечение MFCC признаков
- Классификация языка с использованием RandomForest
- Поддержка предобученной модели SpeechBrain
- Оценка уверенности предсказания
- Пакетная обработка

**2. Сравнение TTS систем**
- Сравнение Silero TTS и Yandex SpeechKit
- 5 метрик качества: PESQ, STOI, MCD, SpeakerSimilarity, PronunciationAccuracy
- Генерация сравнительных графиков
- Формирование HTML и текстовых отчетов
- Пакетное сравнение на множестве примеров

**3. Нормализация громкости речи**
- Анализ динамического диапазона
- Расчет LUFS (Loudness Units Full Scale)
- Динамическая компрессия
- Нормализация до целевого уровня громкости
- Визуализация результатов обработки

### 🛠 Технологии

- Python 3.8+
- PyTorch 2.8.0 + Torchaudio 2.8.0
- SpeechBrain (предобученные модели)
- Librosa, Scikit-learn, NumPy, Pandas
- Matplotlib, Seaborn (визуализация)
- PESQ, Torch-STOI (метрики качества)

### 📦 Установка

```bash
git clone https://github.com/your-username/speech-analysis-system.git
cd speech-analysis-system
pip install -r requirements.txt
```

### 🚀 Быстрый старт

```bash
# Создание тестовых данных
python examples/test_data_example.py

# Запуск демонстрации
python examples/quick_start.py
```

### 📚 Использование

**CLI:**
```bash
# Определение языка
python scripts/run_detection.py --input audio.wav --pretrained

# Сравнение TTS
python scripts/run_comparison.py --reference ref.wav --silero silero.wav --yandex yandex.wav --text "Привет"

# Нормализация громкости
python scripts/run_normalization.py --input audio.wav --output normalized.wav
```

**Python API:**
```python
from src.language_detection.pretrained_model import PretrainedLanguageModel
from src.tts_comparison.comparator import TTSComparator
from src.volume_normalization.pipeline import VolumeNormalizationPipeline
```

**Jupyter Notebook:**
```bash
jupyter notebook notebooks/01_language_detection.ipynb
```

### 📊 Графики

Проект включает в себя следующие визуализации:
- MFCC спектрограммы
- Сравнение TTS систем (столбчатые диаграммы)
- Визуализация сигнала во временной области
- Гистограммы распределения амплитуд
- Графики метрик громкости

### 📁 Структура

```
speech-analysis-system/
├── src/                    # Исходный код
│   ├── language_detection/ # Определение языка
│   ├── tts_comparison/     # Сравнение TTS
│   └── volume_normalization/ # Нормализация громкости
├── scripts/               # CLI скрипты
├── notebooks/             # Jupyter ноутбуки
├── examples/              # Примеры использования
├── tests/                 # Тесты
└── docs/                  # Документация
```

### 🎯 Целевая аудитория

- Исследователи в области обработки речи
- Разработчики TTS систем
- Аудио-инженеры
- Студенты и преподаватели

### 📄 Лицензия

MIT License - свободное использование для любых целей.

### 🤝 Вклад

Приветствуются пулл-реквесты, предложения по улучшению, отчеты об ошибках.

### 📞 Контакты

Создайте issue в репозитории для вопросов и предложений.

### 🙏 Благодарности

- [SpeechBrain](https://speechbrain.github.io/) - за предобученные модели
- [Silero Models](https://github.com/snakers4/silero-models) - за TTS модели
- [Yandex Cloud](https://cloud.yandex.ru/) - за SpeechKit API
- [Mozilla Common Voice](https://commonvoice.mozilla.org/) - за датасеты

## Ключевые слова для поиска

speech analysis, language detection, TTS comparison, voice processing, audio processing, speech recognition, Russian speech, Silero, Yandex, normalization, MFCC, PESQ, STOI, Python, PyTorch, SpeechBrain
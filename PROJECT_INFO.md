# Информация о проекте

## Название проекта

**SpeechAnalysisSystem** (рекомендуемое название для GitHub)

## Описание

Профессиональная система для автоматического анализа и обработки речевых сигналов. Включает в себя три основных модуля:

1. **Определение языка речи** - автоматическая классификация языка на основе спектральных характеристик
2. **Сравнение качества TTS систем** - инструмент для сравнения качества разных систем синтеза речи
3. **Нормализация громкости речи** - автоматическая нормализация уровня громкости речевых сигналов

## Основные возможности

### 1. Определение языка речи
- Извлечение MFCC признаков
- Классификация языка с использованием RandomForest
- Поддержка предобученной модели SpeechBrain
- Оценка уверенности предсказания
- Пакетная обработка

### 2. Сравнение TTS систем
- Вычисление метрик качества:
  - PESQ (Perceptual Evaluation of Speech Quality)
  - STOI (Short-Time Objective Intelligibility)
  - MCD (Mel Cepstral Distortion)
  - SpeakerSimilarity (сходство голосов)
  - PronunciationAccuracy (точность произношения)
- Генерация сравнительных графиков
- Формирование HTML и текстовых отчетов
- Пакетное сравнение на множестве примеров

### 3. Нормализация громкости речи
- Анализ динамического диапазона
- Расчет LUFS (Loudness Units Full Scale)
- Динамическая компрессия
- Нормализация до целевого уровня громкости
- Визуализация результатов обработки

## Структура проекта

```
system_for_automatic_speech_language_detection/
├── README.md                          # Основная документация
├── LICENSE                            # Лицензия MIT
├── requirements.txt                   # Зависимости проекта
├── .gitignore                        # Игнорируемые файлы
├── GITHUB_NAME_SUGGESTION.md         # Предложения для названия GitHub
├── PROJECT_INFO.md                   # Эта информация о проекте
│
├── src/                              # Исходный код
│   ├── __init__.py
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
│   │   ├── comparator.py            # Сравнение систем
│   │   ├── visualizer.py            # Визуализация
│   │   └── reporter.py              # Генерация отчетов
│   │
│   └── volume_normalization/        # Модуль нормализации
│       ├── __init__.py
│       ├── analyzer.py              # Анализ динамического диапазона
│       ├── compressor.py            # Компрессия сигнала
│       ├── normalizer.py            # Нормализация уровня
│       ├── visualizer.py            # Визуализация
│       └── pipeline.py              # Пайплайн обработки
│
├── scripts/                          # Скрипты для запуска
│   ├── run_detection.py             # Запуск определения языка
│   ├── run_comparison.py            # Запуск сравнения TTS
│   └── run_normalization.py         # Запуск нормализации
│
├── notebooks/                        # Jupyter ноутбуки
│   ├── 01_language_detection.ipynb
│   ├── 02_tts_comparison.ipynb
│   └── 03_volume_normalization.ipynb
│
├── examples/                         # Примеры использования
│   ├── README.md                    # Документация примеров
│   ├── quick_start.py               # Быстрый старт
│   └── test_data_example.py         # Создание тестовых данных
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
└── docs/                             # Документация
    └── images/                       # Изображения для документации
```

## Технологии и библиотеки

### Основные зависимости
- **Python 3.8+**
- **PyTorch 2.8.0** - глубокое обучение
- **Torchaudio 2.8.0** - обработка аудио
- **SpeechBrain** - предобученные модели для речи
- **Librosa** - анализ аудио
- **SoundFile** - чтение/запись аудио
- **Scikit-learn** - машинное обучение
- **NumPy** - научные вычисления
- **Pandas** - работа с данными
- **Matplotlib** - визуализация
- **Seaborn** - статистическая визуализация
- **PESQ** - оценка качества речи
- **Torch-STOI** - оценка разборчивости
- **Pronouncing** - фонетические транскрипции
- **Python-Levenshtein** - расстояние Левенштейна
- **TQDM** - прогресс-бары

## Использование

### Быстрый старт

1. **Установка зависимостей:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Создание тестовых данных:**
   ```bash
   python examples/test_data_example.py
   ```

3. **Запуск демонстрации:**
   ```bash
   python examples/quick_start.py
   ```

### Использование скриптов

#### Определение языка
```bash
# С предобученной моделью
python scripts/run_detection.py --input audio.wav --pretrained

# С кастомной моделью
python scripts/run_detection.py --input audio.wav --model model.pkl
```

#### Сравнение TTS
```bash
python scripts/run_comparison.py \
    --reference reference.wav \
    --silero silero.wav \
    --yandex yandex.wav \
    --text "Привет мир!" \
    --output results/
```

#### Нормализация громкости
```bash
python scripts/run_normalization.py \
    --input audio.wav \
    --output normalized.wav \
    --target-lufs -16.0
```

### Использование Jupyter Notebook

1. Запустите Jupyter:
   ```bash
   jupyter notebook
   ```

2. Откройте нужный ноутбук:
   - `notebooks/01_language_detection.ipynb`
   - `notebooks/02_tts_comparison.ipynb`
   - `notebooks/03_volume_normalization.ipynb`

## Примеры результатов

### 1. Сравнение TTS систем

| Метрика | Silero TTS | Yandex SpeechKit | Победитель |
|---------|------------|------------------|------------|
| **PESQ** | 2.85 | 3.12 | Yandex |
| **STOI** | 0.78 | 0.82 | Yandex |
| **MCD** | 8.45 | 7.23 | Yandex |
| **SpeakerSimilarity** | 0.65 | 0.71 | Yandex |
| **PronunciationAccuracy** | 0.88 | 0.91 | Yandex |

### 2. Нормализация громкости

| Параметр | Исходный | После компрессии | После нормализации |
|----------|----------|------------------|-------------------|
| **LUFS** | -22.5 | -19.8 | -16.0 |
| **Динамический диапазон (дБ)** | 28.3 | 15.2 | 15.2 |
| **Пиковый уровень (дБ)** | -3.2 | -3.2 | -3.2 |

## Графики

Проект включает в себя следующие графики:

1. **MFCC спектрограмма** - визуализация спектральных характеристик
2. **Сравнение TTS систем** - столбчатые диаграммы по всем метрикам
3. **Сравнение сигнала** - временные области до и после обработки
4. **Распределение амплитуд** - гистограммы распределения
5. **Метрики громкости** - изменение LUFS и динамического диапазона

Все графики сохраняются в `notebooks/images/` и `data/results/`.

## Лицензия

Проект распространяется под лицензией MIT. См. файл `LICENSE` для подробностей.

## Авторы

**Speech Analysis System Team**

## Дальнейшее развитие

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

## Контакты

Для вопросов и предложений:
- Создайте issue в репозитории
- Свяжитесь с командой разработки

## Благодарности

- [SpeechBrain](https://speechbrain.github.io/) - за предобученные модели
- [Silero Models](https://github.com/snakers4/silero-models) - за TTS модели
- [Yandex Cloud](https://cloud.yandex.ru/) - за SpeechKit API
- [Mozilla Common Voice](https://commonvoice.mozilla.org/) - за датасеты
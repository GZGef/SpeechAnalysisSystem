# Быстрый старт

## Установка

### 1. Клонирование репозитория
```bash
git clone https://github.com/your-username/speech-analysis-system.git
cd speech-analysis-system
```

### 2. Установка зависимостей
```bash
pip install -r requirements.txt
```

### 3. Создание тестовых данных
```bash
python examples/test_data_example.py
```

## Запуск примеров

### 1. Быстрая демонстрация
```bash
python examples/quick_start.py
```

Этот скрипт запустит все три модуля системы и покажет результаты.

### 2. Определение языка речи

#### CLI
```bash
# С предобученной моделью
python scripts/run_detection.py --input data/raw/test_audio.wav --pretrained

# С кастомной моделью
python scripts/run_detection.py --input data/raw/test_audio.wav --model models/language_model.pkl
```

#### Python API
```python
from src.language_detection.pretrained_model import PretrainedLanguageModel

model = PretrainedLanguageModel()
language, confidence = model.detect("data/raw/test_audio.wav")
print(f"Язык: {language}, Уверенность: {confidence:.2%}")
```

#### Jupyter Notebook
```bash
jupyter notebook notebooks/01_language_detection.ipynb
```

### 3. Сравнение TTS систем

#### CLI
```bash
python scripts/run_comparison.py \
    --reference data/raw/reference.wav \
    --silero data/raw/silero_output.wav \
    --yandex data/raw/yandex_output.wav \
    --text "Привет мир!" \
    --output data/results/
```

#### Python API
```python
from src.tts_comparison.comparator import TTSComparator

comparator = TTSComparator()
results = comparator.compare_systems(
    reference_audio="data/raw/reference.wav",
    synth_audio_dict={
        'Silero TTS': 'data/raw/silero_output.wav',
        'Yandex SpeechKit': 'data/raw/yandex_output.wav'
    },
    reference_text="Привет мир!"
)

# Визуализация
comparator.plot_comparison(results, "comparison.png")

# Генерация отчета
comparator.generate_comparison_report(results, "report.html", "Привет мир!")
```

#### Jupyter Notebook
```bash
jupyter notebook notebooks/02_tts_comparison.ipynb
```

### 4. Нормализация громкости

#### CLI
```bash
# Базовая нормализация
python scripts/run_normalization.py \
    --input data/raw/speech_sample.wav \
    --output data/processed/normalized.wav

# С кастомными параметрами
python scripts/run_normalization.py \
    --input data/raw/speech_sample.wav \
    --output data/processed/normalized.wav \
    --target-lufs -18.0 \
    --compression 4.0 \
    --threshold -20.0
```

#### Python API
```python
from src.volume_normalization.pipeline import VolumeNormalizationPipeline
import librosa

# Загрузка аудио
audio, sr = librosa.load("data/raw/speech_sample.wav", sr=16000)

# Инициализация пайплайна
pipeline = VolumeNormalizationPipeline(
    sample_rate=16000,
    target_lufs=-16.0,
    compression_ratio=3.0,
    threshold_db=-24.0
)

# Обработка
results = pipeline.process_with_analysis(audio, visualize=True)

# Сохранение результатов
pipeline.save_results(
    audio,
    output_audio_path="data/processed/normalized.wav",
    output_report_path="data/results/normalization_report.txt"
)
```

#### Jupyter Notebook
```bash
jupyter notebook notebooks/03_volume_normalization.ipynb
```

## Примеры использования

### 1. Пакетная обработка

#### Определение языка
```python
from src.language_detection.pretrained_model import PretrainedLanguageModel

model = PretrainedLanguageModel()

audio_files = [
    "data/raw/japanese.wav",
    "data/raw/french.wav",
    "data/raw/russian.wav",
    "data/raw/german.wav",
    "data/raw/spanish.wav"
]

results = model.detect_batch(audio_files)

for file, (lang, conf) in zip(audio_files, results):
    print(f"{file}: {lang} ({conf:.2%})")
```

#### Сравнение TTS
```python
from src.tts_comparison.comparator import TTSComparator

comparator = TTSComparator()

reference_audios = ["data/raw/ref1.wav", "data/raw/ref2.wav", "data/raw/ref3.wav"]
synth_audios_dict = {
    'Silero': ['data/raw/silero1.wav', 'data/raw/silero2.wav', 'data/raw/silero3.wav'],
    'Yandex': ['data/raw/yandex1.wav', 'data/raw/yandex2.wav', 'data/raw/yandex3.wav']
}
reference_texts = ["Текст 1", "Текст 2", "Текст 3"]

results = comparator.compare_batch(
    reference_audios=reference_audios,
    synth_audios_dict=synth_audios_dict,
    reference_texts=reference_texts
)

# Визуализация пакетного сравнения
comparator.plot_comparison_batch(results, "batch_comparison.png")
```

### 2. Интеграция в проекты

#### API для определения языка
```python
from src.language_detection.pretrained_model import PretrainedLanguageModel

class LanguageDetectionAPI:
    def __init__(self):
        self.model = PretrainedLanguageModel()
    
    def detect_language(self, audio_path: str) -> dict:
        language, confidence = self.model.detect(audio_path)
        return {
            'language': language,
            'confidence': confidence,
            'status': 'success'
        }

# Использование
api = LanguageDetectionAPI()
result = api.detect_language("audio.wav")
print(result)
```

#### API для сравнения TTS
```python
from src.tts_comparison.comparator import TTSComparator

class TTSComparisonAPI:
    def __init__(self):
        self.comparator = TTSComparator()
    
    def compare(self, reference_audio: str, synth_audios: dict, text: str) -> dict:
        results = self.comparator.compare_systems(
            reference_audio=reference_audio,
            synth_audio_dict=synth_audios,
            reference_text=text
        )
        
        winner = self.comparator.get_winner(results, 'PESQ')
        
        return {
            'results': results,
            'winner': winner,
            'status': 'success'
        }

# Использование
api = TTSComparisonAPI()
result = api.compare(
    reference_audio="reference.wav",
    synth_audios={'Silero': 'silero.wav', 'Yandex': 'yandex.wav'},
    text="Привет мир!"
)
```

#### API для нормализации громкости
```python
from src.volume_normalization.pipeline import VolumeNormalizationPipeline
import librosa

class VolumeNormalizationAPI:
    def __init__(self):
        self.pipeline = VolumeNormalizationPipeline()
    
    def normalize(self, audio_path: str) -> dict:
        audio, sr = librosa.load(audio_path, sr=16000)
        results = self.pipeline.process_with_analysis(audio, visualize=False)
        
        return {
            'original_metrics': results['metrics_original'],
            'final_metrics': results['metrics_final'],
            'status': 'success'
        }

# Использование
api = VolumeNormalizationAPI()
result = api.normalize("audio.wav")
print(result)
```

## Результаты

После запуска примеров вы получите:

1. **Графики** в `notebooks/images/`:
   - `mfcc_visualization.png` - MFCC спектрограмма
   - `tts_comparison.png` - Сравнение TTS систем
   - `normalization_plot.png` - Результаты нормализации

2. **Отчеты** в `data/results/`:
   - `comparison_report.html` - HTML отчет о сравнении TTS
   - `comparison_report.txt` - Текстовый отчет
   - `normalization_report.txt` - Отчет о нормализации

3. **Обработанные аудио** в `data/processed/`:
   - `normalized.wav` - Нормализованное аудио

## Дополнительные возможности

### Визуализация MFCC
```python
import librosa
import matplotlib.pyplot as plt

audio, sr = librosa.load("audio.wav", sr=16000)
mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)

plt.figure(figsize=(12, 6))
librosa.display.specshow(mfcc, x_axis='time')
plt.colorbar(format='%+2.0f')
plt.title('MFCC спектрограмма')
plt.tight_layout()
plt.show()
```

### Сравнение параметров обработки
```python
from src.volume_normalization.pipeline import VolumeNormalizationPipeline

params_list = [
    {'target_lufs': -16.0, 'compression_ratio': 3.0, 'name': 'Стандартный'},
    {'target_lufs': -18.0, 'compression_ratio': 2.5, 'name': 'Мягкий'},
    {'target_lufs': -14.0, 'compression_ratio': 4.0, 'name': 'Агрессивный'},
]

results_dict = {}

for params in params_list:
    pipeline = VolumeNormalizationPipeline(
        target_lufs=params['target_lufs'],
        compression_ratio=params['compression_ratio']
    )
    
    processed = pipeline.process(audio)
    results_dict[params['name']] = processed
```

## Рекомендации

### Для разработки:
1. Используйте Jupyter ноутбуки для экспериментов
2. Сохраняйте промежуточные результаты
3. Экспериментируйте с параметрами

### Для продакшена:
1. Используйте скрипты для автоматизации
2. Сохраняйте отчеты и графики
3. Настройте логирование

### Для интеграции:
1. Используйте API классы
2. Обрабатывайте исключения
3. Добавьте валидацию входных данных

## Поддержка

Если у вас возникли вопросы или проблемы:
1. Проверьте документацию в `README.md`
2. Изучите примеры в `examples/`
3. Посмотрите Jupyter ноутбуки в `notebooks/`
4. Создайте issue в репозитории

## Дальнейшие шаги

1. **Изучите документацию** - `README.md` и `PROJECT_INFO.md`
2. **Запустите примеры** - `examples/quick_start.py`
3. **Экспериментируйте** - Jupyter ноутбуки
4. **Интегрируйте** - используйте API классы
5. **Разрабатывайте** - добавляйте новые функции

Удачи в использовании системы анализа речи!
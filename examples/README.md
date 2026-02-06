# Примеры использования системы анализа речи

## 1. Определение языка речи

### Использование предобученной модели

```bash
# Определение языка для одного аудиофайла
python scripts/run_detection.py --input audio.wav --pretrained

# С использованием токена HuggingFace
python scripts/run_detection.py --input audio.wav --pretrained --token YOUR_HF_TOKEN
```

### Использование кастомной модели

```bash
# Определение языка с обученной моделью
python scripts/run_detection.py --input audio.wav --model models/language_model.pkl
```

### Пример в Python

```python
from src.language_detection.pretrained_model import PretrainedLanguageModel

# Инициализация модели
model = PretrainedLanguageModel()

# Определение языка
language, confidence = model.detect("audio.wav")
print(f"Язык: {language}, Уверенность: {confidence:.2%}")
```

## 2. Сравнение TTS систем

### Сравнение Silero и Yandex

```bash
# Базовое сравнение
python scripts/run_comparison.py \
    --reference reference.wav \
    --silero silero.wav \
    --yandex yandex.wav \
    --text "Привет мир!"

# С сохранением результатов
python scripts/run_comparison.py \
    --reference reference.wav \
    --silero silero.wav \
    --yandex yandex.wav \
    --text "Привет мир!" \
    --output results/
```

### Пример в Python

```python
from src.tts_comparison.comparator import TTSComparator

# Инициализация компаратора
comparator = TTSComparator()

# Сравнение систем
results = comparator.compare_systems(
    reference_audio="reference.wav",
    synth_audio_dict={
        'Silero TTS': 'silero.wav',
        'Yandex SpeechKit': 'yandex.wav'
    },
    reference_text="Привет мир!"
)

# Визуализация
comparator.plot_comparison(results, "comparison.png")

# Генерация отчета
comparator.generate_comparison_report(results, "report.html", "Привет мир!")
```

## 3. Нормализация громкости

### Базовая нормализация

```bash
# Нормализация аудио
python scripts/run_normalization.py \
    --input audio.wav \
    --output normalized.wav
```

### Нормализация с кастомными параметрами

```bash
# Нормализация с другими параметрами
python scripts/run_normalization.py \
    --input audio.wav \
    --output normalized.wav \
    --target-lufs -18.0 \
    --compression 4.0 \
    --threshold -20.0
```

### Пример в Python

```python
from src.volume_normalization.pipeline import VolumeNormalizationPipeline
import librosa

# Загрузка аудио
audio, sr = librosa.load("audio.wav", sr=16000)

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
    output_audio_path="normalized.wav",
    output_report_path="report.txt"
)
```

## 4. Использование Jupyter Notebook

### Запуск ноутбуков

```bash
# Запуск Jupyter
jupyter notebook

# После запуска откройте нужный ноутбук:
# - notebooks/01_language_detection.ipynb
# - notebooks/02_tts_comparison.ipynb
# - notebooks/03_volume_normalization.ipynb
```

### Примеры из ноутбуков

#### Определение языка

```python
from src.language_detection.mfcc_extractor import MFCCExtractor
from src.language_detection.pretrained_model import PretrainedLanguageModel

# Извлечение MFCC
extractor = MFCCExtractor()
mfcc_features = extractor.extract("audio.wav")

# Определение языка
model = PretrainedLanguageModel()
language, confidence = model.detect("audio.wav")
```

#### Сравнение TTS

```python
from src.tts_comparison.audio_loader import AudioLoader
from src.tts_comparison.metrics_calculator import MetricsCalculator

# Загрузка аудио
loader = AudioLoader()
ref_audio = loader.load("reference.wav")
synth_audio = loader.load("synth.wav")

# Вычисление метрик
calculator = MetricsCalculator()
metrics = calculator.calculate_all_metrics(
    ref_audio=ref_audio,
    synth_audio=synth_audio,
    ref_text="Текст"
)
```

#### Нормализация громкости

```python
from src.volume_normalization.analyzer import DynamicRangeAnalyzer
from src.volume_normalization.pipeline import VolumeNormalizationPipeline

# Анализ динамического диапазона
analyzer = DynamicRangeAnalyzer()
metrics = analyzer.analyze(audio)

# Нормализация
pipeline = VolumeNormalizationPipeline()
results = pipeline.process_with_analysis(audio, visualize=True)
```

## 5. Пакетная обработка

### Пакетное определение языка

```python
from src.language_detection.pretrained_model import PretrainedLanguageModel

model = PretrainedLanguageModel()

audio_files = [
    "japanese.wav",
    "french.wav",
    "russian.wav",
    "german.wav",
    "spanish.wav"
]

results = model.detect_batch(audio_files)

for file, (lang, conf) in zip(audio_files, results):
    print(f"{file}: {lang} ({conf:.2%})")
```

### Пакетное сравнение TTS

```python
from src.tts_comparison.comparator import TTSComparator

comparator = TTSComparator()

reference_audios = ["ref1.wav", "ref2.wav", "ref3.wav"]
synth_audios_dict = {
    'Silero': ['silero1.wav', 'silero2.wav', 'silero3.wav'],
    'Yandex': ['yandex1.wav', 'yandex2.wav', 'yandex3.wav']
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

## 6. Интеграция в проекты

### API для определения языка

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

### API для сравнения TTS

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
        
        # Определение победителя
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

### API для нормализации громкости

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

## 7. Дополнительные примеры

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
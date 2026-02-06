# Графики системы анализа речи

Эта директория содержит примеры графиков, которые генерируются при использовании системы анализа речи.

## 1. MFCC визуализация

**Файл:** `mfcc_visualization.png`

**Описание:** Спектрограмма MFCC признаков для аудиофайла.

**Пример:**
```
[График MFCC спектрограммы]
- По оси X: время (секунды)
- По оси Y: коэффициенты MFCC (0-12)
- Цвет: амплитуда (dB)
```

**Генерация:**
```python
from src.language_detection.mfcc_extractor import MFCCExtractor
import matplotlib.pyplot as plt

extractor = MFCCExtractor()
mfcc = extractor.extract("audio.wav")

plt.figure(figsize=(12, 6))
plt.imshow(mfcc, aspect='auto', origin='lower', cmap='viridis')
plt.colorbar(label='Amplitude (dB)')
plt.title('MFCC Spectrogram')
plt.xlabel('Time (frames)')
plt.ylabel('MFCC Coefficients')
plt.tight_layout()
plt.savefig('docs/images/mfcc_visualization.png', dpi=300)
```

## 2. Сравнение TTS систем

### 2.1. Сравнительные метрики

**Файл:** `tts_comparison_metrics.png`

**Описание:** Столбчатые диаграммы сравнения метрик TTS систем.

**Пример:**
```
[График сравнения метрик]
- PESQ: Silero (2.85) vs Yandex (3.12)
- STOI: Silero (0.78) vs Yandex (0.82)
- MCD: Silero (8.45) vs Yandex (7.23)
- SpeakerSimilarity: Silero (0.65) vs Yandex (0.71)
- PronunciationAccuracy: Silero (0.88) vs Yandex (0.91)
```

**Генерация:**
```python
from src.tts_comparison.visualizer import TTSVisualizer

visualizer = TTSVisualizer()
visualizer.plot_comparison(silero_metrics, yandex_metrics)
plt.savefig('docs/images/tts_comparison_metrics.png', dpi=300)
```

### 2.2. Сводная таблица

**Файл:** `tts_comparison_table.png`

**Описание:** Таблица сравнения всех метрик с выделением победителя.

**Генерация:**
```python
visualizer.plot_comparison_table(results)
plt.savefig('docs/images/tts_comparison_table.png', dpi=300)
```

## 3. Нормализация громкости

### 3.1. Сравнение сигнала

**Файл:** `volume_normalization.png`

**Описание:** Визуализация аудиосигнала до и после обработки.

**Пример:**
```
[График сравнения сигналов]
- Исходный сигнал (синий)
- После компрессии (оранжевый)
- После нормализации (зеленый)
```

**Генерация:**
```python
from src.volume_normalization.visualizer import VolumeVisualizer

visualizer = VolumeVisualizer()
visualizer.plot_results(original_audio, processed_audio, original_metrics, final_metrics)
plt.savefig('docs/images/volume_normalization.png', dpi=300)
```

### 3.2. Метрики громкости

**Файл:** `volume_metrics.png`

**Описание:** Изменение метрик громкости на этапах обработки.

**Пример:**
```
[График метрик громкости]
- LUFS: -22.5 → -19.8 → -16.0
- Динамический диапазон: 28.3 → 15.2 → 15.2 дБ
- Пиковый уровень: -3.2 → -3.2 → -3.2 дБ
```

**Генерация:**
```python
visualizer.plot_metrics_comparison(original_metrics, compressed_metrics, normalized_metrics)
plt.savefig('docs/images/volume_metrics.png', dpi=300)
```

## 4. Распределение амплитуд

**Файл:** `amplitude_distribution.png`

**Описание:** Гистограмма распределения амплитуд аудиосигнала.

**Генерация:**
```python
import numpy as np
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.hist(audio, bins=100, alpha=0.7, color='blue', edgecolor='black')
plt.title('Распределение амплитуд аудиосигнала')
plt.xlabel('Амплитуда')
plt.ylabel('Частота')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/images/amplitude_distribution.png', dpi=300)
```

## 5. Сравнение параметров обработки

**Файл:** `parameter_comparison.png`

**Описание:** Сравнение результатов обработки с разными параметрами.

**Генерация:**
```python
from src.volume_normalization.pipeline import VolumeNormalizationPipeline

params_list = [
    {'target_lufs': -16.0, 'compression_ratio': 3.0, 'name': 'Стандартный'},
    {'target_lufs': -18.0, 'compression_ratio': 2.5, 'name': 'Мягкий'},
    {'target_lufs': -14.0, 'compression_ratio': 4.0, 'name': 'Агрессивный'},
]

results = []
for params in params_list:
    pipeline = VolumeNormalizationPipeline(**params)
    processed = pipeline.process(audio)
    results.append(processed)

# Визуализация сравнения
plt.figure(figsize=(12, 6))
for i, (result, params) in enumerate(zip(results, params_list)):
    plt.plot(result, label=f"{params['name']} (LUFS={params['target_lufs']})")
plt.title('Сравнение параметров обработки')
plt.xlabel('Время (сэмплы)')
plt.ylabel('Амплитуда')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('docs/images/parameter_comparison.png', dpi=300)
```

## 6. Сравнение временных областей

**Файл:** `time_domain_comparison.png`

**Описание:** Сравнение временных областей исходного и обработанного сигналов.

**Генерация:**
```python
plt.figure(figsize=(14, 8))

# Исходный сигнал
plt.subplot(3, 1, 1)
plt.plot(original_audio, color='blue', alpha=0.7)
plt.title('Исходный сигнал')
plt.ylabel('Амплитуда')
plt.grid(True, alpha=0.3)

# После компрессии
plt.subplot(3, 1, 2)
plt.plot(compressed_audio, color='orange', alpha=0.7)
plt.title('После компрессии')
plt.ylabel('Амплитуда')
plt.grid(True, alpha=0.3)

# После нормализации
plt.subplot(3, 1, 3)
plt.plot(normalized_audio, color='green', alpha=0.7)
plt.title('После нормализации')
plt.xlabel('Время (сэмплы)')
plt.ylabel('Амплитуда')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('docs/images/time_domain_comparison.png', dpi=300)
```

## 7. Спектрограмма

**Файл:** `spectrogram.png`

**Описание:** Спектрограмма аудиосигнала.

**Генерация:**
```python
import librosa
import matplotlib.pyplot as plt

audio, sr = librosa.load("audio.wav", sr=16000)
spectrogram = librosa.stft(audio)
spectrogram_db = librosa.amplitude_to_db(abs(spectrogram))

plt.figure(figsize=(12, 6))
librosa.display.specshow(spectrogram_db, sr=sr, x_axis='time', y_axis='log')
plt.colorbar(format='%+2.0f dB')
plt.title('Спектрограмма аудиосигнала')
plt.tight_layout()
plt.savefig('docs/images/spectrogram.png', dpi=300)
```

## Автоматическая генерация графиков

Все графики автоматически генерируются при использовании Jupyter ноутбуков:

```bash
# Запуск Jupyter
jupyter notebook

# Открытие ноутбуков:
# - notebooks/01_language_detection.ipynb
# - notebooks/02_tts_comparison.ipynb
# - notebooks/03_volume_normalization.ipynb
```

## Форматы файлов

- **PNG** - Основной формат для графиков (рекомендуется)
- **SVG** - Векторный формат для публикаций
- **PDF** - Для высокого качества печати

## Рекомендации

1. **Разрешение:** Используйте DPI 300 для публикаций
2. **Размер:** 1200x800 пикселей для стандартных графиков
3. **Цветовая схема:** Используйте цветовые палитры, которые хорошо воспринимаются при цветовой слепоте
4. **Шрифты:** Минимум 12pt для заголовков, 10pt для меток осей

## Примеры использования в README

В README.md можно добавить:

```markdown
## Графики

### MFCC визуализация
![MFCC](docs/images/mfcc_visualization.png)

### Сравнение TTS систем
![TTS Comparison](docs/images/tts_comparison_metrics.png)

### Нормализация громкости
![Volume Normalization](docs/images/volume_normalization.png)
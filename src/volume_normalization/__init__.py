"""
Модуль нормализации громкости речи

Предоставляет классы для:
- Анализа динамического диапазона
- Компрессии/экспандирования сигнала
- Нормализации уровня громкости
- Визуализации результатов обработки
"""

__version__ = "1.0.0"

from .analyzer import DynamicRangeAnalyzer
from .compressor import AudioCompressor
from .normalizer import LevelNormalizer
from .visualizer import VolumeVisualizer
from .pipeline import VolumeNormalizationPipeline

__all__ = [
    "DynamicRangeAnalyzer",
    "AudioCompressor",
    "LevelNormalizer",
    "VolumeVisualizer",
    "VolumeNormalizationPipeline",
]
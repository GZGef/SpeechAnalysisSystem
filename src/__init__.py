"""
Система автоматического анализа и обработки речи

Основные модули:
- language_detection: Определение языка речи
- tts_comparison: Сравнение качества TTS систем
- volume_normalization: Нормализация громкости речи
"""

__version__ = "1.0.0"
__author__ = "Speech Analysis System Team"

from src.language_detection.detector import LanguageDetector
from src.tts_comparison.comparator import TTSComparator
from src.volume_normalization.pipeline import VolumeNormalizationPipeline

__all__ = [
    "LanguageDetector",
    "TTSComparator",
    "VolumeNormalizationPipeline",
]
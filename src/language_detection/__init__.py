"""
Модуль определения языка речи

Предоставляет классы для:
- Извлекции MFCC признаков
- Классификации языка
- Использования предобученных моделей
"""

__version__ = "1.0.0"

from .detector import LanguageDetector
from .mfcc_extractor import MFCCExtractor
from .pretrained_model import PretrainedLanguageModel

__all__ = [
    "LanguageDetector",
    "MFCCExtractor",
    "PretrainedLanguageModel",
]
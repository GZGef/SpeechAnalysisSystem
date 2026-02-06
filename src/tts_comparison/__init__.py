"""
Модуль сравнения качества систем синтеза речи (TTS)

Предоставляет классы для:
- Загрузки и обработки аудиофайлов
- Вычисления метрик качества
- Сравнения TTS систем
- Визуализации результатов
- Генерации отчетов
"""

__version__ = "1.0.0"

from .comparator import TTSComparator
from .audio_loader import AudioLoader
from .metrics_calculator import MetricsCalculator
from .visualizer import TTSVisualizer
from .reporter import ReportGenerator

__all__ = [
    "TTSComparator",
    "AudioLoader",
    "MetricsCalculator",
    "TTSVisualizer",
    "ReportGenerator",
]
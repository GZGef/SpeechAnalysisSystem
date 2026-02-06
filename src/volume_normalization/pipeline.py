"""
Модуль пайплайна нормализации громкости
"""

import numpy as np
from typing import Optional, Dict
from .analyzer import DynamicRangeAnalyzer
from .compressor import AudioCompressor
from .normalizer import LevelNormalizer
from .visualizer import VolumeVisualizer


class VolumeNormalizationPipeline:
    """
    Класс для полного пайплайна нормализации громкости речи.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        target_lufs: float = -16.0,
        compression_ratio: float = 3.0,
        threshold_db: float = -24.0,
        attack_ms: float = 10.0,
        release_ms: float = 150.0
    ):
        """
        Инициализация пайплайна нормализации.

        Args:
            sample_rate: Частота дискретизации в Гц
            target_lufs: Целевой уровень LUFS
            compression_ratio: Коэффициент компрессии
            threshold_db: Порог срабатывания компрессии в дБ
            attack_ms: Время атаки компрессии в мс
            release_ms: Время восстановления компрессии в мс
        """
        self.sample_rate = sample_rate
        self.target_lufs = target_lufs
        self.compression_ratio = compression_ratio
        self.threshold_db = threshold_db
        self.attack_ms = attack_ms
        self.release_ms = release_ms

        # Инициализация компонентов
        self.analyzer = DynamicRangeAnalyzer(sample_rate)
        self.compressor = AudioCompressor(
            sample_rate=sample_rate,
            compression_ratio=compression_ratio,
            threshold_db=threshold_db,
            attack_ms=attack_ms,
            release_ms=release_ms
        )
        self.normalizer = LevelNormalizer(sample_rate, target_lufs)
        self.visualizer = VolumeVisualizer()

    def process(self, audio: np.ndarray) -> np.ndarray:
        """
        Полная обработка аудио: анализ -> компрессия -> нормализация.

        Args:
            audio: Исходный аудио сигнал

        Returns:
            Обработанный аудио сигнал
        """
        # 1. Компрессия
        compressed = self.compressor.apply(audio)

        # 2. Нормализация
        normalized = self.normalizer.normalize(compressed)

        return normalized

    def process_with_analysis(
        self,
        audio: np.ndarray,
        visualize: bool = True,
        output_path: Optional[str] = None
    ) -> Dict[str, any]:
        """
        Обработка аудио с полным анализом и визуализацией.

        Args:
            audio: Исходный аудио сигнал
            visualize: Визуализировать результаты
            output_path: Путь для сохранения графика

        Returns:
            Словарь с результатами обработки
        """
        # Анализ исходного аудио
        original_metrics = self.analyzer.analyze(audio)

        # Компрессия
        compressed = self.compressor.apply(audio)
        compressed_metrics = self.analyzer.analyze(compressed)

        # Нормализация
        normalized = self.normalizer.normalize(compressed)
        final_metrics = self.analyzer.analyze(normalized)

        # Подготовка результатов
        results = {
            'audio_original': audio,
            'audio_compressed': compressed,
            'audio_normalized': normalized,
            'metrics_original': original_metrics,
            'metrics_compressed': compressed_metrics,
            'metrics_final': final_metrics,
            'processing_params': {
                'sample_rate': self.sample_rate,
                'compression_ratio': self.compression_ratio,
                'threshold_db': self.threshold_db,
                'attack_ms': self.attack_ms,
                'release_ms': self.release_ms,
                'target_lufs': self.target_lufs
            }
        }

        # Визуализация
        if visualize:
            self.visualizer.plot_results(
                audio_original=audio,
                audio_processed=normalized,
                metrics_original=original_metrics,
                metrics_processed=final_metrics,
                sample_rate=self.sample_rate,
                processing_params=results['processing_params'],
                output_path=output_path
            )

        return results

    def get_summary(self, audio: np.ndarray) -> str:
        """
        Получение текстовой сводки обработки.

        Args:
            audio: Исходный аудио сигнал

        Returns:
            Текстовая сводка
        """
        # Анализ исходного аудио
        original_metrics = self.analyzer.analyze(audio)

        # Обработка
        processed = self.process(audio)
        processed_metrics = self.analyzer.analyze(processed)

        # Формирование сводки
        summary = []
        summary.append("=" * 60)
        summary.append("ОТЧЕТ О НОРМАЛИЗАЦИИ ГРОМКОСТИ")
        summary.append("=" * 60)
        summary.append("")
        summary.append("Параметры обработки:")
        summary.append(f"  Частота дискретизации: {self.sample_rate} Гц")
        summary.append(f"  Коэффициент компрессии: {self.compression_ratio}:1")
        summary.append(f"  Порог компрессии: {self.threshold_db} дБ")
        summary.append(f"  Целевой уровень LUFS: {self.target_lufs} LUFS")
        summary.append("")
        summary.append("Исходное аудио:")
        summary.append(f"  RMS уровень: {original_metrics['rms_db']:.2f} дБ")
        summary.append(f"  Пиковый уровень: {original_metrics['peak_db']:.2f} дБ")
        summary.append(f"  Динамический диапазон: {original_metrics['dynamic_range']:.2f} дБ")
        summary.append(f"  Громкость (LUFS): {original_metrics['lufs']:.2f} LUFS")
        summary.append("")
        summary.append("После обработки:")
        summary.append(f"  RMS уровень: {processed_metrics['rms_db']:.2f} дБ")
        summary.append(f"  Пиковый уровень: {processed_metrics['peak_db']:.2f} дБ")
        summary.append(f"  Динамический диапазон: {processed_metrics['dynamic_range']:.2f} дБ")
        summary.append(f"  Громкость (LUFS): {processed_metrics['lufs']:.2f} LUFS")
        summary.append("")
        summary.append("Изменения:")
        summary.append(f"  Изменение LUFS: {processed_metrics['lufs'] - original_metrics['lufs']:.2f} LUFS")
        summary.append(f"  Изменение динамического диапазона: {processed_metrics['dynamic_range'] - original_metrics['dynamic_range']:.2f} дБ")
        summary.append("")
        summary.append("=" * 60)

        return "\n".join(summary)

    def save_results(
        self,
        audio: np.ndarray,
        output_audio_path: str,
        output_report_path: Optional[str] = None
    ) -> None:
        """
        Сохранение результатов обработки.

        Args:
            audio: Исходный аудио сигнал
            output_audio_path: Путь для сохранения обработанного аудио
            output_report_path: Путь для сохранения отчета (опционально)
        """
        import soundfile as sf

        # Обработка
        processed = self.process(audio)

        # Сохранение аудио
        sf.write(output_audio_path, processed, self.sample_rate)
        print(f"Обработанное аудио сохранено: {output_audio_path}")

        # Сохранение отчета
        if output_report_path:
            summary = self.get_summary(audio)
            with open(output_report_path, 'w', encoding='utf-8') as f:
                f.write(summary)
            print(f"Отчет сохранен: {output_report_path}")
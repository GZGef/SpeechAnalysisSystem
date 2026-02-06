"""
Модуль анализа динамического диапазона аудио
"""

import numpy as np
from scipy import signal
from typing import Dict


class DynamicRangeAnalyzer:
    """
    Класс для анализа динамического диапазона аудио сигнала.
    """

    def __init__(self, sample_rate: int = 16000):
        """
        Инициализация анализатора.

        Args:
            sample_rate: Частота дискретизации в Гц
        """
        self.sample_rate = sample_rate

    def analyze(self, audio: np.ndarray) -> Dict[str, float]:
        """
        Полный анализ динамического диапазона.

        Args:
            audio: Аудио сигнал

        Returns:
            Словарь с метриками анализа
        """
        # Расчет RMS уровня
        rms = np.sqrt(np.mean(audio**2))
        rms_db = 20 * np.log10(max(rms, 1e-9))

        # Расчет пикового уровня
        peak = np.max(np.abs(audio))
        peak_db = 20 * np.log10(max(peak, 1e-9))

        # Расчет пик-фактора
        crest_factor = peak_db - rms_db

        # Расчет LUFS
        lufs = self._calculate_lufs(audio)

        # Динамический диапазон
        dynamic_range = peak_db - rms_db

        return {
            'rms_db': float(rms_db),
            'peak_db': float(peak_db),
            'crest_factor': float(crest_factor),
            'lufs': float(lufs),
            'dynamic_range': float(dynamic_range),
            'rms': float(rms),
            'peak': float(peak)
        }

    def _validate_frequencies(self, low_freq: float, high_freq: float) -> tuple:
        """
        Проверка частот для фильтрации.

        Args:
            low_freq: Нижняя частота
            high_freq: Верхняя частота

        Returns:
            Кортеж (low_freq, high_freq)
        """
        nyquist = self.sample_rate / 2

        if low_freq <= 0:
            low_freq = 20.0
        if high_freq >= nyquist:
            high_freq = nyquist * 0.9
        if low_freq >= high_freq:
            low_freq = high_freq * 0.1

        return low_freq, high_freq

    def _calculate_lufs(self, audio: np.ndarray) -> float:
        """
        Расчет громкости в LUFS.

        Args:
            audio: Аудио сигнал

        Returns:
            Значение LUFS
        """
        # Определение частот для K-фильтра
        if self.sample_rate >= 44100:
            low_freq = 38.0
            high_freq = 10000.0
        else:
            low_freq = 38.0
            high_freq = self.sample_rate * 0.45

        low_freq, high_freq = self._validate_frequencies(low_freq, high_freq)
        nyquist = self.sample_rate / 2

        try:
            # Фильтрация
            low_b, low_a = signal.butter(2, low_freq / nyquist, btype='high')
            high_b, high_a = signal.butter(2, high_freq / nyquist, btype='low')

            filtered = signal.filtfilt(low_b, low_a, audio)
            filtered = signal.filtfilt(high_b, high_a, filtered)
        except:
            filtered = audio.copy()

        # Расчет LUFS по блокам
        block_loudness = []
        samples_per_block = int(self.sample_rate)

        for i in range(0, len(filtered), samples_per_block):
            block = filtered[i:i + samples_per_block]
            if len(block) < samples_per_block // 2:
                continue

            rms = np.sqrt(np.mean(block**2))
            loudness = -0.691 + 10 * np.log10(max(rms**2, 1e-12))
            block_loudness.append(loudness)

        return float(np.median(block_loudness)) if block_loudness else -100.0

    def get_summary(self, audio: np.ndarray) -> str:
        """
        Получение текстового сводки анализа.

        Args:
            audio: Аудио сигнал

        Returns:
            Текстовая сводка
        """
        metrics = self.analyze(audio)

        summary = []
        summary.append("=== Анализ динамического диапазона ===")
        summary.append(f"RMS уровень: {metrics['rms_db']:.2f} дБ")
        summary.append(f"Пиковый уровень: {metrics['peak_db']:.2f} дБ")
        summary.append(f"Динамический диапазон: {metrics['dynamic_range']:.2f} дБ")
        summary.append(f"Громкость (LUFS): {metrics['lufs']:.2f} LUFS")
        summary.append(f"Пик-фактор: {metrics['crest_factor']:.2f} дБ")

        return "\n".join(summary)
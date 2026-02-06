"""
Модуль нормализации уровня громкости
"""

import numpy as np
from typing import Optional
from .analyzer import DynamicRangeAnalyzer


class LevelNormalizer:
    """
    Класс для нормализации уровня громкости аудио.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        target_lufs: float = -16.0
    ):
        """
        Инициализация нормализатора.

        Args:
            sample_rate: Частота дискретизации в Гц
            target_lufs: Целевой уровень LUFS
        """
        self.sample_rate = sample_rate
        self.target_lufs = target_lufs
        self.analyzer = DynamicRangeAnalyzer(sample_rate)

    def normalize(self, audio: np.ndarray, target_lufs: Optional[float] = None) -> np.ndarray:
        """
        Нормализация аудио до целевого уровня LUFS.

        Args:
            audio: Исходный аудио сигнал
            target_lufs: Целевой уровень LUFS (если None, используется self.target_lufs)

        Returns:
            Нормализованный аудио сигнал
        """
        if target_lufs is None:
            target_lufs = self.target_lufs

        # Расчет текущей громкости
        current_lufs = self.analyzer._calculate_lufs(audio)

        # Расчет необходимого усиления
        gain_db = target_lufs - current_lufs
        gain_linear = 10**(gain_db / 20)

        # Применение усиления
        normalized = audio * gain_linear

        # Ограничение для предотвращения клиппинга
        max_val = np.max(np.abs(normalized))
        if max_val > 0.99:
            normalized = normalized * (0.99 / max_val)

        return normalized

    def normalize_to_peak(
        self,
        audio: np.ndarray,
        target_peak_db: float = -1.0
    ) -> np.ndarray:
        """
        Нормализация аудио до целевого пикового уровня.

        Args:
            audio: Исходный аудио сигнал
            target_peak_db: Целевой пиковый уровень в дБ

        Returns:
            Нормализованный аудио сигнал
        """
        # Расчет текущего пикового уровня
        peak = np.max(np.abs(audio))
        peak_db = 20 * np.log10(max(peak, 1e-9))

        # Расчет необходимого усиления
        gain_db = target_peak_db - peak_db
        gain_linear = 10**(gain_db / 20)

        # Применение усиления
        normalized = audio * gain_linear

        return normalized

    def get_normalization_info(
        self,
        audio: np.ndarray,
        target_lufs: Optional[float] = None
    ) -> dict:
        """
        Получение информации о нормализации.

        Args:
            audio: Аудио сигнал
            target_lufs: Целевой уровень LUFS

        Returns:
            Словарь с информацией
        """
        if target_lufs is None:
            target_lufs = self.target_lufs

        current_lufs = self.analyzer._calculate_lufs(audio)
        gain_db = target_lufs - current_lufs

        return {
            'current_lufs': float(current_lufs),
            'target_lufs': float(target_lufs),
            'gain_db': float(gain_db),
            'gain_linear': float(10**(gain_db / 20))
        }
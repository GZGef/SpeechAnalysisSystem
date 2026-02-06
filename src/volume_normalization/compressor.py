"""
Модуль компрессии/экспандирования аудио сигнала
"""

import numpy as np
from typing import Optional


class AudioCompressor:
    """
    Класс для динамической компрессии/экспандирования аудио.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        compression_ratio: float = 3.0,
        threshold_db: float = -24.0,
        attack_ms: float = 10.0,
        release_ms: float = 100.0
    ):
        """
        Инициализация компрессора.

        Args:
            sample_rate: Частота дискретизации в Гц
            compression_ratio: Коэффициент компрессии
            threshold_db: Порог срабатывания в дБ
            attack_ms: Время атаки в мс
            release_ms: Время восстановления в мс
        """
        self.sample_rate = sample_rate
        self.compression_ratio = compression_ratio
        self.threshold_db = threshold_db
        self.attack_ms = attack_ms
        self.release_ms = release_ms

        # Расчет коэффициентов
        self.attack_coeff = np.exp(-1.0 / (self.sample_rate * self.attack_ms / 1000.0))
        self.release_coeff = np.exp(-1.0 / (self.sample_rate * self.release_ms / 1000.0))

    def apply(self, audio: np.ndarray) -> np.ndarray:
        """
        Применение компрессии к аудио сигналу.

        Args:
            audio: Исходный аудио сигнал

        Returns:
            Обработанный аудио сигнал
        """
        if self.compression_ratio <= 1.0:
            return audio.copy()

        compressed = np.zeros_like(audio)
        gain_reduction = 0.0
        envelope = 0.0

        for i, sample in enumerate(audio):
            # Расчет огибающей
            abs_sample = np.abs(sample)
            if abs_sample > envelope:
                envelope = envelope * self.attack_coeff + abs_sample * (1 - self.attack_coeff)
            else:
                envelope = envelope * self.release_coeff + abs_sample * (1 - self.release_coeff)

            # Преобразование в dB
            sample_db = 20 * np.log10(max(envelope, 1e-9))

            # Расчет коэффициента усиления
            if sample_db > self.threshold_db:
                gain_db = self.threshold_db + (sample_db - self.threshold_db) / self.compression_ratio
                gain_reduction = sample_db - gain_db
            else:
                gain_reduction = 0

            # Применение усиления
            gain_linear = 10**(-gain_reduction / 20)
            compressed[i] = sample * gain_linear

        return compressed

    def get_info(self) -> dict:
        """
        Получение информации о параметрах компрессии.

        Returns:
            Словарь с параметрами
        """
        return {
            'sample_rate': self.sample_rate,
            'compression_ratio': self.compression_ratio,
            'threshold_db': self.threshold_db,
            'attack_ms': self.attack_ms,
            'release_ms': self.release_ms
        }
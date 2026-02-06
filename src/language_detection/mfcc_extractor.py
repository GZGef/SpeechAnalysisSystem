"""
Модуль извлечения MFCC признаков из аудиофайлов
"""

import numpy as np
import librosa
from typing import Optional, Tuple


class MFCCExtractor:
    """
    Класс для извлечения MFCC (Mel-frequency cepstral coefficients) признаков
    из аудиофайлов для последующей классификации языка.
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mfcc: int = 13,
        t_fixed: Optional[int] = 62
    ):
        """
        Инициализация экстрактора MFCC.

        Args:
            sample_rate: Частота дискретизации в Гц
            n_mfcc: Количество MFCC коэффициентов
            t_fixed: Фиксированная длина по времени (в фреймах)
        """
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.t_fixed = t_fixed

    def extract(self, audio_path: str) -> np.ndarray:
        """
        Извлечение MFCC признаков из аудиофайла.

        Args:
            audio_path: Путь к аудиофайлу

        Returns:
            Вектор MFCC признаков (flatten)

        Raises:
            FileNotFoundError: Если файл не найден
            ValueError: Если аудио не может быть загружено
        """
        try:
            # Загрузка аудио
            signal, sr = librosa.load(audio_path, sr=self.sample_rate)

            # Извлечение MFCC
            mfcc = librosa.feature.mfcc(
                y=signal,
                sr=sr,
                n_mfcc=self.n_mfcc
            )

            # Ограничение длины если задано
            if self.t_fixed is not None:
                mfcc = mfcc[:, :self.t_fixed]

            # Преобразование в вектор
            return mfcc.flatten()

        except FileNotFoundError:
            raise FileNotFoundError(f"Аудиофайл не найден: {audio_path}")
        except Exception as e:
            raise ValueError(f"Ошибка при обработке аудио: {str(e)}")

    def get_mfcc_length(self, audio_path: str) -> int:
        """
        Получение длины MFCC по времени (количество фреймов).

        Args:
            audio_path: Путь к аудиофайлу

        Returns:
            Количество временных фреймов
        """
        try:
            signal, sr = librosa.load(audio_path, sr=self.sample_rate)
            mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=self.n_mfcc)
            return mfcc.shape[1]
        except Exception as e:
            raise ValueError(f"Ошибка при вычислении длины MFCC: {str(e)}")

    def extract_batch(self, audio_paths: list) -> np.ndarray:
        """
        Пакетное извлечение MFCC признаков из нескольких аудиофайлов.

        Args:
            audio_paths: Список путей к аудиофайлам

        Returns:
            Массив MFCC векторов (n_samples, n_features)
        """
        mfcc_vectors = []

        for path in audio_paths:
            try:
                mfcc_vec = self.extract(path)
                mfcc_vectors.append(mfcc_vec)
            except Exception as e:
                print(f"Ошибка при обработке {path}: {e}")
                continue

        return np.array(mfcc_vectors)
"""
Модуль загрузки и обработки аудиофайлов
"""

import os
import subprocess
import numpy as np
import librosa
import soundfile as sf
from typing import Optional, Tuple


class AudioLoader:
    """
    Класс для загрузки и обработки аудиофайлов.
    """

    def __init__(self, sample_rate: int = 16000):
        """
        Инициализация загрузчика аудио.

        Args:
            sample_rate: Целевая частота дискретизации в Гц
        """
        self.sample_rate = sample_rate

    def load(self, audio_path: str, normalize: bool = True) -> np.ndarray:
        """
        Загрузка аудиофайла.

        Args:
            audio_path: Путь к аудиофайлу
            normalize: Нормализовать аудио (делить на максимум)

        Returns:
            Аудио сигнал (numpy array)

        Raises:
            FileNotFoundError: Если файл не найден
            ValueError: Если аудио не может быть загружено
        """
        try:
            # Загрузка аудио
            audio, sr = librosa.load(audio_path, sr=self.sample_rate, mono=True)

            # Нормализация
            if normalize:
                max_val = np.max(np.abs(audio))
                if max_val > 0:
                    audio = audio / max_val

            return audio

        except FileNotFoundError:
            raise FileNotFoundError(f"Аудиофайл не найден: {audio_path}")
        except Exception as e:
            raise ValueError(f"Ошибка при загрузке аудио: {str(e)}")

    def convert_to_wav(
        self,
        input_path: str,
        output_path: str,
        sample_rate: int = 16000,
        channels: int = 1
    ) -> str:
        """
        Конвертация аудиофайла в WAV формат.

        Args:
            input_path: Путь к исходному файлу
            output_path: Путь к выходному WAV файлу
            sample_rate: Частота дискретизации
            channels: Количество каналов (1 - моно)

        Returns:
            Путь к конвертированному файлу

        Raises:
            RuntimeError: Если конвертация не удалась
        """
        try:
            cmd = [
                "ffmpeg",
                "-y",
                "-i", input_path,
                "-ar", str(sample_rate),
                "-ac", str(channels),
                "-c:a", "pcm_s16le",
                output_path
            ]

            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True
            )

            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg failed: {proc.stderr.strip()}")

            return output_path

        except FileNotFoundError:
            raise RuntimeError("ffmpeg не найден. Установите ffmpeg для конвертации аудио.")
        except Exception as e:
            raise RuntimeError(f"Ошибка при конвертации: {str(e)}")

    def resample(self, audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
        """
        Ресэмплинг аудио к целевой частоте дискретизации.

        Args:
            audio: Исходное аудио
            orig_sr: Исходная частота
            target_sr: Целевая частота

        Returns:
            Аудио с новой частотой
        """
        if orig_sr == target_sr:
            return audio

        return librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)

    def save(self, audio: np.ndarray, output_path: str, sample_rate: int = None) -> None:
        """
        Сохранение аудио в файл.

        Args:
            audio: Аудио сигнал
            output_path: Путь для сохранения
            sample_rate: Частота дискретизации (если None, используется self.sample_rate)
        """
        if sample_rate is None:
            sample_rate = self.sample_rate

        sf.write(output_path, audio, sample_rate)

    def get_duration(self, audio_path: str) -> float:
        """
        Получение длительности аудиофайла.

        Args:
            audio_path: Путь к аудиофайлу

        Returns:
            Длительность в секундах
        """
        try:
            info = sf.info(audio_path)
            return info.duration
        except Exception as e:
            raise ValueError(f"Ошибка при получении длительности: {str(e)}")

    def get_info(self, audio_path: str) -> dict:
        """
        Получение информации об аудиофайле.

        Args:
            audio_path: Путь к аудиофайлу

        Returns:
            Словарь с информацией
        """
        try:
            info = sf.info(audio_path)
            return {
                'samplerate': info.samplerate,
                'channels': info.channels,
                'duration': info.duration,
                'subtype': info.subtype,
                'format': info.format
            }
        except Exception as e:
            raise ValueError(f"Ошибка при получении информации: {str(e)}")
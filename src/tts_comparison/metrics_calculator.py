"""
Модуль вычисления метрик качества аудио
"""

import numpy as np
from typing import Dict, Tuple
from pesq import pesq
from pystoi import stoi
from pronouncing import phones_for_word
from Levenshtein import distance
import librosa


class MetricsCalculator:
    """
    Класс для вычисления различных метрик качества аудио.
    """

    def __init__(self, sample_rate: int = 16000):
        """
        Инициализация калькулятора метрик.

        Args:
            sample_rate: Частота дискретизации в Гц
        """
        self.sample_rate = sample_rate

    def calculate_pesq(self, ref_audio: np.ndarray, synth_audio: np.ndarray) -> float:
        """
        Вычисление PESQ (Perceptual Evaluation of Speech Quality).

        Args:
            ref_audio: Референсное аудио
            synth_audio: Синтезированное аудио

        Returns:
            Значение PESQ (0.0-4.5)
        """
        try:
            # Приведение к одинаковой длине
            min_len = min(len(ref_audio), len(synth_audio))
            ref_audio = ref_audio[:min_len]
            synth_audio = synth_audio[:min_len]

            if min_len == 0:
                return 0.0

            # PESQ требует 16000 Гц
            if self.sample_rate != 16000:
                ref_audio = librosa.resample(ref_audio, orig_sr=self.sample_rate, target_sr=16000)
                synth_audio = librosa.resample(synth_audio, orig_sr=self.sample_rate, target_sr=16000)

            score = pesq(16000, ref_audio, synth_audio, 'wb')
            return float(score)

        except Exception as e:
            print(f"PESQ ошибка: {e}")
            return 0.0

    def calculate_stoi(self, ref_audio: np.ndarray, synth_audio: np.ndarray) -> float:
        """
        Вычисление STOI (Short-Time Objective Intelligibility).

        Args:
            ref_audio: Референсное аудио
            synth_audio: Синтезированное аудио

        Returns:
            Значение STOI (0.0-1.0)
        """
        try:
            # Приведение к одинаковой длине
            min_len = min(len(ref_audio), len(synth_audio))
            ref_audio = ref_audio[:min_len]
            synth_audio = synth_audio[:min_len]

            if min_len == 0:
                return 0.0

            score = stoi(ref_audio, synth_audio, self.sample_rate, extended=False)
            return float(score)

        except Exception as e:
            print(f"STOI ошибка: {e}")
            return 0.0

    def calculate_mcd(self, ref_audio: np.ndarray, synth_audio: np.ndarray) -> float:
        """
        Вычисление MCD (Mel Cepstral Distortion).

        Args:
            ref_audio: Референсное аудио
            synth_audio: Синтезированное аудио

        Returns:
            Значение MCD (меньше = лучше)
        """
        try:
            # Извлечение MFCC
            ref_mfcc = librosa.feature.mfcc(y=ref_audio, sr=self.sample_rate, n_mfcc=13)
            synth_mfcc = librosa.feature.mfcc(y=synth_audio, sr=self.sample_rate, n_mfcc=13)

            # Выравнивание по времени
            min_frames = min(ref_mfcc.shape[1], synth_mfcc.shape[1])
            ref_mfcc = ref_mfcc[:, :min_frames]
            synth_mfcc = synth_mfcc[:, :min_frames]

            # Вычисление расстояния
            diff = ref_mfcc - synth_mfcc
            mcd = np.mean(np.sqrt(np.sum(diff ** 2, axis=0)))

            return float(mcd)

        except Exception as e:
            print(f"MCD ошибка: {e}")
            return float('inf')

    def calculate_speaker_similarity(self, ref_audio: np.ndarray, synth_audio: np.ndarray) -> float:
        """
        Вычисление сходства голосов через корреляцию Пирсона.

        Args:
            ref_audio: Референсное аудио
            synth_audio: Синтезированное аудио

        Returns:
            Значение корреляции (-1.0-1.0)
        """
        try:
            # Выравнивание длин
            min_len = min(len(ref_audio), len(synth_audio))
            ref_audio = ref_audio[:min_len]
            synth_audio = synth_audio[:min_len]

            if min_len == 0:
                return 0.0

            # Корреляция Пирсона
            correlation = np.corrcoef(ref_audio, synth_audio)[0, 1]
            return float(correlation) if not np.isnan(correlation) else 0.0

        except Exception as e:
            print(f"Speaker similarity ошибка: {e}")
            return 0.0

    def calculate_pronunciation_accuracy(
        self,
        ref_text: str,
        synth_text: str = None
    ) -> float:
        """
        Вычисление точности произношения по тексту.

        Args:
            ref_text: Референсный текст
            synth_text: Синтезированный текст (если None, используется ref_text)

        Returns:
            Значение точности (0.0-1.0)
        """
        if synth_text is None:
            synth_text = ref_text

        try:
            # Разбиваем текст на слова
            ref_words = ref_text.lower().split()
            synth_words = synth_text.lower().split()

            accuracies = []
            for ref_word, synth_word in zip(ref_words, synth_words):
                try:
                    # Получаем фонетические транскрипции
                    ref_phones = phones_for_word(ref_word)
                    synth_phones = phones_for_word(synth_word)

                    if ref_phones and synth_phones:
                        # Берем первую транскрипцию
                        ref_phone_str = ref_phones[0].replace(" ", "")
                        synth_phone_str = synth_phones[0].replace(" ", "")

                        # Расстояние Левенштейна
                        lev_dist = distance(ref_phone_str, synth_phone_str)
                        max_len = max(len(ref_phone_str), len(synth_phone_str))

                        # Точность для этого слова
                        word_acc = 1 - (lev_dist / max_len) if max_len > 0 else 0
                        accuracies.append(word_acc)
                except:
                    continue

            return float(np.mean(accuracies)) if accuracies else 0.0

        except Exception as e:
            print(f"Pronunciation accuracy ошибка: {e}")
            return 0.0

    def calculate_all_metrics(
        self,
        ref_audio: np.ndarray,
        synth_audio: np.ndarray,
        ref_text: str,
        synth_text: str = None
    ) -> Dict[str, float]:
        """
        Вычисление всех метрик качества.

        Args:
            ref_audio: Референсное аудио
            synth_audio: Синтезированное аудио
            ref_text: Референсный текст
            synth_text: Синтезированный текст (опционально)

        Returns:
            Словарь с метриками
        """
        if synth_text is None:
            synth_text = ref_text

        metrics = {
            'PESQ': self.calculate_pesq(ref_audio, synth_audio),
            'STOI': self.calculate_stoi(ref_audio, synth_audio),
            'MCD': self.calculate_mcd(ref_audio, synth_audio),
            'SpeakerSimilarity': self.calculate_speaker_similarity(ref_audio, synth_audio),
            'PronunciationAccuracy': self.calculate_pronunciation_accuracy(ref_text, synth_text)
        }

        return metrics
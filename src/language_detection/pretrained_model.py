"""
Модуль предобученной модели для определения языка
"""

import os
import torch
import numpy as np
from typing import Optional, Tuple
from speechbrain.pretrained import EncoderClassifier


class PretrainedLanguageModel:
    """
    Класс для использования предобученной модели SpeechBrain
    для определения языка речи.
    """

    def __init__(
        self,
        model_name: str = "speechbrain/lang-id-voxlingua107-ecapa",
        hf_token: Optional[str] = None
    ):
        """
        Инициализация предобученной модели.

        Args:
            model_name: Название модели на HuggingFace
            hf_token: Токен HuggingFace (опционально)
        """
        self.model_name = model_name
        self.hf_token = hf_token
        self.model = None
        self._load_model()

    def _load_model(self) -> None:
        """
        Загрузка предобученной модели.
        """
        try:
            # Установка токена если предоставлен
            if self.hf_token:
                os.environ["HF_TOKEN"] = self.hf_token

            # Загрузка модели
            self.model = EncoderClassifier.from_hparams(
                source=self.model_name,
                savedir="pretrained_model_lang_id"
            )
        except Exception as e:
            raise RuntimeError(f"Ошибка при загрузке модели: {str(e)}")

    def detect(self, audio_path: str) -> Tuple[str, float]:
        """
        Определение языка для аудиофайла.

        Args:
            audio_path: Путь к аудиофайлу

        Returns:
            Кортеж (язык, уверенность)
        """
        if self.model is None:
            raise RuntimeError("Модель не загружена")

        try:
            # Классификация
            out_prob, score, index, text_lab = self.model.classify_file(audio_path)

            # Извлечение результата
            predicted_lang = text_lab[0]
            confidence = torch.softmax(out_prob, dim=1).max().item()

            return str(predicted_lang), float(confidence)

        except Exception as e:
            raise RuntimeError(f"Ошибка при классификации: {str(e)}")

    def detect_batch(self, audio_paths: list) -> list:
        """
        Пакетное определение языка для нескольких аудиофайлов.

        Args:
            audio_paths: Список путей к аудиофайлам

        Returns:
            Список кортежей (язык, уверенность)
        """
        results = []

        for path in audio_paths:
            try:
                result = self.detect(path)
                results.append(result)
            except Exception as e:
                print(f"Ошибка при обработке {path}: {e}")
                results.append(("Unknown", 0.0))

        return results

    def get_model_info(self) -> dict:
        """
        Получение информации о модели.

        Returns:
            Словарь с информацией о модели
        """
        if self.model is None:
            raise RuntimeError("Модель не загружена")

        return {
            'model_name': self.model_name,
            'hparams': self.model.hparams,
            'device': str(next(self.model.parameters()).device)
        }
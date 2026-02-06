#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Скрипт для запуска определения языка речи

Пример использования:
    python run_detection.py --input audio.wav --model pretrained
    python run_detection.py --input audio.wav --train data/train.csv
"""

import argparse
import sys
import os

# Добавляем путь к src для импорта модулей
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.language_detection.detector import LanguageDetector
from src.language_detection.mfcc_extractor import MFCCExtractor
from src.language_detection.pretrained_model import PretrainedLanguageModel


def detect_with_pretrained(audio_path: str, hf_token: str = None):
    """
    Определение языка с использованием предобученной модели.

    Args:
        audio_path: Путь к аудиофайлу
        hf_token: Токен HuggingFace (опционально)
    """
    print("=" * 60)
    print("ОПРЕДЕЛЕНИЕ ЯЗЫКА (ПРЕДОБУЧЕННАЯ МОДЕЛЬ)")
    print("=" * 60)
    print(f"Аудиофайл: {audio_path}")
    print()

    try:
        # Инициализация модели
        print("Загрузка предобученной модели...")
        model = PretrainedLanguageModel(hf_token=hf_token)

        # Определение языка
        print("Классификация языка...")
        language, confidence = model.detect(audio_path)

        print()
        print("Результат:")
        print(f"  Определенный язык: {language}")
        print(f"  Уверенность: {confidence:.2%}")
        print()

        # Получение информации о модели
        info = model.get_model_info()
        print(f"Модель: {info['model_name']}")
        print(f"Устройство: {info['device']}")

        return language, confidence

    except Exception as e:
        print(f"Ошибка: {str(e)}")
        return None, 0.0


def detect_with_custom_model(audio_path: str, model_path: str = None):
    """
    Определение языка с использованием кастомной модели.

    Args:
        audio_path: Путь к аудиофайлу
        model_path: Путь к файлу модели (опционально)
    """
    print("=" * 60)
    print("ОПРЕДЕЛЕНИЕ ЯЗЫКА (КАСТОМНАЯ МОДЕЛЬ)")
    print("=" * 60)
    print(f"Аудиофайл: {audio_path}")
    print()

    try:
        # Инициализация экстрактора MFCC
        extractor = MFCCExtractor()

        # Инициализация детектора
        detector = LanguageDetector()

        # Загрузка модели если указан путь
        if model_path:
            print(f"Загрузка модели из {model_path}...")
            detector.load_model(model_path)
        else:
            print("Модель не загружена. Используйте --model для загрузки обученной модели.")
            return None, 0.0

        # Определение языка
        print("Классификация языка...")
        language, confidence = detector.detect_file(audio_path, extractor)

        print()
        print("Результат:")
        print(f"  Определенный язык: {language}")
        print(f"  Уверенность: {confidence:.2%}")

        return language, confidence

    except Exception as e:
        print(f"Ошибка: {str(e)}")
        return None, 0.0


def main():
    parser = argparse.ArgumentParser(
        description="Скрипт для определения языка речи",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  # Использование предобученной модели
  python run_detection.py --input audio.wav --pretrained

  # Использование предобученной модели с токеном
  python run_detection.py --input audio.wav --pretrained --token YOUR_HF_TOKEN

  # Использование кастомной модели
  python run_detection.py --input audio.wav --model model.pkl
        """
    )

    parser.add_argument(
        '--input',
        required=True,
        help='Путь к аудиофайлу для анализа'
    )

    parser.add_argument(
        '--pretrained',
        action='store_true',
        help='Использовать предобученную модель SpeechBrain'
    )

    parser.add_argument(
        '--model',
        type=str,
        help='Путь к файлу обученной модели (joblib)'
    )

    parser.add_argument(
        '--token',
        type=str,
        help='Токен HuggingFace (для предобученной модели)'
    )

    args = parser.parse_args()

    # Проверка существования файла
    if not os.path.exists(args.input):
        print(f"Ошибка: Файл {args.input} не найден")
        sys.exit(1)

    # Выбор метода определения
    if args.pretrained:
        detect_with_pretrained(args.input, args.token)
    elif args.model:
        detect_with_custom_model(args.input, args.model)
    else:
        print("Ошибка: Укажите --pretrained или --model")
        sys.exit(1)


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Пример создания тестовых данных для демонстрации системы

Этот скрипт создает простые тестовые аудиофайлы для демонстрации работы системы.
В реальном проекте используйте реальные аудиофайлы.
"""

import numpy as np
import soundfile as sf
import librosa


def create_test_audio(duration: float = 2.0, sample_rate: int = 16000, frequency: float = 440.0) -> np.ndarray:
    """
    Создание тестового аудиосигнала (синусоида).

    Args:
        duration: Длительность в секундах
        sample_rate: Частота дискретизации
        frequency: Частота в Гц

    Returns:
        Аудиосигнал
    """
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio = np.sin(2 * np.pi * frequency * t)
    return audio


def create_speech_like_audio(duration: float = 2.0, sample_rate: int = 16000) -> np.ndarray:
    """
    Создание аудио, похожего на речь (модулированная синусоида).

    Args:
        duration: Длительность в секундах
        sample_rate: Частота дискретизации

    Returns:
        Аудиосигнал
    """
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Базовый тон
    base_freq = 150.0
    audio = np.sin(2 * np.pi * base_freq * t)
    
    # Модуляция амплитуды (похоже на речь)
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 2 * t)
    audio *= envelope
    
    # Добавление гармоник
    for harmonic in [2, 3, 4]:
        harmonic_freq = base_freq * harmonic
        harmonic_audio = 0.1 * np.sin(2 * np.pi * harmonic_freq * t)
        audio += harmonic_audio
    
    # Нормализация
    audio = audio / np.max(np.abs(audio))
    
    return audio


def create_test_dataset():
    """
    Создание тестового набора данных для демонстрации.
    """
    print("=" * 60)
    print("СОЗДАНИЕ ТЕСТОВОГО НАБОРА ДАННЫХ")
    print("=" * 60)
    print()
    
    # Создание директории если нужно
    os.makedirs("data/raw", exist_ok=True)
    
    # 1. Создание референсного аудио (похожего на речь)
    print("1. Создание референсного аудио...")
    ref_audio = create_speech_like_audio(duration=2.0, sample_rate=16000)
    sf.write("data/raw/reference.wav", ref_audio, 16000)
    print(f"   Сохранено: data/raw/reference.wav")
    
    # 2. Создание аудио Silero TTS (с небольшими искажениями)
    print("2. Создание аудио Silero TTS...")
    silero_audio = create_speech_like_audio(duration=2.0, sample_rate=16000)
    # Добавляем небольшие искажения
    silero_audio = silero_audio * 0.9 + np.random.normal(0, 0.01, len(silero_audio))
    silero_audio = silero_audio / np.max(np.abs(silero_audio))
    sf.write("data/raw/silero_output.wav", silero_audio, 16000)
    print(f"   Сохранено: data/raw/silero_output.wav")
    
    # 3. Создание аудио Yandex SpeechKit (с другими искажениями)
    print("3. Создание аудио Yandex SpeechKit...")
    yandex_audio = create_speech_like_audio(duration=2.0, sample_rate=16000)
    # Добавляем другие искажения
    yandex_audio = yandex_audio * 0.85 + np.random.normal(0, 0.02, len(yandex_audio))
    yandex_audio = yandex_audio / np.max(np.abs(yandex_audio))
    sf.write("data/raw/yandex_output.wav", yandex_audio, 16000)
    print(f"   Сохранено: data/raw/yandex_output.wav")
    
    # 4. Создание тестового аудио для нормализации
    print("4. Создание тестового аудио для нормализации...")
    test_audio = create_speech_like_audio(duration=3.0, sample_rate=16000)
    # Делаем громкость неравномерной
    test_audio = test_audio * (0.3 + 0.7 * np.sin(2 * np.pi * 0.5 * np.linspace(0, 3, len(test_audio))))
    test_audio = test_audio / np.max(np.abs(test_audio))
    sf.write("data/raw/speech_sample.wav", test_audio, 16000)
    print(f"   Сохранено: data/raw/speech_sample.wav")
    
    # 5. Создание тестового аудио для определения языка
    print("5. Создание тестового аудио для определения языка...")
    lang_audio = create_speech_like_audio(duration=2.0, sample_rate=16000)
    sf.write("data/raw/test_audio.wav", lang_audio, 16000)
    print(f"   Сохранено: data/raw/test_audio.wav")
    
    print()
    print("=" * 60)
    print("ТЕСТОВЫЙ НАБОР ДАННЫХ СОЗДАН УСПЕШНО!")
    print("=" * 60)
    print()
    print("Файлы:")
    print("  - data/raw/reference.wav - референсное аудио")
    print("  - data/raw/silero_output.wav - аудио Silero TTS")
    print("  - data/raw/yandex_output.wav - аудио Yandex SpeechKit")
    print("  - data/raw/speech_sample.wav - аудио для нормализации")
    print("  - data/raw/test_audio.wav - аудио для определения языка")
    print()
    print("Теперь можно запускать примеры:")
    print("  python scripts/run_comparison.py --reference data/raw/reference.wav --silero data/raw/silero_output.wav --yandex data/raw/yandex_output.wav --text 'Привет мир!'")
    print("  python scripts/run_normalization.py --input data/raw/speech_sample.wav --output data/processed/normalized.wav")
    print("  python scripts/run_detection.py --input data/raw/test_audio.wav --pretrained")


if __name__ == "__main__":
    import os
    
    # Проверка наличия необходимых библиотек
    try:
        import numpy
        import soundfile
        import librosa
    except ImportError as e:
        print(f"Ошибка: отсутствует библиотека {e.name}")
        print("Установите зависимости: pip install -r requirements.txt")
        exit(1)
    
    create_test_dataset()
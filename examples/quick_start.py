#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Быстрый старт системы анализа речи

Этот скрипт демонстрирует базовое использование всех трех модулей системы.
"""

import sys
import os

# Добавляем путь к src для импорта модулей
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import soundfile as sf
import librosa


def demo_language_detection():
    """
    Демонстрация определения языка речи.
    """
    print("=" * 70)
    print("ДЕМОНСТРАЦИЯ: ОПРЕДЕЛЕНИЕ ЯЗЫКА РЕЧИ")
    print("=" * 70)
    print()
    
    try:
        from src.language_detection.pretrained_model import PretrainedLanguageModel
        
        # Инициализация модели
        print("Инициализация предобученной модели...")
        model = PretrainedLanguageModel()
        
        # Проверка наличия тестового файла
        test_audio_path = "data/raw/test_audio.wav"
        if not os.path.exists(test_audio_path):
            print(f"Файл {test_audio_path} не найден.")
            print("Создайте тестовые данные: python examples/test_data_example.py")
            return
        
        # Определение языка
        print(f"Определение языка для {test_audio_path}...")
        language, confidence = model.detect(test_audio_path)
        
        print()
        print("Результат:")
        print(f"  Определенный язык: {language}")
        print(f"  Уверенность: {confidence:.2%}")
        print()
        
    except Exception as e:
        print(f"Ошибка: {e}")
        print("Убедитесь, что установлены все зависимости.")


def demo_tts_comparison():
    """
    Демонстрация сравнения TTS систем.
    """
    print("=" * 70)
    print("ДЕМОНСТРАЦИЯ: СРАВНЕНИЕ TTS СИСТЕМ")
    print("=" * 70)
    print()
    
    try:
        from src.tts_comparison.comparator import TTSComparator
        
        # Проверка наличия тестовых файлов
        reference_path = "data/raw/reference.wav"
        silero_path = "data/raw/silero_output.wav"
        yandex_path = "data/raw/yandex_output.wav"
        
        if not all(os.path.exists(p) for p in [reference_path, silero_path, yandex_path]):
            print("Один или несколько тестовых файлов не найдены.")
            print("Создайте тестовые данные: python examples/test_data_example.py")
            return
        
        # Инициализация компаратора
        print("Инициализация компаратора TTS...")
        comparator = TTSComparator()
        
        # Сравнение систем
        print("Сравнение TTS систем...")
        reference_text = "Привет мир! Это тестовый текст."
        
        results = comparator.compare_systems(
            reference_audio=reference_path,
            synth_audio_dict={
                'Silero TTS': silero_path,
                'Yandex SpeechKit': yandex_path
            },
            reference_text=reference_text
        )
        
        print()
        print("Результаты сравнения:")
        print("-" * 70)
        
        for system_name, metrics in results.items():
            print(f"\n{system_name}:")
            for metric_name, value in metrics.items():
                print(f"  {metric_name:25s}: {value:8.4f}")
        
        # Определение победителя
        print()
        print("-" * 70)
        print("ПОБЕДИТЕЛИ ПО МЕТРИКАМ:")
        print("-" * 70)
        
        metrics_to_check = ['PESQ', 'STOI', 'SpeakerSimilarity', 'PronunciationAccuracy']
        for metric in metrics_to_check:
            winner = comparator.get_winner(results, metric)
            value = results[winner][metric]
            print(f"{metric:25s}: {winner:20s} ({value:8.4f})")
        
        # Для MCD меньше = лучше
        winner_mcd = comparator.get_winner(results, 'MCD')
        value_mcd = results[winner_mcd]['MCD']
        print(f"{'MCD':25s}: {winner_mcd:20s} ({value_mcd:8.4f}) [меньше = лучше]")
        
        print()
        
    except Exception as e:
        print(f"Ошибка: {e}")
        print("Убедитесь, что установлены все зависимости.")


def demo_volume_normalization():
    """
    Демонстрация нормализации громкости.
    """
    print("=" * 70)
    print("ДЕМОНСТРАЦИЯ: НОРМАЛИЗАЦИЯ ГРОМКОСТИ")
    print("=" * 70)
    print()
    
    try:
        from src.volume_normalization.pipeline import VolumeNormalizationPipeline
        from src.volume_normalization.analyzer import DynamicRangeAnalyzer
        
        # Проверка наличия тестового файла
        test_audio_path = "data/raw/speech_sample.wav"
        if not os.path.exists(test_audio_path):
            print(f"Файл {test_audio_path} не найден.")
            print("Создайте тестовые данные: python examples/test_data_example.py")
            return
        
        # Загрузка аудио
        print(f"Загрузка аудио: {test_audio_path}...")
        audio, sr = librosa.load(test_audio_path, sr=16000, mono=True)
        audio = audio / (np.max(np.abs(audio)) + 1e-8)
        
        print(f"  Длительность: {len(audio)/sr:.2f} сек")
        print(f"  Частота дискретизации: {sr} Гц")
        print()
        
        # Анализ исходного аудио
        print("Анализ исходного аудио...")
        analyzer = DynamicRangeAnalyzer(sample_rate=16000)
        original_metrics = analyzer.analyze(audio)
        
        print(f"  RMS уровень: {original_metrics['rms_db']:.2f} дБ")
        print(f"  Пиковый уровень: {original_metrics['peak_db']:.2f} дБ")
        print(f"  Динамический диапазон: {original_metrics['dynamic_range']:.2f} дБ")
        print(f"  Громкость (LUFS): {original_metrics['lufs']:.2f} LUFS")
        print()
        
        # Нормализация
        print("Нормализация аудио...")
        pipeline = VolumeNormalizationPipeline(
            sample_rate=16000,
            target_lufs=-16.0,
            compression_ratio=3.0,
            threshold_db=-24.0
        )
        
        processed = pipeline.process(audio)
        final_metrics = analyzer.analyze(processed)
        
        print(f"  RMS уровень: {final_metrics['rms_db']:.2f} дБ")
        print(f"  Пиковый уровень: {final_metrics['peak_db']:.2f} дБ")
        print(f"  Динамический диапазон: {final_metrics['dynamic_range']:.2f} дБ")
        print(f"  Громкость (LUFS): {final_metrics['lufs']:.2f} LUFS")
        print()
        
        # Изменения
        print("Изменения:")
        print(f"  Изменение LUFS: {final_metrics['lufs'] - original_metrics['lufs']:.2f} LUFS")
        print(f"  Изменение динамического диапазона: {final_metrics['dynamic_range'] - original_metrics['dynamic_range']:.2f} дБ")
        print()
        
        # Сохранение результата
        output_dir = "data/processed"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, "normalized_demo.wav")
        sf.write(output_path, processed, 16000)
        print(f"Обработанное аудио сохранено: {output_path}")
        print()
        
    except Exception as e:
        print(f"Ошибка: {e}")
        print("Убедитесь, что установлены все зависимости.")


def main():
    """
    Запуск всех демонстраций.
    """
    print()
    print("=" * 70)
    print("СИСТЕМА АНАЛИЗА И ОБРАБОТКИ РЕЧИ")
    print("Демонстрация работы системы")
    print("=" * 70)
    print()
    
    # Проверка наличия тестовых данных
    if not os.path.exists("data/raw"):
        print("Тестовые данные не найдены.")
        print("Создание тестовых данных...")
        print()
        
        try:
            from examples.test_data_example import create_test_dataset
            create_test_dataset()
            print()
        except Exception as e:
            print(f"Ошибка при создании тестовых данных: {e}")
            return
    
    # Демонстрация определения языка
    demo_language_detection()
    
    # Демонстрация сравнения TTS
    demo_tts_comparison()
    
    # Демонстрация нормализации громкости
    demo_volume_normalization()
    
    print("=" * 70)
    print("ДЕМОНСТРАЦИЯ ЗАВЕРШЕНА")
    print("=" * 70)
    print()
    print("Для более детального изучения используйте:")
    print("  - Jupyter ноутбуки в notebooks/")
    print("  - Скрипты в scripts/")
    print("  - Примеры в examples/")
    print()


if __name__ == "__main__":
    main()
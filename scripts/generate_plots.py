#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Скрипт для генерации и сохранения графиков системы анализа речи

Этот скрипт генерирует все необходимые графики для документации проекта
и сохраняет их в директорию docs/images/
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import librosa
import soundfile as sf

# Добавляем путь к src для импорта модулей
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.language_detection.mfcc_extractor import MFCCExtractor
from src.tts_comparison.audio_loader import AudioLoader
from src.tts_comparison.metrics_calculator import MetricsCalculator
from src.tts_comparison.visualizer import TTSVisualizer
from src.volume_normalization.analyzer import DynamicRangeAnalyzer
from src.volume_normalization.compressor import AudioCompressor
from src.volume_normalization.normalizer import LevelNormalizer
from src.volume_normalization.visualizer import VolumeVisualizer
from src.volume_normalization.pipeline import VolumeNormalizationPipeline


def create_test_audio():
    """
    Создание тестовых аудиофайлов для генерации графиков.
    """
    print("Создание тестовых аудиофайлов...")
    
    # Создание директорий
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("docs/images", exist_ok=True)
    
    # 1. Создание референсного аудио
    duration = 2.0
    sample_rate = 16000
    t = np.linspace(0, duration, int(sample_rate * duration))
    
    # Базовый тон с модуляцией (похоже на речь)
    base_freq = 150.0
    audio = np.sin(2 * np.pi * base_freq * t)
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 2 * t)
    audio *= envelope
    
    # Добавление гармоник
    for harmonic in [2, 3, 4]:
        harmonic_freq = base_freq * harmonic
        harmonic_audio = 0.1 * np.sin(2 * np.pi * harmonic_freq * t)
        audio += harmonic_audio
    
    # Нормализация
    audio = audio / np.max(np.abs(audio))
    
    # Сохранение
    sf.write("data/raw/reference.wav", audio, sample_rate)
    print(f"  Сохранено: data/raw/reference.wav")
    
    # 2. Создание аудио Silero TTS (с небольшими искажениями)
    silero_audio = audio * 0.9 + np.random.normal(0, 0.01, len(audio))
    silero_audio = silero_audio / np.max(np.abs(silero_audio))
    sf.write("data/raw/silero_output.wav", silero_audio, sample_rate)
    print(f"  Сохранено: data/raw/silero_output.wav")
    
    # 3. Создание аудио Yandex SpeechKit (с другими искажениями)
    yandex_audio = audio * 0.85 + np.random.normal(0, 0.02, len(audio))
    yandex_audio = yandex_audio / np.max(np.abs(yandex_audio))
    sf.write("data/raw/yandex_output.wav", yandex_audio, sample_rate)
    print(f"  Сохранено: data/raw/yandex_output.wav")
    
    # 4. Создание аудио для нормализации (с неравномерной громкостью)
    duration = 3.0
    t = np.linspace(0, duration, int(sample_rate * duration))
    test_audio = np.sin(2 * np.pi * 150.0 * t)
    envelope = 0.3 + 0.7 * np.sin(2 * np.pi * 0.5 * t)
    test_audio *= envelope
    test_audio = test_audio / np.max(np.abs(test_audio))
    sf.write("data/raw/speech_sample.wav", test_audio, sample_rate)
    print(f"  Сохранено: data/raw/speech_sample.wav")
    
    print("Тестовые аудиофайлы созданы успешно!\n")


def generate_mfcc_plot():
    """
    Генерация графика MFCC визуализации.
    """
    print("Генерация графика MFCC визуализации...")
    
    try:
        # Загрузка аудио
        audio, sr = librosa.load("data/raw/reference.wav", sr=16000)
        
        # Извлечение MFCC
        extractor = MFCCExtractor()
        mfcc = extractor.extract("data/raw/reference.wav")
        
        # Создание графика
        plt.figure(figsize=(12, 6))
        plt.imshow(mfcc, aspect='auto', origin='lower', cmap='viridis')
        plt.colorbar(label='Amplitude (dB)')
        plt.title('MFCC Spectrogram', fontsize=14, fontweight='bold')
        plt.xlabel('Time (frames)', fontsize=12)
        plt.ylabel('MFCC Coefficients', fontsize=12)
        plt.tight_layout()
        
        # Сохранение
        output_path = "docs/images/mfcc_visualization.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Сохранено: {output_path}")
        return True
        
    except Exception as e:
        print(f"  Ошибка: {e}")
        return False


def generate_tts_comparison_plots():
    """
    Генерация графиков сравнения TTS систем.
    """
    print("Генерация графиков сравнения TTS систем...")
    
    try:
        # Загрузка аудио
        loader = AudioLoader()
        ref_audio = loader.load("data/raw/reference.wav")
        silero_audio = loader.load("data/raw/silero_output.wav")
        yandex_audio = loader.load("data/raw/yandex_output.wav")
        
        # Вычисление метрик
        calculator = MetricsCalculator()
        silero_metrics = calculator.calculate_all_metrics(
            ref_audio=ref_audio,
            synth_audio=silero_audio,
            ref_text="Привет мир!"
        )
        yandex_metrics = calculator.calculate_all_metrics(
            ref_audio=ref_audio,
            synth_audio=yandex_audio,
            ref_text="Привет мир!"
        )
        
        # 1. Столбчатые диаграммы сравнения
        visualizer = TTSVisualizer()
        
        # Создание данных для графика
        metrics_names = ['PESQ', 'STOI', 'MCD', 'SpeakerSimilarity', 'PronunciationAccuracy']
        silero_values = [
            silero_metrics.get('pesq', 0),
            silero_metrics.get('stoi', 0),
            silero_metrics.get('mcd', 0),
            silero_metrics.get('speaker_similarity', 0),
            silero_metrics.get('pronunciation_accuracy', 0)
        ]
        yandex_values = [
            yandex_metrics.get('pesq', 0),
            yandex_metrics.get('stoi', 0),
            yandex_metrics.get('mcd', 0),
            yandex_metrics.get('speaker_similarity', 0),
            yandex_metrics.get('pronunciation_accuracy', 0)
        ]
        
        # График 1: Сравнение метрик
        plt.figure(figsize=(14, 8))
        x = np.arange(len(metrics_names))
        width = 0.35
        
        plt.bar(x - width/2, silero_values, width, label='Silero TTS', color='skyblue', alpha=0.8)
        plt.bar(x + width/2, yandex_values, width, label='Yandex SpeechKit', color='lightcoral', alpha=0.8)
        
        plt.xlabel('Метрики', fontsize=12)
        plt.ylabel('Значение', fontsize=12)
        plt.title('Сравнение TTS систем', fontsize=14, fontweight='bold')
        plt.xticks(x, metrics_names, rotation=45, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        output_path = "docs/images/tts_comparison_metrics.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Сохранено: {output_path}")
        
        # График 2: Сводная таблица
        plt.figure(figsize=(12, 6))
        
        # Создание таблицы данных
        table_data = []
        for i, metric in enumerate(metrics_names):
            silero_val = silero_values[i]
            yandex_val = yandex_values[i]
            
            # Определение победителя
            if metric == 'MCD':
                winner = 'Silero' if silero_val < yandex_val else 'Yandex'
            else:
                winner = 'Silero' if silero_val > yandex_val else 'Yandex'
            
            table_data.append([metric, f"{silero_val:.3f}", f"{yandex_val:.3f}", winner])
        
        # Создание таблицы
        col_labels = ['Метрика', 'Silero', 'Yandex', 'Победитель']
        table = plt.table(cellText=table_data, colLabels=col_labels, loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        
        plt.axis('off')
        plt.title('Сравнение TTS систем (сводная таблица)', fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        
        output_path = "docs/images/tts_comparison_table.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Сохранено: {output_path}")
        
        return True
        
    except Exception as e:
        print(f"  Ошибка: {e}")
        return False


def generate_volume_normalization_plots():
    """
    Генерация графиков нормализации громкости.
    """
    print("Генерация графиков нормализации громкости...")
    
    try:
        # Загрузка аудио
        audio, sr = librosa.load("data/raw/speech_sample.wav", sr=16000)
        audio = audio / (np.max(np.abs(audio)) + 1e-8)
        
        # Анализ исходного аудио
        analyzer = DynamicRangeAnalyzer(sample_rate=16000)
        original_metrics = analyzer.analyze(audio)
        
        # Компрессия
        compressor = AudioCompressor(
            compression_ratio=3.0,
            threshold_db=-24.0,
            attack_ms=10.0,
            release_ms=150.0
        )
        compressed_audio = compressor.apply(audio)
        compressed_metrics = analyzer.analyze(compressed_audio)
        
        # Нормализация
        normalizer = LevelNormalizer(target_lufs=-16.0)
        normalized_audio = normalizer.normalize(compressed_audio)
        normalized_metrics = analyzer.analyze(normalized_audio)
        
        # График 1: Сравнение сигнала
        plt.figure(figsize=(14, 10))
        
        # Исходный сигнал
        plt.subplot(3, 1, 1)
        plt.plot(audio, color='blue', alpha=0.7, linewidth=0.5)
        plt.title('Исходный сигнал', fontsize=12, fontweight='bold')
        plt.ylabel('Амплитуда')
        plt.grid(True, alpha=0.3)
        
        # После компрессии
        plt.subplot(3, 1, 2)
        plt.plot(compressed_audio, color='orange', alpha=0.7, linewidth=0.5)
        plt.title('После компрессии', fontsize=12, fontweight='bold')
        plt.ylabel('Амплитуда')
        plt.grid(True, alpha=0.3)
        
        # После нормализации
        plt.subplot(3, 1, 3)
        plt.plot(normalized_audio, color='green', alpha=0.7, linewidth=0.5)
        plt.title('После нормализации', fontsize=12, fontweight='bold')
        plt.xlabel('Время (сэмплы)', fontsize=12)
        plt.ylabel('Амплитуда')
        plt.grid(True, alpha=0.3)
        
        plt.suptitle('Сравнение сигнала до и после обработки', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        output_path = "docs/images/volume_normalization.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Сохранено: {output_path}")
        
        # График 2: Метрики громкости
        plt.figure(figsize=(12, 6))
        
        metrics = ['LUFS', 'Динамический диапазон (дБ)', 'Пиковый уровень (дБ)']
        original_values = [
            original_metrics['lufs'],
            original_metrics['dynamic_range'],
            original_metrics['peak_db']
        ]
        compressed_values = [
            compressed_metrics['lufs'],
            compressed_metrics['dynamic_range'],
            compressed_metrics['peak_db']
        ]
        normalized_values = [
            normalized_metrics['lufs'],
            normalized_metrics['dynamic_range'],
            normalized_metrics['peak_db']
        ]
        
        x = np.arange(len(metrics))
        width = 0.25
        
        plt.bar(x - width, original_values, width, label='Исходный', color='skyblue', alpha=0.8)
        plt.bar(x, compressed_values, width, label='После компрессии', color='orange', alpha=0.8)
        plt.bar(x + width, normalized_values, width, label='После нормализации', color='green', alpha=0.8)
        
        plt.xlabel('Метрики', fontsize=12)
        plt.ylabel('Значение', fontsize=12)
        plt.title('Изменение метрик громкости на этапах обработки', fontsize=14, fontweight='bold')
        plt.xticks(x, metrics, rotation=15, ha='right')
        plt.legend()
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        output_path = "docs/images/volume_metrics.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Сохранено: {output_path}")
        
        return True
        
    except Exception as e:
        print(f"  Ошибка: {e}")
        return False


def generate_amplitude_distribution_plot():
    """
    Генерация графика распределения амплитуд.
    """
    print("Генерация графика распределения амплитуд...")
    
    try:
        # Загрузка аудио
        audio, sr = librosa.load("data/raw/speech_sample.wav", sr=16000)
        
        # Создание графика
        plt.figure(figsize=(10, 6))
        plt.hist(audio, bins=100, alpha=0.7, color='blue', edgecolor='black', density=True)
        plt.title('Распределение амплитуд аудиосигнала', fontsize=14, fontweight='bold')
        plt.xlabel('Амплитуда', fontsize=12)
        plt.ylabel('Плотность вероятности', fontsize=12)
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        output_path = "docs/images/amplitude_distribution.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Сохранено: {output_path}")
        return True
        
    except Exception as e:
        print(f"  Ошибка: {e}")
        return False


def generate_spectrogram_plot():
    """
    Генерация графика спектрограммы.
    """
    print("Генерация графика спектрограммы...")
    
    try:
        # Загрузка аудио
        audio, sr = librosa.load("data/raw/speech_sample.wav", sr=16000)
        
        # Вычисление спектрограммы
        spectrogram = librosa.stft(audio)
        spectrogram_db = librosa.amplitude_to_db(abs(spectrogram))
        
        # Создание графика
        plt.figure(figsize=(12, 6))
        librosa.display.specshow(spectrogram_db, sr=sr, x_axis='time', y_axis='log')
        plt.colorbar(format='%+2.0f dB')
        plt.title('Спектрограмма аудиосигнала', fontsize=14, fontweight='bold')
        plt.xlabel('Время (секунды)', fontsize=12)
        plt.ylabel('Частота (Гц)', fontsize=12)
        plt.tight_layout()
        
        output_path = "docs/images/spectrogram.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Сохранено: {output_path}")
        return True
        
    except Exception as e:
        print(f"  Ошибка: {e}")
        return False


def generate_comparison_parameter_plot():
    """
    Генерация графика сравнения параметров обработки.
    """
    print("Генерация графика сравнения параметров обработки...")
    
    try:
        # Загрузка аудио
        audio, sr = librosa.load("data/raw/speech_sample.wav", sr=16000)
        audio = audio / (np.max(np.abs(audio)) + 1e-8)
        
        # Параметры для сравнения
        params_list = [
            {'target_lufs': -16.0, 'compression_ratio': 3.0, 'name': 'Стандартный'},
            {'target_lufs': -18.0, 'compression_ratio': 2.5, 'name': 'Мягкий'},
            {'target_lufs': -14.0, 'compression_ratio': 4.0, 'name': 'Агрессивный'},
        ]
        
        # Обработка с разными параметрами
        results = []
        for params in params_list:
            pipeline = VolumeNormalizationPipeline(
                target_lufs=params['target_lufs'],
                compression_ratio=params['compression_ratio']
            )
            processed = pipeline.process(audio)
            results.append(processed)
        
        # Создание графика
        plt.figure(figsize=(14, 8))
        
        for i, (result, params) in enumerate(zip(results, params_list)):
            # Берем только часть сигнала для визуализации
            segment = result[:min(10000, len(result))]
            plt.plot(segment, label=f"{params['name']} (LUFS={params['target_lufs']})", alpha=0.8)
        
        plt.title('Сравнение параметров обработки', fontsize=14, fontweight='bold')
        plt.xlabel('Время (сэмплы)', fontsize=12)
        plt.ylabel('Амплитуда', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        output_path = "docs/images/parameter_comparison.png"
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"  Сохранено: {output_path}")
        return True
        
    except Exception as e:
        print(f"  Ошибка: {e}")
        return False


def main():
    """
    Основная функция для генерации всех графиков.
    """
    print("=" * 70)
    print("ГЕНЕРАЦИЯ ГРАФИКОВ СИСТЕМЫ АНАЛИЗА РЕЧИ")
    print("=" * 70)
    print()
    
    # Создание тестовых аудиофайлов
    create_test_audio()
    
    # Генерация графиков
    plots_generated = 0
    total_plots = 6
    
    # 1. MFCC визуализация
    if generate_mfcc_plot():
        plots_generated += 1
    
    # 2. Сравнение TTS систем
    if generate_tts_comparison_plots():
        plots_generated += 1
    
    # 3. Нормализация громкости
    if generate_volume_normalization_plots():
        plots_generated += 1
    
    # 4. Распределение амплитуд
    if generate_amplitude_distribution_plot():
        plots_generated += 1
    
    # 5. Спектрограмма
    if generate_spectrogram_plot():
        plots_generated += 1
    
    # 6. Сравнение параметров обработки
    if generate_comparison_parameter_plot():
        plots_generated += 1
    
    # Итоговый отчет
    print()
    print("=" * 70)
    print(f"ГЕНЕРАЦИЯ ЗАВЕРШЕНА: {plots_generated}/{total_plots} графиков создано")
    print("=" * 70)
    print()
    print("Графики сохранены в директории: docs/images/")
    print()
    print("Список файлов:")
    for file in os.listdir("docs/images"):
        if file.endswith('.png'):
            print(f"  - {file}")
    print()
    print("Для просмотра графиков откройте директорию: docs/images/")
    print()


if __name__ == "__main__":
    main()
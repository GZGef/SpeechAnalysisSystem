#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Скрипт для запуска нормализации громкости речи

Пример использования:
    python run_normalization.py --input audio.wav --output normalized.wav
    python run_normalization.py --input audio.wav --output normalized.wav --target-lufs -16.0
"""

import argparse
import sys
import os

# Добавляем путь к src для импорта модулей
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import librosa
import soundfile as sf
from src.volume_normalization.pipeline import VolumeNormalizationPipeline


def normalize_audio(
    input_path: str,
    output_path: str,
    target_lufs: float = -16.0,
    compression_ratio: float = 3.0,
    threshold_db: float = -24.0,
    sample_rate: int = 16000,
    visualize: bool = True,
    save_report: bool = True
):
    """
    Нормализация аудио.

    Args:
        input_path: Путь к исходному аудио
        output_path: Путь для сохранения обработанного аудио
        target_lufs: Целевой уровень LUFS
        compression_ratio: Коэффициент компрессии
        threshold_db: Порог срабатывания компрессии в дБ
        sample_rate: Частота дискретизации в Гц
        visualize: Визуализировать результаты
        save_report: Сохранить отчет
    """
    print("=" * 60)
    print("НОРМАЛИЗАЦИЯ ГРОМКОСТИ РЕЧИ")
    print("=" * 60)
    print(f"Исходное аудио: {input_path}")
    print(f"Выходное аудио: {output_path}")
    print()

    try:
        # Загрузка аудио
        print("Загрузка аудио...")
        audio, sr = librosa.load(input_path, sr=sample_rate, mono=True)

        # Нормализация аудио
        audio = audio / (np.max(np.abs(audio)) + 1e-8)

        print(f"Длительность: {len(audio)/sample_rate:.2f} сек")
        print(f"Частота дискретизации: {sample_rate} Гц")
        print()

        # Инициализация пайплайна
        print("Инициализация пайплайна нормализации...")
        pipeline = VolumeNormalizationPipeline(
            sample_rate=sample_rate,
            target_lufs=target_lufs,
            compression_ratio=compression_ratio,
            threshold_db=threshold_db
        )

        # Обработка с анализом
        print("Обработка аудио...")
        results = pipeline.process_with_analysis(
            audio=audio,
            visualize=visualize,
            output_path=None
        )

        print()
        print("Результаты обработки:")
        print("-" * 60)

        # Исходное аудио
        orig = results['metrics_original']
        print("Исходное аудио:")
        print(f"  RMS уровень: {orig['rms_db']:.2f} дБ")
        print(f"  Пиковый уровень: {orig['peak_db']:.2f} дБ")
        print(f"  Динамический диапазон: {orig['dynamic_range']:.2f} дБ")
        print(f"  Громкость (LUFS): {orig['lufs']:.2f} LUFS")

        # После обработки
        final = results['metrics_final']
        print()
        print("После обработки:")
        print(f"  RMS уровень: {final['rms_db']:.2f} дБ")
        print(f"  Пиковый уровень: {final['peak_db']:.2f} дБ")
        print(f"  Динамический диапазон: {final['dynamic_range']:.2f} дБ")
        print(f"  Громкость (LUFS): {final['lufs']:.2f} LUFS")

        # Изменения
        print()
        print("Изменения:")
        print(f"  Изменение LUFS: {final['lufs'] - orig['lufs']:.2f} LUFS")
        print(f"  Изменение динамического диапазона: {final['dynamic_range'] - orig['dynamic_range']:.2f} дБ")

        # Сохранение результатов
        print()
        print("Сохранение результатов...")
        sf.write(output_path, results['audio_normalized'], sample_rate)
        print(f"Обработанное аудио сохранено: {output_path}")

        # Сохранение отчета
        if save_report:
            report_path = output_path.replace('.wav', '_report.txt')
            summary = pipeline.get_summary(audio)
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(summary)
            print(f"Отчет сохранен: {report_path}")

        # Сохранение графика
        if visualize:
            plot_path = output_path.replace('.wav', '_plot.png')
            pipeline.visualizer.plot_results(
                audio_original=audio,
                audio_processed=results['audio_normalized'],
                metrics_original=orig,
                metrics_processed=final,
                sample_rate=sample_rate,
                processing_params=results['processing_params'],
                output_path=plot_path
            )
            print(f"График сохранен: {plot_path}")

        print()
        print("Нормализация завершена успешно!")

        return results

    except Exception as e:
        print(f"Ошибка: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Скрипт для нормализации громкости речи",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  # Базовая нормализация
  python run_normalization.py --input audio.wav --output normalized.wav

  # Нормализация с кастомными параметрами
  python run_normalization.py --input audio.wav --output normalized.wav --target-lufs -18.0 --compression 4.0

  # Нормализация без визуализации
  python run_normalization.py --input audio.wav --output normalized.wav --no-visualize
        """
    )

    parser.add_argument(
        '--input',
        required=True,
        help='Путь к исходному аудиофайлу'
    )

    parser.add_argument(
        '--output',
        required=True,
        help='Путь для сохранения обработанного аудиофайла'
    )

    parser.add_argument(
        '--target-lufs',
        type=float,
        default=-16.0,
        help='Целевой уровень LUFS (по умолчанию: -16.0)'
    )

    parser.add_argument(
        '--compression',
        type=float,
        default=3.0,
        help='Коэффициент компрессии (по умолчанию: 3.0)'
    )

    parser.add_argument(
        '--threshold',
        type=float,
        default=-24.0,
        help='Порог срабатывания компрессии в дБ (по умолчанию: -24.0)'
    )

    parser.add_argument(
        '--sample-rate',
        type=int,
        default=16000,
        help='Частота дискретизации в Гц (по умолчанию: 16000)'
    )

    parser.add_argument(
        '--no-visualize',
        action='store_true',
        help='Не визуализировать результаты'
    )

    parser.add_argument(
        '--no-report',
        action='store_true',
        help='Не сохранять текстовый отчет'
    )

    args = parser.parse_args()

    # Проверка существования файла
    if not os.path.exists(args.input):
        print(f"Ошибка: Файл {args.input} не найден")
        sys.exit(1)

    # Создание директории для выходного файла если нужно
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Запуск нормализации
    normalize_audio(
        input_path=args.input,
        output_path=args.output,
        target_lufs=args.target_lufs,
        compression_ratio=args.compression,
        threshold_db=args.threshold,
        sample_rate=args.sample_rate,
        visualize=not args.no_visualize,
        save_report=not args.no_report
    )


if __name__ == "__main__":
    main()
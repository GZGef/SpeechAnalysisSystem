#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Скрипт для запуска сравнения TTS систем

Пример использования:
    python run_comparison.py --reference ref.wav --silero silero.wav --yandex yandex.wav --text "Текст"
"""

import argparse
import sys
import os

# Добавляем путь к src для импорта модулей
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.tts_comparison.comparator import TTSComparator


def compare_tts_systems(
    reference_audio: str,
    synth_audio_dict: dict,
    reference_text: str,
    output_dir: str = None
):
    """
    Сравнение TTS систем.

    Args:
        reference_audio: Путь к референсному аудио
        synth_audio_dict: Словарь {название_системы: путь_к_аудио}
        reference_text: Референсный текст
        output_dir: Директория для сохранения результатов
    """
    print("=" * 60)
    print("СРАВНЕНИЕ TTS СИСТЕМ")
    print("=" * 60)
    print(f"Референсное аудио: {reference_audio}")
    print(f"Референсный текст: {reference_text}")
    print()

    # Создание директории для результатов
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    try:
        # Инициализация компаратора
        print("Инициализация компаратора...")
        comparator = TTSComparator()

        # Сравнение систем
        print("Сравнение TTS систем...")
        results = comparator.compare_systems(
            reference_audio=reference_audio,
            synth_audio_dict=synth_audio_dict,
            reference_text=reference_text
        )

        print()
        print("Результаты сравнения:")
        print("-" * 60)

        for system_name, metrics in results.items():
            print(f"\n{system_name}:")
            for metric_name, value in metrics.items():
                print(f"  {metric_name:25s}: {value:8.4f}")

        # Определение победителей
        print()
        print("-" * 60)
        print("ПОБЕДИТЕЛИ ПО МЕТРИКАМ:")
        print("-" * 60)

        metrics_to_check = ['PESQ', 'STOI', 'SpeakerSimilarity', 'PronunciationAccuracy']
        for metric in metrics_to_check:
            winner = comparator.get_winner(results, metric)
            value = results[winner][metric]
            print(f"{metric:25s}: {winner:20s} ({value:8.4f})")

        # Для MCD меньше = лучше
        winner_mcd = comparator.get_winner(results, 'MCD')
        value_mcd = results[winner_mcd]['MCD']
        print(f"{'MCD':25s}: {winner_mcd:20s} ({value_mcd:8.4f}) [меньше = лучше]")

        # Сохранение результатов
        if output_dir:
            # Сохранение графика
            plot_path = os.path.join(output_dir, 'comparison_plot.png')
            comparator.plot_comparison(results, plot_path)

            # Сохранение HTML отчета
            report_path = os.path.join(output_dir, 'comparison_report.html')
            comparator.generate_comparison_report(results, report_path, reference_text)

            # Сохранение текстового отчета
            text_report_path = os.path.join(output_dir, 'comparison_report.txt')
            comparator.report_generator.generate_text_report(results, text_report_path, reference_text)

            print()
            print(f"Результаты сохранены в {output_dir}/")

        return results

    except Exception as e:
        print(f"Ошибка: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Скрипт для сравнения TTS систем",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры использования:
  # Сравнение Silero и Yandex
  python run_comparison.py --reference ref.wav --silero silero.wav --yandex yandex.wav --text "Привет мир"

  # Сравнение с сохранением результатов
  python run_comparison.py --reference ref.wav --silero silero.wav --yandex yandex.wav --text "Текст" --output results/
        """
    )

    parser.add_argument(
        '--reference',
        required=True,
        help='Путь к референсному аудиофайлу'
    )

    parser.add_argument(
        '--text',
        required=True,
        help='Референсный текст'
    )

    parser.add_argument(
        '--silero',
        type=str,
        help='Путь к аудио Silero TTS'
    )

    parser.add_argument(
        '--yandex',
        type=str,
        help='Путь к аудио Yandex SpeechKit'
    )

    parser.add_argument(
        '--output',
        type=str,
        help='Директория для сохранения результатов'
    )

    parser.add_argument(
        '--systems',
        type=str,
        help='JSON файл с дополнительными системами для сравнения'
    )

    args = parser.parse_args()

    # Проверка существования файлов
    if not os.path.exists(args.reference):
        print(f"Ошибка: Референсный файл {args.reference} не найден")
        sys.exit(1)

    # Формирование словаря систем
    synth_audio_dict = {}

    if args.silero:
        if not os.path.exists(args.silero):
            print(f"Ошибка: Файл Silero {args.silero} не найден")
            sys.exit(1)
        synth_audio_dict['Silero TTS'] = args.silero

    if args.yandex:
        if not os.path.exists(args.yandex):
            print(f"Ошибка: Файл Yandex {args.yandex} не найден")
            sys.exit(1)
        synth_audio_dict['Yandex SpeechKit'] = args.yandex

    if not synth_audio_dict:
        print("Ошибка: Укажите хотя бы одну TTS систему для сравнения (--silero, --yandex)")
        sys.exit(1)

    # Запуск сравнения
    compare_tts_systems(
        reference_audio=args.reference,
        synth_audio_dict=synth_audio_dict,
        reference_text=args.text,
        output_dir=args.output
    )


if __name__ == "__main__":
    main()
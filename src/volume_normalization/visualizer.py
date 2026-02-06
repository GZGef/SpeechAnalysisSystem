"""
Модуль визуализации результатов нормализации громкости
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Optional


class VolumeVisualizer:
    """
    Класс для визуализации результатов нормализации громкости.
    """

    def __init__(self):
        """Инициализация визуализатора."""
        plt.style.use('seaborn-v0_8')
        plt.rcParams['figure.figsize'] = (15, 10)
        plt.rcParams['font.size'] = 12

    def plot_results(
        self,
        audio_original: np.ndarray,
        audio_processed: np.ndarray,
        metrics_original: Dict[str, float],
        metrics_processed: Dict[str, float],
        sample_rate: int = 16000,
        duration_sec: float = 5.0,
        processing_params: Optional[Dict] = None,
        output_path: Optional[str] = None
    ):
        """
        Создание сравнительных графиков для анализа нормализации громкости.

        Args:
            audio_original: Исходный аудио сигнал
            audio_processed: Обработанный аудио сигнал
            metrics_original: Метрики исходного аудио
            metrics_processed: Метрики обработанного аудио
            sample_rate: Частота дискретизации в Гц
            duration_sec: Длительность для визуализации в секундах
            processing_params: Параметры обработки для подписи
            output_path: Путь для сохранения графика

        Returns:
            Объект фигуры matplotlib
        """
        # Определение количества сэмплов для визуализации
        samples_to_plot = int(sample_rate * min(duration_sec, len(audio_original) / sample_rate))

        fig, axes = plt.subplots(3, 1, figsize=(15, 12))
        fig.suptitle('Сравнение сигнала до и после обработки', fontsize=16, fontweight='bold')

        # График 1: Сравнение сигнала во временной области
        ax = axes[0]
        time = np.linspace(0, samples_to_plot / sample_rate, samples_to_plot)
        ax.plot(time, audio_original[:samples_to_plot], 'b-', alpha=0.7, label='Исходный')
        ax.plot(time, audio_processed[:samples_to_plot], 'r-', alpha=0.7, label='Обработанный')
        ax.set_title('Сравнение сигнала во временной области', fontsize=14, fontweight='bold')
        ax.set_xlabel('Время (с)', fontsize=12)
        ax.set_ylabel('Амплитуда', fontsize=12)
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-1.1, 1.1)

        # График 2: Гистограмма распределения амплитуд
        ax = axes[1]
        bins = np.linspace(-1, 1, 50)
        ax.hist(audio_original, bins=bins, alpha=0.6, label='Исходный', density=True,
                color='blue', edgecolor='black')
        ax.hist(audio_processed, bins=bins, alpha=0.6, label='Обработанный', density=True,
                color='red', edgecolor='black')
        ax.set_title('Распределение амплитуд', fontsize=14, fontweight='bold')
        ax.set_xlabel('Амплитуда', fontsize=12)
        ax.set_ylabel('Плотность вероятности', fontsize=12)
        ax.legend(loc='upper right')
        ax.grid(True, alpha=0.3)

        # График 3: Сравнение метрик громкости
        ax = axes[2]
        stages = ['Исходный', 'После обработки']

        # Данные для LUFS и динамического диапазона
        lufs_values = [
            metrics_original['lufs'],
            metrics_processed['lufs']
        ]

        dynamic_range_values = [
            metrics_original['dynamic_range'],
            metrics_processed['dynamic_range']
        ]

        x = np.arange(len(stages))
        width = 0.35

        # Построение столбцов
        bars_lufs = ax.bar(x - width/2, lufs_values, width, label='LUFS',
                          color='skyblue', edgecolor='black')
        bars_dr = ax.bar(x + width/2, dynamic_range_values, width,
                        label='Динамический диапазон (дБ)', color='salmon', edgecolor='black')

        # Добавление значений над столбцами
        for i, (bar_lufs, bar_dr) in enumerate(zip(bars_lufs, bars_dr)):
            ax.text(bar_lufs.get_x() + bar_lufs.get_width()/2, bar_lufs.get_height() + 0.1,
                   f'{lufs_values[i]:.1f}', ha='center', va='bottom', fontweight='bold')
            ax.text(bar_dr.get_x() + bar_dr.get_width()/2, bar_dr.get_height() + 0.1,
                   f'{dynamic_range_values[i]:.1f}', ha='center', va='bottom', fontweight='bold')

        # Настройка графика
        ax.set_xlabel('Этап обработки', fontsize=12)
        ax.set_ylabel('Значение', fontsize=12)
        ax.set_title('Изменение метрик громкости', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(stages, fontsize=11)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_ylim(min(min(lufs_values), min(dynamic_range_values)) - 2,
                   max(max(lufs_values), max(dynamic_range_values)) + 2)

        # Настройка общего макета
        plt.tight_layout(rect=[0, 0.05, 1, 1])

        # Добавление общей подписи с параметрами обработки
        if processing_params:
            params_text = (f"Параметры обработки: sample_rate={sample_rate} Гц, "
                          f"компрессия={processing_params.get('compression_ratio', 3.0)}:1, "
                          f"порог={processing_params.get('threshold_db', -24.0)} дБ, "
                          f"цель={processing_params.get('target_lufs', -16.0)} LUFS")
        else:
            params_text = f"Анализ нормализации громкости (sample_rate={sample_rate} Гц)"

        fig.text(0.5, 0.01, params_text, ha="center", fontsize=11, alpha=0.8,
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='lightgray'))

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"График сохранен: {output_path}")

        plt.show()
        return fig

    def plot_metrics_comparison(
        self,
        metrics_dict: Dict[str, Dict[str, float]],
        output_path: Optional[str] = None
    ):
        """
        Визуализация сравнения метрик для нескольких этапов обработки.

        Args:
            metrics_dict: Словарь с метриками для каждого этапа
            output_path: Путь для сохранения графика

        Returns:
            Объект фигуры matplotlib
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        stages = list(metrics_dict.keys())
        lufs_values = [metrics_dict[stage]['lufs'] for stage in stages]
        dynamic_range_values = [metrics_dict[stage]['dynamic_range'] for stage in stages]

        x = np.arange(len(stages))
        width = 0.35

        bars_lufs = ax.bar(x - width/2, lufs_values, width, label='LUFS',
                          color='skyblue', edgecolor='black')
        bars_dr = ax.bar(x + width/2, dynamic_range_values, width,
                        label='Динамический диапазон (дБ)', color='salmon', edgecolor='black')

        # Добавление значений
        for i, (bar_lufs, bar_dr) in enumerate(zip(bars_lufs, bars_dr)):
            ax.text(bar_lufs.get_x() + bar_lufs.get_width()/2, bar_lufs.get_height() + 0.1,
                   f'{lufs_values[i]:.1f}', ha='center', va='bottom', fontweight='bold')
            ax.text(bar_dr.get_x() + bar_dr.get_width()/2, bar_dr.get_height() + 0.1,
                   f'{dynamic_range_values[i]:.1f}', ha='center', va='bottom', fontweight='bold')

        ax.set_xlabel('Этап обработки', fontsize=12)
        ax.set_ylabel('Значение', fontsize=12)
        ax.set_title('Сравнение метрик громкости по этапам обработки', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(stages, fontsize=11)
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3, linestyle='--')

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"График сохранен: {output_path}")

        plt.show()
        return fig
"""
Модуль визуализации результатов сравнения TTS систем
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from typing import Dict, List, Optional
import seaborn as sns


class TTSVisualizer:
    """
    Класс для визуализации результатов сравнения TTS систем.
    """

    def __init__(self):
        """Инициализация визуализатора."""
        plt.style.use('seaborn-v0_8')
        plt.rcParams['figure.figsize'] = (15, 10)
        plt.rcParams['font.size'] = 12

    def plot_comparison(
        self,
        results: Dict[str, Dict[str, float]],
        output_path: Optional[str] = None
    ):
        """
        Визуализация сравнения TTS систем (один пример).

        Args:
            results: Результаты сравнения
            output_path: Путь для сохранения графика

        Returns:
            Объект фигуры matplotlib
        """
        # Подготовка данных
        systems = list(results.keys())
        metrics = list(results[systems[0]].keys())

        # Создание DataFrame
        data = []
        for system in systems:
            for metric in metrics:
                data.append({
                    'Система': system,
                    'Метрика': metric,
                    'Значение': results[system][metric]
                })

        df = pd.DataFrame(data)

        # Создание графика
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Сравнение качества TTS систем', fontsize=16, fontweight='bold')

        # График 1: PESQ
        ax = axes[0, 0]
        pesq_data = df[df['Метрика'] == 'PESQ']
        bars = ax.bar(pesq_data['Система'], pesq_data['Значение'], color=['#4CAF50', '#2196F3'])
        ax.set_title('PESQ (воспринимаемое качество)', fontweight='bold')
        ax.set_ylabel('Значение')
        ax.set_ylim(0, 4.5)
        ax.grid(True, alpha=0.3, axis='y')
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}', ha='center', va='bottom')

        # График 2: STOI
        ax = axes[0, 1]
        stoi_data = df[df['Метрика'] == 'STOI']
        bars = ax.bar(stoi_data['Система'], stoi_data['Значение'], color=['#FF9800', '#9C27B0'])
        ax.set_title('STOI (разборчивость речи)', fontweight='bold')
        ax.set_ylabel('Значение')
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}', ha='center', va='bottom')

        # График 3: MCD
        ax = axes[0, 2]
        mcd_data = df[df['Метрика'] == 'MCD']
        bars = ax.bar(mcd_data['Система'], mcd_data['Значение'], color=['#F44336', '#E91E63'])
        ax.set_title('MCD (спектральное искажение)', fontweight='bold')
        ax.set_ylabel('Значение (меньше = лучше)')
        ax.grid(True, alpha=0.3, axis='y')
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}', ha='center', va='bottom')
        ax.text(0.02, 0.98, 'Меньше = лучше', transform=ax.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))

        # График 4: SpeakerSimilarity
        ax = axes[1, 0]
        speaker_data = df[df['Метрика'] == 'SpeakerSimilarity']
        bars = ax.bar(speaker_data['Система'], speaker_data['Значение'], color=['#00BCD4', '#009688'])
        ax.set_title('SpeakerSimilarity (сходство голосов)', fontweight='bold')
        ax.set_ylabel('Значение')
        ax.set_ylim(-1.0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}', ha='center', va='bottom')

        # График 5: PronunciationAccuracy
        ax = axes[1, 1]
        pron_data = df[df['Метрика'] == 'PronunciationAccuracy']
        bars = ax.bar(pron_data['Система'], pron_data['Значение'], color=['#8BC34A', '#CDDC39'])
        ax.set_title('PronunciationAccuracy (точность произношения)', fontweight='bold')
        ax.set_ylabel('Значение')
        ax.set_ylim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='y')
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.2f}', ha='center', va='bottom')

        # График 6: Сводная таблица
        ax = axes[1, 2]
        ax.axis('off')
        summary_text = "Сводная информация:\n\n"
        for system in systems:
            summary_text += f"{system}:\n"
            for metric in metrics:
                value = results[system][metric]
                summary_text += f"  {metric}: {value:.3f}\n"
            summary_text += "\n"

        ax.text(0.1, 0.95, summary_text, transform=ax.transAxes,
                verticalalignment='top', fontsize=10,
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"График сохранен: {output_path}")

        plt.show()
        return fig

    def plot_comparison_batch(
        self,
        results: Dict[str, List[Dict[str, float]]],
        output_path: Optional[str] = None
    ):
        """
        Визуализация результатов пакетного сравнения.

        Args:
            results: Результаты пакетного сравнения
            output_path: Путь для сохранения графика

        Returns:
            Объект фигуры matplotlib
        """
        # Подготовка данных
        systems = list(results.keys())
        n_samples = len(results[systems[0]])
        metrics = list(results[systems[0]][0].keys())

        # Создание DataFrame
        data = []
        for system in systems:
            for sample_idx in range(n_samples):
                for metric in metrics:
                    data.append({
                        'Система': system,
                        'Пример': sample_idx + 1,
                        'Метрика': metric,
                        'Значение': results[system][sample_idx][metric]
                    })

        df = pd.DataFrame(data)

        # Создание графиков для каждой метрики
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Сравнение TTS систем (пакетное)', fontsize=16, fontweight='bold')

        for idx, metric in enumerate(metrics):
            row = idx // 3
            col = idx % 3

            ax = axes[row, col]
            metric_data = df[df['Метрика'] == metric]

            # Сводная статистика по системам
            summary = metric_data.groupby('Система')['Значение'].agg(['mean', 'std']).reset_index()

            bars = ax.bar(summary['Система'], summary['mean'], yerr=summary['std'],
                         capsize=5, color=['#4CAF50', '#2196F3'], alpha=0.7)
            ax.set_title(f'{metric}', fontweight='bold')
            ax.set_ylabel('Среднее значение')
            ax.grid(True, alpha=0.3, axis='y')

            # Добавление значений
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}', ha='center', va='bottom', fontweight='bold')

            # Специальные пояснения
            if metric == 'MCD':
                ax.text(0.02, 0.98, 'Меньше = лучше', transform=ax.transAxes,
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))

        # Удаляем лишние subplots
        if len(metrics) < 6:
            for idx in range(len(metrics), 6):
                row = idx // 3
                col = idx % 3
                fig.delaxes(axes[row, col])

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"График сохранен: {output_path}")

        plt.show()
        return fig

    def plot_metric_comparison(
        self,
        results: Dict[str, Dict[str, float]],
        metric: str,
        output_path: Optional[str] = None
    ):
        """
        Визуализация одной метрики для всех систем.

        Args:
            results: Результаты сравнения
            metric: Название метрики
            output_path: Путь для сохранения графика

        Returns:
            Объект фигуры matplotlib
        """
        systems = list(results.keys())
        values = [results[system][metric] for system in systems]

        fig, ax = plt.subplots(figsize=(10, 6))

        colors = ['#4CAF50', '#2196F3', '#FF9800', '#9C27B0', '#F44336']
        bars = ax.bar(systems, values, color=colors[:len(systems)])

        ax.set_title(f'Сравнение: {metric}', fontsize=14, fontweight='bold')
        ax.set_ylabel('Значение', fontsize=12)
        ax.grid(True, alpha=0.3, axis='y')

        # Добавление значений
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontweight='bold')

        # Специальные пояснения
        if metric == 'MCD':
            ax.text(0.02, 0.98, 'Меньше = лучше', transform=ax.transAxes,
                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.3))

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"График сохранен: {output_path}")

        plt.show()
        return fig
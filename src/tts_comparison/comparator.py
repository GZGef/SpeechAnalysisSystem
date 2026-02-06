"""
Модуль сравнения TTS систем
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from tqdm import tqdm

from .audio_loader import AudioLoader
from .metrics_calculator import MetricsCalculator
from .visualizer import TTSVisualizer
from .reporter import ReportGenerator


class TTSComparator:
    """
    Класс для сравнения качества разных систем синтеза речи (TTS).
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        use_tqdm: bool = True
    ):
        """
        Инициализация компаратора TTS.

        Args:
            sample_rate: Частота дискретизации в Гц
            use_tqdm: Использовать прогресс-бар
        """
        self.sample_rate = sample_rate
        self.use_tqdm = use_tqdm

        # Инициализация компонентов
        self.audio_loader = AudioLoader(sample_rate)
        self.metrics_calculator = MetricsCalculator(sample_rate)
        self.visualizer = TTSVisualizer()
        self.report_generator = ReportGenerator()

    def compare_systems(
        self,
        reference_audio: str,
        synth_audio_dict: Dict[str, str],
        reference_text: str,
        synth_text_dict: Optional[Dict[str, str]] = None
    ) -> Dict[str, Dict[str, float]]:
        """
        Сравнение нескольких TTS систем.

        Args:
            reference_audio: Путь к референсному аудио
            synth_audio_dict: Словарь {название_системы: путь_к_аудио}
            reference_text: Референсный текст
            synth_text_dict: Словарь {название_системы: синтезированный_текст}

        Returns:
            Словарь с метриками для каждой системы
        """
        if synth_text_dict is None:
            synth_text_dict = {}

        # Загрузка референсного аудио
        ref_audio = self.audio_loader.load(reference_audio)

        results = {}

        # Получение списка систем для сравнения
        systems = list(synth_audio_dict.keys())
        if self.use_tqdm:
            systems = tqdm(systems, desc="Сравнение TTS систем")

        for system_name in systems:
            synth_audio_path = synth_audio_dict[system_name]

            try:
                # Загрузка синтезированного аудио
                synth_audio = self.audio_loader.load(synth_audio_path)

                # Получение синтезированного текста
                synth_text = synth_text_dict.get(system_name, reference_text)

                # Вычисление метрик
                metrics = self.metrics_calculator.calculate_all_metrics(
                    ref_audio=ref_audio,
                    synth_audio=synth_audio,
                    ref_text=reference_text,
                    synth_text=synth_text
                )

                results[system_name] = metrics

            except Exception as e:
                print(f"Ошибка при обработке {system_name}: {e}")
                results[system_name] = {
                    'PESQ': 0.0,
                    'STOI': 0.0,
                    'MCD': float('inf'),
                    'SpeakerSimilarity': 0.0,
                    'PronunciationAccuracy': 0.0
                }

        return results

    def compare_batch(
        self,
        reference_audios: List[str],
        synth_audios_dict: Dict[str, List[str]],
        reference_texts: List[str],
        synth_texts_dict: Optional[Dict[str, List[str]]] = None
    ) -> Dict[str, List[Dict[str, float]]]:
        """
        Пакетное сравнение TTS систем на нескольких примерах.

        Args:
            reference_audios: Список путей к референсным аудио
            synth_audios_dict: Словарь {название_системы: [пути_к_аудио]}
            reference_texts: Список референсных текстов
            synth_texts_dict: Словарь {название_системы: [синтезированные_тексты]}

        Returns:
            Словарь {название_системы: [список_метрик_для_каждого_примера]}
        """
        if synth_texts_dict is None:
            synth_texts_dict = {}

        n_samples = len(reference_audios)
        results = {system: [] for system in synth_audios_dict.keys()}

        # Получение итератора
        iterator = range(n_samples)
        if self.use_tqdm:
            iterator = tqdm(iterator, desc="Пакетное сравнение")

        for idx in iterator:
            ref_audio = reference_audios[idx]
            ref_text = reference_texts[idx]

            for system_name, synth_audios in synth_audios_dict.items():
                if idx >= len(synth_audios):
                    continue

                synth_audio = synth_audios[idx]
                synth_text = synth_texts_dict.get(system_name, [])[idx] if system_name in synth_texts_dict else ref_text

                try:
                    # Загрузка аудио
                    ref_audio_data = self.audio_loader.load(ref_audio)
                    synth_audio_data = self.audio_loader.load(synth_audio)

                    # Вычисление метрик
                    metrics = self.metrics_calculator.calculate_all_metrics(
                        ref_audio=ref_audio_data,
                        synth_audio=synth_audio_data,
                        ref_text=ref_text,
                        synth_text=synth_text
                    )

                    results[system_name].append(metrics)

                except Exception as e:
                    print(f"Ошибка при обработке {system_name}, пример {idx}: {e}")
                    results[system_name].append({
                        'PESQ': 0.0,
                        'STOI': 0.0,
                        'MCD': float('inf'),
                        'SpeakerSimilarity': 0.0,
                        'PronunciationAccuracy': 0.0
                    })

        return results

    def generate_comparison_report(
        self,
        results: Dict[str, Dict[str, float]],
        output_path: str,
        reference_text: str = None
    ) -> None:
        """
        Генерация отчета о сравнении TTS систем.

        Args:
            results: Результаты сравнения
            output_path: Путь для сохранения отчета
            reference_text: Референсный текст (опционально)
        """
        self.report_generator.generate_report(results, output_path, reference_text)

    def plot_comparison(
        self,
        results: Dict[str, Dict[str, float]],
        output_path: Optional[str] = None
    ):
        """
        Визуализация результатов сравнения.

        Args:
            results: Результаты сравнения
            output_path: Путь для сохранения графика (опционально)

        Returns:
            Объект фигуры matplotlib
        """
        return self.visualizer.plot_comparison(results, output_path)

    def plot_comparison_batch(
        self,
        results: Dict[str, List[Dict[str, float]]],
        output_path: Optional[str] = None
    ):
        """
        Визуализация результатов пакетного сравнения.

        Args:
            results: Результаты пакетного сравнения
            output_path: Путь для сохранения графика (опционально)

        Returns:
            Объект фигуры matplotlib
        """
        return self.visualizer.plot_comparison_batch(results, output_path)

    def get_summary_statistics(
        self,
        results: Dict[str, Dict[str, float]]
    ) -> pd.DataFrame:
        """
        Получение сводной статистики по результатам сравнения.

        Args:
            results: Результаты сравнения

        Returns:
            DataFrame со статистикой
        """
        data = []

        for system_name, metrics in results.items():
            for metric_name, value in metrics.items():
                data.append({
                    'Система': system_name,
                    'Метрика': metric_name,
                    'Значение': value
                })

        return pd.DataFrame(data)

    def get_winner(
        self,
        results: Dict[str, Dict[str, float]],
        metric: str = 'PESQ'
    ) -> str:
        """
        Определение победителя по выбранной метрике.

        Args:
            results: Результаты сравнения
            metric: Название метрики

        Returns:
            Название лучшей системы
        """
        if metric not in ['PESQ', 'STOI', 'SpeakerSimilarity', 'PronunciationAccuracy']:
            # Для MCD меньше = лучше
            return min(results.keys(), key=lambda k: results[k].get(metric, float('inf')))
        else:
            # Для остальных больше = лучше
            return max(results.keys(), key=lambda k: results[k].get(metric, 0.0))
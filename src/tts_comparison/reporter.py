"""
Модуль генерации отчетов о сравнении TTS систем
"""

import os
from typing import Dict, Optional
import pandas as pd


class ReportGenerator:
    """
    Класс для генерации отчетов о сравнении TTS систем.
    """

    def __init__(self):
        """Инициализация генератора отчетов."""
        pass

    def generate_report(
        self,
        results: Dict[str, Dict[str, float]],
        output_path: str,
        reference_text: str = None
    ) -> None:
        """
        Генерация HTML отчета о сравнении TTS систем.

        Args:
            results: Результаты сравнения
            output_path: Путь для сохранения отчета (.html)
            reference_text: Референсный текст (опционально)
        """
        # Создание DataFrame для удобства
        data = []
        for system_name, metrics in results.items():
            for metric_name, value in metrics.items():
                data.append({
                    'Система': system_name,
                    'Метрика': metric_name,
                    'Значение': value
                })

        df = pd.DataFrame(data)

        # Определение победителей по каждой метрике
        winners = {}
        metrics = list(results[list(results.keys())[0]].keys())
        for metric in metrics:
            if metric == 'MCD':
                # Для MCD меньше = лучше
                winner = min(results.keys(), key=lambda k: results[k].get(metric, float('inf')))
            else:
                # Для остальных больше = лучше
                winner = max(results.keys(), key=lambda k: results[k].get(metric, 0.0))
            winners[metric] = winner

        # Генерация HTML
        html_content = self._generate_html_content(
            df, results, winners, reference_text
        )

        # Сохранение файла
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        print(f"Отчет сохранен: {output_path}")

    def _generate_html_content(
        self,
        df: pd.DataFrame,
        results: Dict[str, Dict[str, float]],
        winners: Dict[str, str],
        reference_text: str = None
    ) -> str:
        """
        Генерация HTML контента.

        Args:
            df: DataFrame с данными
            results: Результаты сравнения
            winners: Победители по метрикам
            reference_text: Референсный текст

        Returns:
            HTML строка
        """
        # Создание таблицы с результатами
        results_table = df.pivot(index='Система', columns='Метрика', values='Значение')

        # HTML шаблон
        html_template = f"""
        <!DOCTYPE html>
        <html lang="ru">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Отчет о сравнении TTS систем</title>
            <style>
                body {{
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    margin: 40px;
                    background-color: #f5f5f5;
                    color: #333;
                }}
                .container {{
                    max-width: 1200px;
                    margin: 0 auto;
                    background-color: white;
                    padding: 30px;
                    border-radius: 10px;
                    box-shadow: 0 2px 10px rgba(0,0,0,0.1);
                }}
                h1 {{
                    color: #2c3e50;
                    border-bottom: 3px solid #3498db;
                    padding-bottom: 10px;
                }}
                h2 {{
                    color: #34495e;
                    margin-top: 30px;
                    border-left: 4px solid #3498db;
                    padding-left: 10px;
                }}
                table {{
                    width: 100%;
                    border-collapse: collapse;
                    margin: 20px 0;
                    font-size: 14px;
                }}
                th, td {{
                    padding: 12px;
                    text-align: center;
                    border: 1px solid #ddd;
                }}
                th {{
                    background-color: #3498db;
                    color: white;
                    font-weight: bold;
                }}
                tr:nth-child(even) {{
                    background-color: #f8f9fa;
                }}
                tr:hover {{
                    background-color: #e8f4f8;
                }}
                .winner {{
                    background-color: #d4edda !important;
                    font-weight: bold;
                    color: #155724;
                }}
                .metric-info {{
                    background-color: #fff3cd;
                    padding: 15px;
                    border-radius: 5px;
                    margin: 20px 0;
                    border-left: 4px solid #ffc107;
                }}
                .summary {{
                    background-color: #e7f3ff;
                    padding: 20px;
                    border-radius: 5px;
                    margin: 20px 0;
                    border-left: 4px solid #2196F3;
                }}
                .reference-text {{
                    background-color: #f0f8ff;
                    padding: 15px;
                    border-radius: 5px;
                    margin: 20px 0;
                    border-left: 4px solid #007bff;
                    font-style: italic;
                }}
                .metric-value {{
                    font-weight: bold;
                }}
                .footer {{
                    margin-top: 40px;
                    padding-top: 20px;
                    border-top: 1px solid #ddd;
                    text-align: center;
                    color: #777;
                    font-size: 12px;
                }}
                .highlight {{
                    background-color: #fff9c4;
                    padding: 2px 5px;
                    border-radius: 3px;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>📊 Отчет о сравнении TTS систем</h1>
                
                {f'<div class="reference-text"><strong>Референсный текст:</strong><br>{reference_text}</div>' if reference_text else ''}
                
                <div class="summary">
                    <h2>📋 Сводная информация</h2>
                    <p><strong>Количество систем для сравнения:</strong> {len(results)}</p>
                    <p><strong>Количество метрик:</strong> {len(list(results[list(results.keys())[0]].keys()))}</p>
                </div>
                
                <h2>📈 Результаты сравнения</h2>
                {results_table.to_html(classes='results-table', float_format='%.4f')}
                
                <h2>🏆 Победители по метрикам</h2>
                <table>
                    <tr>
                        <th>Метрика</th>
                        <th>Победитель</th>
                        <th>Значение</th>
                    </tr>
                    {"".join([f"""
                    <tr>
                        <td>{metric}</td>
                        <td class="winner">{winner}</td>
                        <td class="winner metric-value">{results[winner][metric]:.4f}</td>
                    </tr>
                    """ for metric, winner in winners.items()])}
                </table>
                
                <div class="metric-info">
                    <h3>ℹ️ Интерпретация метрик</h3>
                    <ul>
                        <li><strong>PESQ</strong> (0.0-4.5): Воспринимаемое качество речи. Выше = лучше.</li>
                        <li><strong>STOI</strong> (0.0-1.0): Разборчивость речи. Выше = лучше.</li>
                        <li><strong>MCD</strong> (0-∞): Спектральное искажение. Меньше = лучше.</li>
                        <li><strong>SpeakerSimilarity</strong> (-1.0-1.0): Сходство голосов. Выше = лучше.</li>
                        <li><strong>PronunciationAccuracy</strong> (0.0-1.0): Точность произношения. Выше = лучше.</li>
                    </ul>
                </div>
                
                <div class="footer">
                    Сгенерировано автоматически системой анализа речи<br>
                    Дата: {pd.Timestamp.now().strftime('%d.%m.%Y %H:%M:%S')}
                </div>
            </div>
        </body>
        </html>
        """

        return html_template

    def generate_text_report(
        self,
        results: Dict[str, Dict[str, float]],
        output_path: str,
        reference_text: str = None
    ) -> None:
        """
        Генерация текстового отчета.

        Args:
            results: Результаты сравнения
            output_path: Путь для сохранения отчета (.txt)
            reference_text: Референсный текст (опционально)
        """
        lines = []
        lines.append("=" * 80)
        lines.append("ОТЧЕТ О СРАВНЕНИИ TTS СИСТЕМ")
        lines.append("=" * 80)
        lines.append("")

        if reference_text:
            lines.append("Референсный текст:")
            lines.append(f'"{reference_text}"')
            lines.append("")

        lines.append(f"Количество систем: {len(results)}")
        lines.append("")

        # Результаты по системам
        for system_name, metrics in results.items():
            lines.append("-" * 80)
            lines.append(f"Система: {system_name}")
            lines.append("-" * 80)
            for metric_name, value in metrics.items():
                lines.append(f"  {metric_name:25s}: {value:8.4f}")
            lines.append("")

        # Определение победителей
        lines.append("=" * 80)
        lines.append("ПОБЕДИТЕЛИ ПО МЕТРИКАМ")
        lines.append("=" * 80)
        lines.append("")

        metrics = list(results[list(results.keys())[0]].keys())
        for metric in metrics:
            if metric == 'MCD':
                winner = min(results.keys(), key=lambda k: results[k].get(metric, float('inf')))
            else:
                winner = max(results.keys(), key=lambda k: results[k].get(metric, 0.0))
            lines.append(f"{metric:25s}: {winner:20s} ({results[winner][metric]:8.4f})")

        lines.append("")
        lines.append("=" * 80)
        lines.append(f"Дата отчета: {pd.Timestamp.now().strftime('%d.%m.%Y %H:%M:%S')}")
        lines.append("=" * 80)

        # Сохранение файла
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

        print(f"Текстовый отчет сохранен: {output_path}")
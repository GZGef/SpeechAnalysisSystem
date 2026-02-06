"""
Модуль классификации языка речи
"""

import numpy as np
from typing import Optional, Tuple, List
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


class LanguageDetector:
    """
    Класс для классификации языка речи на основе MFCC признаков.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        random_state: int = 42,
        use_pretrained: bool = False
    ):
        """
        Инициализация детектора языка.

        Args:
            n_estimators: Количество деревьев в случайном лесу
            random_state: Сид для воспроизводимости
            use_pretrained: Использовать предобученную модель
        """
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.use_pretrained = use_pretrained
        self.classifier = None
        self.classes_ = None

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Обучение модели классификации языка.

        Args:
            X: Массив MFCC признаков (n_samples, n_features)
            y: Массив меток языков (n_samples,)
        """
        if len(X) != len(y):
            raise ValueError("Количество признаков и меток должно совпадать")

        # Создание и обучение классификатора
        self.classifier = RandomForestClassifier(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=-1
        )

        self.classifier.fit(X, y)
        self.classes_ = self.classifier.classes_

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Предсказание языка для новых данных.

        Args:
            X: Массив MFCC признаков (n_samples, n_features)

        Returns:
            Массив предсказанных языков
        """
        if self.classifier is None:
            raise RuntimeError("Модель не обучена. Сначала вызовите train()")

        return self.classifier.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Предсказание вероятностей классов.

        Args:
            X: Массив MFCC признаков (n_samples, n_features)

        Returns:
            Массив вероятностей (n_samples, n_classes)
        """
        if self.classifier is None:
            raise RuntimeError("Модель не обучена. Сначала вызовите train()")

        return self.classifier.predict_proba(X)

    def detect(self, mfcc_features: np.ndarray) -> Tuple[str, float]:
        """
        Определение языка для одного аудиофайла.

        Args:
            mfcc_features: MFCC признаки (flatten)

        Returns:
            Кортеж (язык, уверенность)
        """
        if self.classifier is None:
            raise RuntimeError("Модель не обучена. Сначала вызовите train()")

        # Преобразование в 2D массив
        features_2d = mfcc_features.reshape(1, -1)

        # Предсказание
        prediction = self.classifier.predict(features_2d)[0]
        probabilities = self.classifier.predict_proba(features_2d)[0]

        # Уверенность (максимальная вероятность)
        confidence = float(np.max(probabilities))

        return str(prediction), confidence

    def detect_file(self, audio_path: str, extractor=None) -> Tuple[str, float]:
        """
        Определение языка для аудиофайла.

        Args:
            audio_path: Путь к аудиофайлу
            extractor: Экстрактор MFCC (если None, создается стандартный)

        Returns:
            Кортеж (язык, уверенность)
        """
        if extractor is None:
            from .mfcc_extractor import MFCCExtractor
            extractor = MFCCExtractor()

        mfcc_features = extractor.extract(audio_path)
        return self.detect(mfcc_features)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        """
        Оценка качества модели.

        Args:
            X: Массив MFCC признаков
            y: Массив истинных меток

        Returns:
            Словарь с метриками
        """
        if self.classifier is None:
            raise RuntimeError("Модель не обучена. Сначала вызовите train()")

        from sklearn.metrics import accuracy_score, classification_report

        predictions = self.predict(X)
        accuracy = accuracy_score(y, predictions)
        report = classification_report(y, predictions, output_dict=True)

        return {
            'accuracy': float(accuracy),
            'classification_report': report
        }

    def save_model(self, path: str) -> None:
        """
        Сохранение модели на диск.

        Args:
            path: Путь для сохранения
        """
        import joblib

        if self.classifier is None:
            raise RuntimeError("Модель не обучена. Сначала вызовите train()")

        model_data = {
            'classifier': self.classifier,
            'classes': self.classes_,
            'n_estimators': self.n_estimators,
            'random_state': self.random_state
        }

        joblib.dump(model_data, path)

    def load_model(self, path: str) -> None:
        """
        Загрузка модели с диска.

        Args:
            path: Путь к файлу модели
        """
        import joblib

        model_data = joblib.load(path)
        self.classifier = model_data['classifier']
        self.classes_ = model_data['classes']
        self.n_estimators = model_data['n_estimators']
        self.random_state = model_data['random_state']
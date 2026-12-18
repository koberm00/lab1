"""Лабораторная №4: классификация с помощью случайного леса.

Функция получает уже готовое разбиение на обучение и тест. Подбор модели
выполнен отдельно на части обучающих данных: см. experiments.py и REPORT.md.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from grader_contracts.ensembles import EnsembleInput, EnsembleResult


def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    """Обучить выбранный лес на train и оценить его на test.

    Случайный лес — ансамбль деревьев решений. Деревья обучаются на
    случайных выборках объектов и рассматривают случайные подмножества
    признаков. Итоговая вероятность — среднее вероятностей всех деревьев.
    """
    # X — таблица признаков: строки = объекты, столбцы = признаки.
    # y — правильные классы (0 или 1). ravel() превращает (n, 1) в (n,).
    X_train = np.asarray(data.train_features, dtype=float)
    y_train = np.asarray(data.train_target).ravel()
    X_test = np.asarray(data.test_features, dtype=float)
    y_test = np.asarray(data.test_target).ravel()

    # Гиперпараметры зафиксированы заранее по проверочной части train:
    # n_estimators — число деревьев; больше деревьев стоит больше времени.
    # max_depth — максимальная глубина дерева; ограничение сдерживает сложность.
    # min_samples_leaf — минимум объектов в листе; это сглаживает прогнозы.
    # random_state делает случайные выборки воспроизводимыми при прочих равных.
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        random_state=data.random_seed,
        n_jobs=-1,
    )

    # В fit передаём только обучающие признаки и метки. Значения теста
    # не участвуют в подборе деревьев или гиперпараметров функции.
    model.fit(X_train, y_train)

    # predict_proba возвращает столбец для каждого класса в порядке classes_.
    # Ищем именно класс 1, не предполагая его позицию вслепую.
    # Если среди обучающих данных нет класса 1, обучить бинарную задачу нельзя.
    if len(model.classes_) != 2 or 1 not in model.classes_:
        raise ValueError("В обучающей выборке нужны оба класса: 0 и 1")
    if 0 not in model.classes_:
        raise ValueError("Ожидаются метки классов 0 и 1")
    positive_column = int(np.flatnonzero(model.classes_ == 1)[0])
    probabilities = model.predict_proba(X_test)[:, positive_column]

    # Порог 0.5: вероятность >= 0.5 относим к классу 1, иначе — к 0.
    # Для ROC-AUC оставляем исходные вероятности, не бинарные метки.
    predictions = (probabilities >= 0.5).astype(int)

    # Сравниваем прогнозы с правильными ответами ТОЛЬКО для оценки.
    # zero_division=0 предотвращает ошибку, если положительных прогнозов нет.
    return EnsembleResult(
        model_name="Random Forest: 300 деревьев, глубина 8",
        probabilities=probabilities.tolist(),
        predictions=predictions.tolist(),
        roc_auc=float(roc_auc_score(y_test, probabilities)),
        accuracy=float(accuracy_score(y_test, predictions)),
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        f1=float(f1_score(y_test, predictions, zero_division=0)),
    )

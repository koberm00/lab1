"""Лабораторная №3: собственные линейные модели.

Реализованы:
  1. Линейная регрессия с пакетным градиентным спуском (Batch GD).
  2. Бинарная логистическая регрессия с пакетным GD.
  3. Сравнение своей логистики с DecisionTree и KNN из sklearn.

ВАЖНО: внутри train_linear_regression и train_logistic_classifier
sklearn НЕ используется — только numpy. Градиентный спуск реализован вручную.
"""

import numpy as np

# ------------------------------------------------------------------
# Импорты из контракта — их нельзя менять.
# Контракт задаёт входные данные и формат результата.
# check.py создаёт RegressionInput / ClassificationInput и ожидает
# обратно RegressionResult / ClassificationResult / BaselineComparisonResult
# с конкретными полями. Переименование полей сломает проверку.
# ------------------------------------------------------------------
from grader_contracts.linear_models import (
    BaselineComparisonResult,   # результат сравнения: своя модель, дерево и KNN
    ClassificationInput,        # вход для классификатора (train/test + lr/epochs)
    ClassificationMetrics,      # контейнер метрик (roc_auc, accuracy, ...)
    ClassificationResult,       # выход классификатора
    RegressionInput,            # вход для регрессии
    RegressionResult,           # выход регрессии
)

# ------------------------------------------------------------------
# sklearn разрешён ТОЛЬКО в compare_classical_models и для метрик.
# Внутри двух собственных моделей его быть не должно.
# ------------------------------------------------------------------
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.preprocessing import StandardScaler


# ==================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ==================================================================

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Сигмоида: превращает любое число z в вероятность от 0 до 1.

    ФОРМУЛА: sigma(z) = 1 / (1 + e^(-z))

    При больших |z| обычная формула может переполнить экспоненту.
    Считаем каждую формулу только для подходящих элементов: np.where
    здесь не годится, потому что он сначала вычисляет обе ветки целиком.
    """
    z = np.asarray(z, dtype=float)
    result = np.empty_like(z)
    positive = z >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    result[~positive] = exp_z / (1.0 + exp_z)
    return result



def _standardize_train_test(X_train: np.ndarray, X_test: np.ndarray):
    """Z-score стандартизация: x' = (x - mean) / std.

    ЗАЧЕМ НУЖНО:
      Градиентный спуск плохо работает, если признаки разного масштаба
      (рост ~180, вес ~80, возраст ~30). Поверхность потерь становится
      вытянутой, GD "зигзагует": по одному признаку шаг большой,
      по другому — маленький. Обучение либо расходится, либо идёт медленно.
      Стандартизация делает все признаки со средним 0 и разбросом 1.

    ВАЖНО (защита от data leakage):
      mean и std считаем ТОЛЬКО на train. Тест масштабируем ТЕМИ ЖЕ
      значениями. Если считать по train+test вместе — тест "протечёт"
      в параметры масштабирования, и оценка на тесте будет нечестно
      завышенной.

    Возвращает: (X_train_scaled, X_test_scaled).
    """
    mean = X_train.mean(axis=0)  # среднее по каждому столбцу (вектор длины d)
    std = X_train.std(axis=0)    # std по каждому столбцу (вектор длины d)

    # Защита от деления на ноль: если признак константный (std=0),
    # деление на 0 даст inf/nan. Ставим 1 — признак не изменится
    # (после вычитания среднего он и так станет нулём).
    std[std == 0] = 1.0

    # Применяем ОДНИ И ТЕ ЖЕ mean и std к train и test.
    return (X_train - mean) / std, (X_test - mean) / std


def _weights_in_original_scale(weights, bias, X_train):
    """Возвращает те же параметры модели для исходных, не масштабированных X.

    При обучении z = ((X - mean) / std) @ weights + bias.
    Раскрываем скобки, чтобы пользователь мог прямо подставить исходные
    признаки в z = X @ original_weights + original_bias. Средние и разброс
    берём только по train, как и при масштабировании.
    """
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0  # то же правило, что и в _standardize_train_test
    original_weights = weights / std
    original_bias = bias - mean @ original_weights
    return original_weights, float(original_bias)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> ClassificationMetrics:
    """Считает все метрики классификации разом.

    Аргументы:
      y_true  — истинные метки (0/1).
      y_pred  — бинарные предсказания (0/1) -> для accuracy, precision,
                recall, f1.
      y_proba — вероятности (0..1) -> ТОЛЬКО для ROC-AUC
                (он измеряет качество ранжирования, а не бинаризации).

    zero_division=0:
      Если модель никогда не предсказала класс 1, precision = 0/0.
      Без параметра sklearn даст warning и 0.0. zero_division=0 явно
      говорит "ставь 0, не шуми".

    float(...):
      sklearn возвращает np.float64. Явно приводим к Python float —
      страховка от несовпадения типов при сериализации в JSON.
    """
    return ClassificationMetrics(
        roc_auc=float(roc_auc_score(y_true, y_proba)),          # площадь под ROC
        accuracy=float(accuracy_score(y_true, y_pred)),         # доля верных
        precision=float(precision_score(y_true, y_pred, zero_division=0)),  # TP/(TP+FP)
        recall=float(recall_score(y_true, y_pred, zero_division=0)),        # TP/(TP+FN)
        f1=float(f1_score(y_true, y_pred, zero_division=0)),                # 2PR/(P+R)
    )


# ==================================================================
# 1. ЛИНЕЙНАЯ РЕГРЕССИЯ (свой Batch GD)
# ==================================================================

def train_linear_regression(data: RegressionInput) -> RegressionResult:
    """Собственная линейная регрессия с пакетным градиентным спуском.

    МОДЕЛЬ:    y_hat = X @ w + b
    ПОТЕРИ:    MSE = (1/n) * sum((y_hat - y)^2)
    ГРАДИЕНТ:  dw = (2/n) * X^T @ (y_hat - y)
               db = (2/n) * sum(y_hat - y)
    ОБНОВЛЕНИЕ: w := w - lr * dw,  b := b - lr * db
    """
    # --- 1. Подготовка данных -------------------------------------
    # np.asarray(..., dtype=float) — приводим к numpy-массиву float,
    # даже если контракт дал список или int.
    # .ravel() — делает из (n,1) одномерный (n,). Нужно, чтобы
    # y_train имел ту же форму, что и y_pred = X @ w + b (вектор (n,)).
    X_train = np.asarray(data.train_features, dtype=float)
    y_train = np.asarray(data.train_target, dtype=float).ravel()
    X_test = np.asarray(data.test_features, dtype=float)
    # y_test здесь не нужен — прогнозы вернём, а метрики посчитает check.py.

    # --- 2. Масштабирование --------------------------------------
    # _s = "scaled". Дальше везде используем X_train_s / X_test_s,
    # а не исходные X_train / X_test (иначе масштабы не совпадут).
    X_train_s, X_test_s = _standardize_train_test(X_train, X_test)

    # --- 3. Инициализация параметров -----------------------------
    n_samples, n_features = X_train_s.shape  # (8000, 5)
    weights = np.zeros(n_features)           # вектор (5,), старт с нулей
    bias = 0.0                               # скаляр

    # Параметры обучения берём из контракта, НЕ хардкодим.
    # В check.py: learning_rate=0.05, epochs=800.
    lr = float(data.learning_rate)
    epochs = int(data.epochs)
    loss_history: list[float] = []  # сюда пишем MSE на каждой эпохе

    # --- 4. Цикл градиентного спуска -----------------------------
    for _ in range(epochs):
        # Прямой проход: линейная комбинация.
        # X_train_s (8000,5) @ weights (5,) -> (8000,)
        # + bias — broadcasting: скаляр прибавляется к каждому элементу.
        y_pred = X_train_s @ weights + bias
        error = y_pred - y_train  # вектор ошибок (8000,)

        # Считаем MSE ДО обновления весов — потери на текущих параметрах.
        # loss_history[0] — при нулевых весах (большие),
        # loss_history[-1] — перед последним обновлением весов.
        mse = float(np.mean(error ** 2))
        loss_history.append(mse)

        # Обратный проход: градиенты MSE.
        # X_train_s.T (5,8000) @ error (8000,) -> (5,) — "взвешенная
        # сумма ошибок по каждому признаку".
        # Множитель 2/n — из производной квадрата.
        dw = (2.0 / n_samples) * (X_train_s.T @ error)
        db = (2.0 / n_samples) * float(np.sum(error))

        # Шаг градиентного спуска: w := w - lr * dw.
        # -= — in-place, не создаёт новый массив.
        weights -= lr * dw
        bias -= lr * db

    # --- 5. Прогноз на тесте -------------------------------------
    # Те же обученные weights и bias, но ТЕСТОВЫЕ признаки,
    # масштабированные тем же mean/std, что и train.
    predictions = X_test_s @ weights + bias

    # Переводим параметры в исходный масштаб: теперь predictions можно
    # воспроизвести формулой X_test @ weights + bias без скрытого scaler.
    weights, bias = _weights_in_original_scale(weights, bias, X_train)

    # --- 6. Возврат в формате контракта --------------------------
    # .tolist() — numpy-массив -> Python-список (нужно для JSON).
    # float(bias) — np.float64 -> Python float.
    return RegressionResult(
        weights=weights.tolist(),
        bias=float(bias),
        loss_history=loss_history,
        predictions=predictions.tolist(),
    )


# ==================================================================
# 2. ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ (свой Batch GD)
# ==================================================================

def train_logistic_classifier(data: ClassificationInput) -> ClassificationResult:
    """Собственный бинарный логистический классификатор с Batch GD.

    МОДЕЛЬ:    p = sigmoid(X @ w + b)   (вероятность класса 1)
    ПОТЕРИ:    BCE = -(1/n) * sum(y*log(p) + (1-y)*log(1-p))
    ГРАДИЕНТ:  dw = (1/n) * X^T @ (p - y)
               db = (1/n) * sum(p - y)
    ОБНОВЛЕНИЕ: w := w - lr * dw,  b := b - lr * db

    Почему у BCE множитель 1/n, а у MSE 2/n:
      при дифференцировании сигмоиды появляется p(1-p), который
      сокращается со знаменателем BCE. Двойки от квадрата нет.
      Остаётся чистое (p - y).
    """
    # --- 1. Подготовка данных ------------------------------------
    X_train = np.asarray(data.train_features, dtype=float)
    y_train = np.asarray(data.train_target, dtype=float).ravel()
    X_test = np.asarray(data.test_features, dtype=float)

    # --- 2. Масштабирование --------------------------------------
    X_train_s, X_test_s = _standardize_train_test(X_train, X_test)

    # --- 3. Инициализация ----------------------------------------
    n_samples, n_features = X_train_s.shape
    weights = np.zeros(n_features)
    bias = 0.0

    lr = float(data.learning_rate)   # в check.py: 0.1
    epochs = int(data.epochs)        # в check.py: 1000
    loss_history: list[float] = []
    eps = 1e-15  # защита от log(0) = -inf

    # --- 4. Цикл градиентного спуска -----------------------------
    for _ in range(epochs):
        # Прямой проход: сначала линейная комбинация z, потом сигмоида.
        z = X_train_s @ weights + bias   # по одному числу на объект train
        p = _sigmoid(z)                  # вероятности класса 1

        # BCE с клиппингом: np.clip "обрезает" p до [eps, 1-eps],
        # чтобы log(0) не дал -inf, а градиент не стал nan.
        # Для y=1 остаётся log(p), для y=0 — log(1-p).
        p_clip = np.clip(p, eps, 1.0 - eps)
        loss = -float(np.mean(
            y_train * np.log(p_clip) + (1.0 - y_train) * np.log(1.0 - p_clip)
        ))
        loss_history.append(loss)

        # Градиенты BCE: error = p - y (вероятность минус истина).
        # В отличие от MSE здесь нет множителя 2: квадрат не используется.
        error = p - y_train
        dw = (1.0 / n_samples) * (X_train_s.T @ error)
        db = (1.0 / n_samples) * float(np.sum(error))

        # Шаг
        weights -= lr * dw
        bias -= lr * db

    # --- 5. Прогноз на тесте -------------------------------------
    # probas — вероятности (нужны для ROC-AUC),
    # preds  — бинарные предсказания по порогу 0.5 (для accuracy и др.).
    probas = _sigmoid(X_test_s @ weights + bias)
    preds = (probas >= 0.5).astype(int)  # bool -> int (0/1)

    # Возвращаем веса для исходных признаков: sigmoid(X_test @ w + b)
    # даёт те же вероятности, что и вычисление на масштабированных данных.
    weights, bias = _weights_in_original_scale(weights, bias, X_train)

    # --- 6. Возврат результата -----------------------------------
    return ClassificationResult(
        weights=weights.tolist(),
        bias=float(bias),
        loss_history=loss_history,
        probabilities=probas.tolist(),  # для ROC-AUC
        predictions=preds.tolist(),     # для accuracy/precision/recall/f1
    )


# ==================================================================
# 3. СРАВНЕНИЕ С КЛАССИЧЕСКИМИ МОДЕЛЯМИ
# ==================================================================

def compare_classical_models(data: ClassificationInput) -> BaselineComparisonResult:
    """Сравнивает свою логистику с DecisionTree и KNN из sklearn.

    Честность сравнения:
      - ОДИН И ТОТ ЖЕ split train/test, что и для своей модели.
      - ОДИН И ТОТ ЖЕ StandardScaler (fit на train, transform на test).
      - random_state=42 у моделей, где есть случайность.
    """
    # --- 1. Подготовка данных ------------------------------------
    # Здесь нужен и y_test — считаем метрики на тесте.
    X_train = np.asarray(data.train_features, dtype=float)
    y_train = np.asarray(data.train_target, dtype=float).ravel()
    X_test = np.asarray(data.test_features, dtype=float)
    y_test = np.asarray(data.test_target, dtype=float).ravel()

    # --- 2. Масштабирование через sklearn ------------------------
    # fit_transform на train (считает mean/std И применяет),
    # transform на test (ТОЛЬКО применяет, не пересчитывает!).
    # Если сделать fit_transform на тесте — это data leakage.
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # --- 3. Своя модель (для отчёта) -----------------------------
    # Вызываем свою функцию ещё раз (в check.py она уже вызывалась
    # в части 2). Дублирование вычислений, но compare_classical_models
    # становится самодостаточной.
    own = train_logistic_classifier(data)
    own_metrics = _metrics(
        y_test,
        np.array(own.predictions),    # список -> numpy
        np.array(own.probabilities),
    )

    # По условию поле logistic_regression — метрики НАШЕЙ модели,
    # а не готовой sklearn LogisticRegression. Именно с ней сравниваем
    # дерево и KNN на той же тестовой выборке.

    # --- 5. DecisionTreeClassifier -------------------------------
    # random_state=42 — дерево использует случайность при выборе
    # признаков/порогов, фиксируем для воспроизводимости.
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train_s, y_train)
    dt_metrics = _metrics(
        y_test,
        dt.predict(X_test_s),
        dt.predict_proba(X_test_s)[:, 1],
    )

    # --- 6. KNeighborsClassifier ---------------------------------
    # n_neighbors=5 — стандартное значение.
    # KNN ОЧЕНЬ чувствителен к масштабу (евклидово расстояние),
    # поэтому X_train_s / X_test_s обязательны.
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_s, y_train)
    knn_metrics = _metrics(
        y_test,
        knn.predict(X_test_s),
        knn.predict_proba(X_test_s)[:, 1],
    )

    # --- 7. Возвращаем ровно поля, предусмотренные контрактом ----
    # Название logistic_regression в контракте относится к своей модели.
    return BaselineComparisonResult(
        logistic_regression=own_metrics,
        decision_tree=dt_metrics,
        knn=knn_metrics,
    )
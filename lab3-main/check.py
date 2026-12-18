"""Самопроверка лабораторной №3: линейные модели."""

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

from grader_contracts.linear_models import RegressionInput, ClassificationInput
from linear_models import (
    train_linear_regression,
    train_logistic_classifier,
    compare_classical_models,
    _metrics,  # берём вспомогательную функцию для подсчёта метрик своей модели
)


def status(ok: bool) -> str:
    return "✅ OK" if ok else "❌ FAIL"


def main() -> None:
    # ============================================================
    # ЧАСТЬ 1. ЛИНЕЙНАЯ РЕГРЕССИЯ
    # ============================================================
    print("=" * 70)
    print("ЧАСТЬ 1. ЛИНЕЙНАЯ РЕГРЕССИЯ — Student_Performance.csv")
    print("=" * 70)

    df_reg = pd.read_csv("Student_Performance.csv")
    # Кодируем Yes/No -> 1/0
    df_reg["Extracurricular Activities"] = df_reg["Extracurricular Activities"].map({"Yes": 1, "No": 0})
    X = df_reg.drop(columns=["Performance Index"]).to_numpy(dtype=float)
    y = df_reg["Performance Index"].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    reg_input = RegressionInput(
        train_features=X_train, train_target=y_train,
        test_features=X_test, test_target=y_test,
        learning_rate=0.05, epochs=800,
    )
    reg_res = train_linear_regression(reg_input)
    test_mse = float(mean_squared_error(y_test, np.array(reg_res.predictions)))

    # --- Проверки ---
    print("\n[1] Форма данных")
    print(f"    train: {X_train.shape}, test: {X_test.shape}")
    print(f"    {status(X_train.shape[0] == 8000 and X_test.shape[0] == 2000)}  (ожидалось 8000 / 2000)")

    print("\n[2] Длина истории потерь")
    print(f"    получено : {len(reg_res.loss_history)}")
    print(f"    ожидается: 800 (== epochs)")
    print(f"    {status(len(reg_res.loss_history) == 800)}")

    print("\n[3] Loss падает (MSE уменьшается)")
    first_5 = reg_res.loss_history[:5]
    last_5 = reg_res.loss_history[-5:]
    print(f"    первые 5 MSE : {[round(x, 3) for x in first_5]}")
    print(f"    последние 5  : {[round(x, 3) for x in last_5]}")
    ok = last_5[-1] < first_5[0]
    print(f"    {status(ok)}  (MSE должен уменьшаться)")

    print("\n[4] MSE на тесте")
    print(f"    получено : {test_mse:.4f}")
    print(f"    ожидается: 3.0 .. 6.0  (типичный диапазон)")
    print(f"    {status(3.0 <= test_mse <= 6.0)}")

    print("\n[5] Размерности весов и прогнозов")
    print(f"    weights: {len(reg_res.weights)} (ожидается == {X_train.shape[1]})")
    print(f"    predictions: {len(reg_res.predictions)} (ожидается == {X_test.shape[0]})")
    print(f"    {status(len(reg_res.weights) == X_train.shape[1] and len(reg_res.predictions) == X_test.shape[0])}")

    # ============================================================
    # ЧАСТЬ 2. ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ
    # ============================================================
    print("\n" + "=" * 70)
    print("ЧАСТЬ 2. ЛОГИСТИЧЕСКАЯ РЕГРЕССИЯ — german.csv")
    print("=" * 70)

    df_clf = pd.read_csv("german.csv", sep=";")
    y_clf = df_clf["Creditability"].to_numpy(dtype=float)
    X_clf = df_clf.drop(columns=["Creditability"]).to_numpy(dtype=float)

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )

    clf_input = ClassificationInput(
        train_features=X_train_c, train_target=y_train_c,
        test_features=X_test_c, test_target=y_test_c,
        learning_rate=0.1, epochs=1000,
    )
    clf_res = train_logistic_classifier(clf_input)

    own_metrics = _metrics(
        y_test_c,
        np.array(clf_res.predictions),
        np.array(clf_res.probabilities),
    )

    print("\n[6] Длина истории BCE")
    print(f"    получено : {len(clf_res.loss_history)}")
    print(f"    ожидается: 1000 (== epochs)")
    print(f"    {status(len(clf_res.loss_history) == 1000)}")

    print("\n[7] BCE уменьшается (учится)")
    first_5 = clf_res.loss_history[:5]
    last_5 = clf_res.loss_history[-5:]
    print(f"    первые 5 : {[round(x, 4) for x in first_5]}")
    print(f"    последние 5: {[round(x, 4) for x in last_5]}")
    print(f"    {status(last_5[-1] < first_5[0])}")

    print("\n[8] Вероятности в диапазоне [0, 1]")
    probas = np.array(clf_res.probabilities)
    print(f"    min={probas.min():.4f}, max={probas.max():.4f}")
    print(f"    {status((probas >= 0).all() and (probas <= 1).all())}")

    print("\n[9] Бинарные предсказания содержат только 0 и 1")
    unique_vals = set(np.array(clf_res.predictions).astype(int).tolist())
    print(f"    уникальные значения: {unique_vals}")
    print(f"    {status(unique_vals.issubset({0, 1}))}")

    print("\n[10] Метрики СВОЕЙ логистической регрессии")
    print(f"    ROC-AUC  : получено={own_metrics.roc_auc:.4f}    ожидается 0.70 .. 0.85   {status(0.70 <= own_metrics.roc_auc <= 0.85)}")
    print(f"    Accuracy : получено={own_metrics.accuracy:.4f}   ожидается 0.68 .. 0.82   {status(0.68 <= own_metrics.accuracy <= 0.82)}")
    print(f"    Precision: получено={own_metrics.precision:.4f}  ожидается 0.65 .. 0.85   {status(0.65 <= own_metrics.precision <= 0.85)}")
    print(f"    Recall   : получено={own_metrics.recall:.4f}     ожидается 0.60 .. 0.90   {status(0.60 <= own_metrics.recall <= 0.90)}")
    print(f"    F1       : получено={own_metrics.f1:.4f}         ожидается 0.65 .. 0.85   {status(0.65 <= own_metrics.f1 <= 0.85)}")

    # ============================================================
    # ЧАСТЬ 3. СРАВНЕНИЕ С КЛАССИЧЕСКИМИ МОДЕЛЯМИ
    # ============================================================
    print("\n" + "=" * 70)
    print("ЧАСТЬ 3. СРАВНЕНИЕ С КЛАССИЧЕСКИМИ МОДЕЛЯМИ")
    print("=" * 70)

    cmp_res = compare_classical_models(clf_input)

    print("\n[11] Собственная логистическая регрессия")
    print(f"    ROC-AUC : {cmp_res.logistic_regression.roc_auc:.4f}")
    print(f"    Accuracy: {cmp_res.logistic_regression.accuracy:.4f}")
    print(f"    F1      : {cmp_res.logistic_regression.f1:.4f}")
    print(f"    {status(cmp_res.logistic_regression.accuracy > 0.7)}  (ожидается > 0.7)")

    print("\n[12] DecisionTreeClassifier")
    print(f"    ROC-AUC : {cmp_res.decision_tree.roc_auc:.4f}")
    print(f"    Accuracy: {cmp_res.decision_tree.accuracy:.4f}")
    print(f"    F1      : {cmp_res.decision_tree.f1:.4f}")
    print(f"    {status(cmp_res.decision_tree.accuracy > 0.65)}  (ожидается > 0.65)")

    print("\n[13] KNeighborsClassifier")
    print(f"    ROC-AUC : {cmp_res.knn.roc_auc:.4f}")
    print(f"    Accuracy: {cmp_res.knn.accuracy:.4f}")
    print(f"    F1      : {cmp_res.knn.f1:.4f}")
    print(f"    {status(cmp_res.knn.accuracy > 0.65)}  (ожидается > 0.65)")

    print("\n[14] Все три модели обучены и вернули метрики")
    ok = all(
        isinstance(m.accuracy, float) and 0 <= m.accuracy <= 1
        for m in [cmp_res.logistic_regression, cmp_res.decision_tree, cmp_res.knn]
    )
    print(f"    {status(ok)}")

    # ============================================================
    # СОХРАНЕНИЕ experiment_results.json
    # ============================================================
    results = {
        "linear_regression": {
            "test_mse": test_mse
        },
        "classification": {
            "own_logistic": {
                "roc_auc": own_metrics.roc_auc,
                "accuracy": own_metrics.accuracy,
                "precision": own_metrics.precision,
                "recall": own_metrics.recall,
                "f1": own_metrics.f1,
            },
            "logistic_regression": {
                "roc_auc": cmp_res.logistic_regression.roc_auc,
                "accuracy": cmp_res.logistic_regression.accuracy,
                "precision": cmp_res.logistic_regression.precision,
                "recall": cmp_res.logistic_regression.recall,
                "f1": cmp_res.logistic_regression.f1,
            },
            "decision_tree": {
                "roc_auc": cmp_res.decision_tree.roc_auc,
                "accuracy": cmp_res.decision_tree.accuracy,
                "precision": cmp_res.decision_tree.precision,
                "recall": cmp_res.decision_tree.recall,
                "f1": cmp_res.decision_tree.f1,
            },
            "knn": {
                "roc_auc": cmp_res.knn.roc_auc,
                "accuracy": cmp_res.knn.accuracy,
                "precision": cmp_res.knn.precision,
                "recall": cmp_res.knn.recall,
                "f1": cmp_res.knn.f1,
            },
        },
    }

    with open("experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    # ============================================================
    # ФИНАЛЬНЫЙ ИТОГ
    # ============================================================
    print("\n" + "=" * 70)
    print("ИТОГ")
    print("=" * 70)
    print("✅ experiment_results.json сохранён в текущей папке")
    print("Если все проверки выше показали ✅ — лабораторная готова.")
    print("Если где-то ❌ — смотри, что именно не сошлось, и сравни с кодом.")


if __name__ == "__main__":
    main()
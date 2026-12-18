"""Самопроверка лабораторной №4."""

import json
import pandas as pd
from sklearn.model_selection import train_test_split

from grader_contracts.ensembles import EnsembleInput
# ВАЖНО: импортируем функцию из твоего файла ensemble_models.py
from ensemble_models import run_ensemble_experiment


def status(ok: bool) -> str:
    return "✅ OK" if ok else "❌ FAIL"


def main() -> None:
    # Загружаем данные
    df = pd.read_csv("german.csv", sep=";")
    y = df["Creditability"].to_numpy(dtype=float)
    X = df.drop(columns=["Creditability"]).to_numpy(dtype=float)

    # Делим на train/test (стратифицированно, чтобы классы были в одной пропорции)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Формируем входной контракт
    data = EnsembleInput(
        train_features=X_train, 
        train_target=y_train,
        test_features=X_test, 
        test_target=y_test,
        random_seed=42,
    )

    # Запускаем эксперимент
    res = run_ensemble_experiment(data)

    print("=" * 60)
    print(f"Модель: {res.model_name}")
    print("=" * 60)
    print(f"ROC-AUC  : {res.roc_auc:.4f}  (ожидается > 0.80 для 10/10)")
    print(f"Accuracy : {res.accuracy:.4f} (ожидается 0.70 - 0.85)")
    print(f"Precision: {res.precision:.4f} (ожидается 0.70 - 0.90)")
    print(f"Recall   : {res.recall:.4f} (ожидается 0.70 - 0.95)")
    print(f"F1       : {res.f1:.4f} (ожидается 0.70 - 0.90)")

    # Проверки
    print("\nПроверки:")
    print(f"ROC-AUC > 0.80 (оценка 10/10): {status(res.roc_auc > 0.80)}")
    print(f"ROC-AUC > 0.76 (минимум):     {status(res.roc_auc > 0.76)}")
    
    # Балл по шкале
    auc = res.roc_auc
    if auc <= 0.76: score = 0
    elif auc <= 0.77: score = 2
    elif auc <= 0.78: score = 4
    elif auc <= 0.79: score = 6
    elif auc <= 0.80: score = 8
    else: score = 10
    print(f"\n🎯 Оценка по шкале: {score}/10 (ROC-AUC={auc:.4f})")

    # Сохраняем результаты для сдачи
    out = {
        "model_name": res.model_name,
        "roc_auc": res.roc_auc,
        "accuracy": res.accuracy,
        "precision": res.precision,
        "recall": res.recall,
        "f1": res.f1,
    }
    with open("experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=4, ensure_ascii=False)
    print("\n✅ experiment_results.json сохранён")


if __name__ == "__main__":
    main()
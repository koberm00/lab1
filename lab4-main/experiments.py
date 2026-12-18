"""Сравнение кандидатов на validation, без подбора по test.

Запуск из папки лабораторной: python experiments.py
После выбора модели для итоговой оценки отдельно запускается python check.py.
"""
import pandas as pd
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              GradientBoostingClassifier, HistGradientBoostingClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
# Сначала откладываем тест: он не используется для сравнения кандидатов.
df = pd.read_csv("german.csv", sep=";")
y = df["Creditability"].to_numpy(dtype=int)
X = df.drop(columns="Creditability").to_numpy(dtype=float)
X_train, _X_test, y_train, _y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED, stratify=y
)
# От оставшихся 800 строк откладываем 200 для выбора модели (validation).
# 600 строк пойдут на обучение кандидатов; те же 200 — на их сравнение.
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=0.25, random_state=SEED, stratify=y_train
)

# Функции создают новые независимые экземпляры моделей для сравнения и voting.
def forest():
    return RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=3,
                                  random_state=SEED, n_jobs=-1)


def boosting():
    return GradientBoostingClassifier(n_estimators=300, learning_rate=0.05,
                                      max_depth=3, random_state=SEED)

# В soft voting усредняются вероятности трёх разных моделей. Pipeline нужен,
# чтобы StandardScaler обучался только на X_fit, а не на проверочной выборке.
models = {
    "RF (200 деревьев)": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
    "RF (глубина 8)": forest(),
    "Extra Trees": ExtraTreesClassifier(n_estimators=300, max_depth=10, random_state=SEED, n_jobs=-1),
    "Gradient Boosting": boosting(),
    "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED),
    "Voting (soft)": VotingClassifier(estimators=[
        ("rf", forest()), ("gb", boosting()),
        ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED))),
    ], voting="soft"),
}

print("Метрики на validation; выбор по наибольшему ROC-AUC")
print(f"{'Модель':<23} {'ROC-AUC':>8} {'Accuracy':>8} {'Precision':>9} {'Recall':>8} {'F1':>8}")
for name, model in models.items():
    model.fit(X_fit, y_fit)  # validation не участвует в обучении
    p = model.predict_proba(X_val)[:, 1]  # вероятность класса 1
    predicted = (p >= 0.5).astype(int)
    scores = (roc_auc_score(y_val, p), accuracy_score(y_val, predicted),
              precision_score(y_val, predicted, zero_division=0),
              recall_score(y_val, predicted, zero_division=0),
              f1_score(y_val, predicted, zero_division=0))
    print(f"{name:<23} " + " ".join(f"{value:8.4f}" for value in scores))

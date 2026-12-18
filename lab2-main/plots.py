"""Построение графиков: запускать python plots.py из папки работы."""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# --- Titanic: heatmap пропусков и выживаемость по классам ---
titanic = pd.read_csv("titanic.csv")

plt.figure(figsize=(10, 4))
# isna() даёт True для пропуска: цвет показывает его положение в таблице.
sns.heatmap(titanic.isna(), cbar=False, cmap="viridis")
plt.title("Titanic: карта пропусков")
plt.tight_layout()
plt.savefig("titanic_missing.png", dpi=120)

plt.figure(figsize=(6, 4))
# Среднее столбца из 0 и 1 равно доле единиц (выживших).
sns.barplot(data=titanic, x="Pclass", y="Survived", errorbar=None)
plt.title("Доля выживших по классам")
plt.tight_layout()
plt.savefig("titanic_survival.png", dpi=120)

# --- Brain size: корреляции и scatter ---
brain = pd.read_csv("brainsize.txt", sep="\t", na_values=["NA"])
features = ["FSIQ", "VIQ", "PIQ", "Weight", "Height", "MRI_Count"]

for gender, group in brain.groupby("Gender"):
    # Отдельная матрица Пирсона для каждой группы; NaN исключаются попарно.
    corr = group[features].corr()
    plt.figure(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title(f"Корреляции — {gender}")
    plt.tight_layout()
    plt.savefig(f"brain_heatmap_{gender}.png", dpi=120)

plt.figure(figsize=(7, 5))
# Каждая точка — один человек; цвет обозначает группу.
# Диаграмма показывает связь, но не доказывает причинно-следственную связь.
sns.scatterplot(data=brain, x="PIQ", y="MRI_Count", hue="Gender")
plt.title("PIQ vs MRI_Count (самый сильный признак)")
plt.tight_layout()
plt.savefig("brain_scatter_PIQ.png", dpi=120)

print("Графики сохранены в папку lab2-main")
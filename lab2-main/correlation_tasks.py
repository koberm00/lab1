"""Задачи второй части лабораторной: корреляционный анализ."""
from __future__ import annotations

import pandas as pd

from grader_contracts.correlation_tasks import BrainCorrelationSummary, BrainDataInput


# Признаки, для которых считаем корреляцию с MRI_Count.
# MRI_Count сюда НЕ входит — сам с собой его коррелировать не нужно.
FEATURES = ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]


def analyze_brain_correlations(data: BrainDataInput) -> BrainCorrelationSummary:
    """Проанализируйте brainsize.txt.

    Разделите наблюдения по полу и для каждой группы вычислите корреляции
    признаков FSIQ, VIQ, PIQ, Weight, Height с MRI_Count методом Пирсона.
    В strongest_mri_feature верните название признака с наибольшим модулем
    корреляции с MRI_Count среди объединённых результатов двух групп.
    """

    # --- ШАГ 1. Загрузка файла ------------------------------------------
    # Файл brainsize.txt — это TSV (значения разделены табуляцией),
    # поэтому обязательно sep="\t".
    # Пропуски в файле обозначены как "NA" — это строки, а не числа.
    # na_values=["NA"] заставляет pandas сразу превратить их в NaN,
    # иначе столбцы станут object и корреляция не посчитается.
    df = pd.read_csv(
        data.csv_path,
        sep="\t",
        na_values=["NA"],
    )

    # --- ШАГ 2. Страховка: приводим числовые столбцы к float ------------
    # Если в файле встретится странное значение, to_numeric с errors="coerce"
    # сделает из него NaN, а не уронит программу.
    for col in FEATURES + ["MRI_Count"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- ШАГ 3. Разделение на мужчин и женщин ---------------------------
    # В столбце Gender значения "Male" и "Female".
    # Булева маска выбирает строки нужного пола.
    men = df[df["Gender"] == "Male"]
    women = df[df["Gender"] == "Female"]

    # --- ШАГ 4. Функция для расчёта корреляций внутри одной группы ------
    # Пирсон показывает линейную связь от -1 до +1: знак — направление,
    # модуль — сила линейной связи. Корреляция не доказывает причину.
    def correlate(group: pd.DataFrame) -> dict[str, float]:
        """Для каждой пары (признак, MRI_Count) считает Пирсона."""
        result: dict[str, float] = {}
        for feature in FEATURES:
            # .corr(...) по умолчанию использует метод Пирсона,
            # но мы указываем явно method="pearson" для наглядности.
            # .corr игнорирует пары, где хотя бы одно значение NaN,
            # то есть считает по попарно полным наблюдениям — это правильно.
            corr = group[feature].corr(group["MRI_Count"], method="pearson")

            # Если валидных пар слишком мало, corr вернёт NaN.
            # Оставляем NaN как float("nan"), чтобы тип был float.
            result[feature] = float(corr) if pd.notna(corr) else float("nan")
        return result

    men_mri_correlation = correlate(men)
    women_mri_correlation = correlate(women)

    # --- ШАГ 5. Поиск признака с максимальным |corr| --------------------
    # Проходим по всем признакам и по обеим группам.
    # Сравниваем именно МОДУЛЬ корреляции, потому что сильная
    # отрицательная корреляция тоже важна.
    strongest_mri_feature = None  # пока нет ни одной определённой корреляции
    best_abs = -1.0                      # пока ни одного кандидата

    for feature in FEATURES:
        # Проверяем значение и у мужчин, и у женщин
        for corr in (men_mri_correlation[feature], women_mri_correlation[feature]):
            # Пропускаем NaN — их нельзя сравнивать
            if pd.notna(corr) and abs(corr) > best_abs:
                best_abs = abs(corr)
                strongest_mri_feature = feature

    # Если все корреляции неопределённы, нельзя честно назвать победителя.
    if strongest_mri_feature is None:
        raise ValueError("Нет определённых корреляций с MRI_Count")

    # --- ШАГ 6. Возвращаем результат ------------------------------------
    return BrainCorrelationSummary(
        men_count=int(len(men)),         # сколько мужчин в выборке
        women_count=int(len(women)),     # сколько женщин
        women_mri_correlation=women_mri_correlation,  # dict[str, float]
        men_mri_correlation=men_mri_correlation,      # dict[str, float]
        strongest_mri_feature=strongest_mri_feature,  # str
    )
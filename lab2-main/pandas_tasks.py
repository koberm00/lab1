"""Задачи первой части лабораторной: Pandas и Titanic."""
from __future__ import annotations

import pandas as pd

from grader_contracts.pandas_tasks import TitanicInput, TitanicSummary


def analyze_titanic(data: TitanicInput) -> TitanicSummary:
    """Выполните загрузку и анализ датасета Titanic.

    Нужно: посчитать пропуски, число пассажиров старше 30 лет, средний возраст
    и долю выживших по классам, а также пять наибольших тарифов по убыванию.
    """

    # --- ШАГ 1. Загрузка CSV в DataFrame --------------------------------
    # data.csv_path — это строка с путём к файлу titanic.csv (см. контракт).
    # pandas сам определит заголовок, типы и разделитель (запятая по умолчанию).
    df = pd.read_csv(data.csv_path)

    # --- ШАГ 2. Количество пропусков в каждом столбце -------------------
    # isna() возвращает DataFrame из True/False, где True = пропуск.
    # sum() по столбцу складывает True как 1 → получаем число NaN в столбце.
    # Проходим по всем столбцам, чтобы в словаре были ВСЕ столбцы,
    # даже те, где пропусков 0 (это требует формулировка задания).
    # int(...) нужен, чтобы тип был обычный int, а не numpy.int64.
    missing_by_column = {
        col: int(df[col].isna().sum())
        for col in df.columns
    }

    # --- ШАГ 3. Число пассажиров старше 30 лет --------------------------
    # df["Age"] > 30 даёт Series из True/False.
    # NaN при сравнении даёт False (pandas так работает),
    # поэтому пассажиры с неизвестным возрастом НЕ попадут в счёт — это верно.
    # .sum() складывает True как 1 → получаем количество.
    # Именно > 30: человек ровно 30 лет сюда не входит.
    adults_over_30_count = int((df["Age"] > 30).sum())

    # --- ШАГ 4. Средний возраст по каждому Pclass -----------------------
    # groupby("Pclass") разбивает данные на группы по классу.
    # ["Age"] выбирает только столбец возраста.
    # .mean() считает среднее ВНУТРИ каждой группы.
    # ВАЖНО: mean() по умолчанию игнорирует NaN,
    #        поэтому пропуски возраста не превращаются в 0.
    mean_age_series = df.groupby("Pclass")["Age"].mean()

    # Превращаем Series в словарь {класс: среднее}.
    # Ключи приводим к int (иначе будут numpy.int64 — может не пройти проверку),
    # значения — к float.
    mean_age_by_pclass = {
        int(pclass): float(age)
        for pclass, age in mean_age_series.items()
    }

    # --- ШАГ 5. Доля выживших по каждому Pclass -------------------------
    # Survived — это 0 или 1. Среднее такого столбца = доля единиц,
    # то есть доля выживших. Тот же приём groupby + mean.
    # Например, среди четырёх пассажиров значения 1, 0, 1, 0 дают 0.5.
    # Если Survived неизвестен, mean исключает его из знаменателя.
    survival_series = df.groupby("Pclass")["Survived"].mean()

    survival_rate_by_pclass = {
        int(pclass): float(rate)
        for pclass, rate in survival_series.items()
    }

    # --- ШАГ 6. Пять наибольших Fare по убыванию ------------------------
    # nlargest(5) возвращает 5 самых больших значений, уже отсортированных
    # по убыванию. Это проще и надёжнее, чем sort_values + head.
    # .tolist() превращает Series в обычный список Python.
    # Приводим каждый элемент к float для строгого соответствия контракту.
    highest_fares = [float(x) for x in df["Fare"].nlargest(5).tolist()]

    # --- ШАГ 7. Собираем результат в TitanicSummary ---------------------
    # TitanicSummary — это dataclass (frozen=True), поэтому передаём
    # все поля по именам, ровно как в контракте.
    return TitanicSummary(
        row_count=int(len(df)),                 # всего строк в таблице
        missing_by_column=missing_by_column,    # dict[str, int]
        adults_over_30_count=adults_over_30_count,
        mean_age_by_pclass=mean_age_by_pclass,  # dict[int, float]
        survival_rate_by_pclass=survival_rate_by_pclass,  # dict[int, float]
        highest_fares=highest_fares,            # list[float], по убыванию
    )
"""Самопроверка лабораторной №2: Pandas + корреляционный анализ.

Запуск из папки lab2-main:
    py check.py
"""

from grader_contracts.pandas_tasks import TitanicInput
from grader_contracts.correlation_tasks import BrainDataInput
from pandas_tasks import analyze_titanic
from correlation_tasks import analyze_brain_correlations


checks = []  # запоминаем каждую напечатанную проверку, не только ключевые


def status(ok: bool) -> str:
    checks.append(bool(ok))
    return "✅ OK" if ok else "❌ FAIL"


def main() -> None:
    print("=" * 70)
    print("ЧАСТЬ 1. TITANIC (pandas_tasks.py)")
    print("=" * 70)

    titanic = analyze_titanic(TitanicInput(csv_path="titanic.csv"))

    # --- row_count ---
    print(f"\n[1] Всего строк (row_count)")
    print(f"    получено : {titanic.row_count}")
    print(f"    ожидается: 891")
    print(f"    {status(titanic.row_count == 891)}")

    # --- пропуски по столбцам ---
    print(f"\n[2] Пропуски по столбцам (missing_by_column)")
    expected_missing = {
        "PassengerId": 0, "Survived": 0, "Pclass": 0, "Name": 0, "Sex": 0,
        "Age": 177, "SibSp": 0, "Parch": 0, "Ticket": 0, "Fare": 0,
        "Cabin": 687, "Embarked": 2,
    }
    for col, exp in expected_missing.items():
        got = titanic.missing_by_column.get(col)
        print(f"    {col:<12} получено={got!s:<5} ожидается={exp!s:<5} {status(got == exp)}")

    # --- пассажиры старше 30 ---
    print(f"\n[3] Пассажиры старше 30 лет (adults_over_30_count)")
    print(f"    получено : {titanic.adults_over_30_count}")
    print(f"    ожидается: 305")
    print(f"    {status(titanic.adults_over_30_count == 305)}")

    # --- средний возраст по классам ---
    print(f"\n[4] Средний возраст по классам (mean_age_by_pclass)")
    expected_mean_age = {
        1: 38.233440860215055,
        2: 29.87763005780347,
        3: 25.14061971830986,
    }
    for pclass, exp in expected_mean_age.items():
        got = titanic.mean_age_by_pclass.get(pclass)
        ok = got is not None and abs(got - exp) < 1e-6
        print(f"    Pclass {pclass}: получено={got!s:<22} ожидается≈{exp:<22} {status(ok)}")
    # проверка типа ключей (должны быть int, не str)
    keys_are_int = all(isinstance(k, int) for k in titanic.mean_age_by_pclass)
    print(f"    ключи — int? {status(keys_are_int)}")

    # --- доля выживших по классам ---
    print(f"\n[5] Доля выживших по классам (survival_rate_by_pclass)")
    expected_surv = {
        1: 0.6296296296296297,
        2: 0.47282608695652173,
        3: 0.24236252545824846,
    }
    for pclass, exp in expected_surv.items():
        got = titanic.survival_rate_by_pclass.get(pclass)
        ok = got is not None and abs(got - exp) < 1e-6
        print(f"    Pclass {pclass}: получено={got!s:<22} ожидается≈{exp:<22} {status(ok)}")
    keys_are_int = all(isinstance(k, int) for k in titanic.survival_rate_by_pclass)
    print(f"    ключи — int? {status(keys_are_int)}")

    # --- топ-5 тарифов ---
    print(f"\n[6] Пять наибольших тарифов (highest_fares)")
    expected_fares = [512.3292, 512.3292, 512.3292, 263.0, 263.0]
    got_fares = titanic.highest_fares
    print(f"    получено : {got_fares}")
    print(f"    ожидается: {expected_fares}")
    ok = (
        len(got_fares) == 5
        and all(abs(a - b) < 1e-6 for a, b in zip(got_fares, expected_fares))
    )
    print(f"    {status(ok)}")
    # проверка порядка по убыванию
    descending = all(got_fares[i] >= got_fares[i + 1] for i in range(len(got_fares) - 1))
    print(f"    по убыванию? {status(descending)}")

    print("\n" + "=" * 70)
    print("ЧАСТЬ 2. BRAIN SIZE (correlation_tasks.py)")
    print("=" * 70)

    brain = analyze_brain_correlations(BrainDataInput(csv_path="brainsize.txt"))

    # --- количество ---
    print(f"\n[7] Количество наблюдений по полу")
    print(f"    men_count   : получено={brain.men_count}   ожидается=20   {status(brain.men_count == 20)}")
    print(f"    women_count : получено={brain.women_count}   ожидается=20   {status(brain.women_count == 20)}")

    # --- ожидаемые корреляции мужчин ---
    print(f"\n[8] Корреляции с MRI_Count — МУЖЧИНЫ (men_mri_correlation)")
    expected_men = {
        "FSIQ": 0.4983691104171926,
        "VIQ": 0.4131049601428285,
        "PIQ": 0.5682370032144157,
        "Weight": -0.0768746437133317,
        "Height": 0.3015430401770577,
    }
    for feat, exp in expected_men.items():
        got = brain.men_mri_correlation.get(feat)
        ok = got is not None and abs(got - exp) < 1e-6
        print(f"    {feat:<7} получено={got!s:<22} ожидается≈{exp:<22} {status(ok)}")

    # --- ожидаемые корреляции женщин ---
    print(f"\n[9] Корреляции с MRI_Count — ЖЕНЩИНЫ (women_mri_correlation)")
    expected_women = {
        "FSIQ": 0.3256967004963704,
        "VIQ": 0.25493285296147655,
        "PIQ": 0.3961571668684764,
        "Weight": 0.446271352661643,
        "Height": 0.17454104728809813,
    }
    for feat, exp in expected_women.items():
        got = brain.women_mri_correlation.get(feat)
        ok = got is not None and abs(got - exp) < 1e-6
        print(f"    {feat:<7} получено={got!s:<22} ожидается≈{exp:<22} {status(ok)}")

    # --- проверка, что MRI_Count не попал в словари ---
    print(f"\n[10] MRI_Count не должен входить в признаки")
    no_mri_in_men = "MRI_Count" not in brain.men_mri_correlation
    no_mri_in_women = "MRI_Count" not in brain.women_mri_correlation
    print(f"    men_mri_correlation   без MRI_Count: {status(no_mri_in_men)}")
    print(f"    women_mri_correlation без MRI_Count: {status(no_mri_in_women)}")

    # --- strongest_mri_feature ---
    print(f"\n[11] Самый сильный признак по модулю (strongest_mri_feature)")
    print(f"    получено : {brain.strongest_mri_feature!r}")
    print(f"    ожидается: 'PIQ'   (|0.568| у мужчин — максимум по обеим группам)")
    print(f"    {status(brain.strongest_mri_feature == 'PIQ')}")

    # --- финальная сводка ---
    print("\n" + "=" * 70)
    all_ok = all(checks)  # итог учитывает все проверки выше
    print("ИТОГ:", "✅ все ключевые проверки пройдены" if all_ok else "❌ есть расхождения, смотри выше")
    print("=" * 70)


if __name__ == "__main__":
    main()
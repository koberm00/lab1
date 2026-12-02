"""Файл для проверки работоспособности всех задач лабораторной работы."""

import numpy as np
from grader_contracts.python_basics import TextInput, PositiveIntegerInput, VectorPairInput
from grader_contracts.numpy_tasks import (
    BinarizeInput, ChessInput, EllipseInput, MatrixInput, MatrixStatistics,
    MatrixVectorBatchInput, OneHotInput, RandomMatrixInput, RectangleInput,
    TimeSeriesInput, TimeSeriesStatistics
)

# Импортируем все ваши функции из файлов
from python_basics import (
    count_vowels, has_unique_characters, count_one_bits, multiplicative_persistence,
    mse, prime_factorization, pyramid, is_balanced_number
)
from numpy_tasks import (
    sum_prod, binarize, unique_rows, unique_columns, matrix_statistics,
    chess, draw_rectangle, draw_ellipse, analyze_time_series, one_hot
)

print("=" * 50)
print("ЗАПУСК ТЕСТОВ ЛАБОРАТОРНОЙ РАБОТЫ №1")
print("=" * 50)

# ==========================================
# ЧАСТЬ 1: PYTHON BASICS
# ==========================================
print("\n--- ЧАСТЬ 1: ОСНОВЫ PYTHON ---")

# 1. Подсчёт гласных
res1 = count_vowels(TextInput(value="Hello World"))
print(f"1. Гласные в 'Hello World': {res1} (Ожидается: 3)")

# 2. Уникальные символы
res2a = has_unique_characters(TextInput(value="abcde"))
res2b = has_unique_characters(TextInput(value="hello"))
print(f"2. Уникальность 'abcde': {res2a} (Ожидается: True)")
print(f"   Уникальность 'hello': {res2b} (Ожидается: False)")

# 3. Единичные биты
res3 = count_one_bits(PositiveIntegerInput(value=7)) # 7 -> 111
print(f"3. Единичные биты числа 7: {res3} (Ожидается: 3)")

# 4. Мультипликативная устойчивость
res4 = multiplicative_persistence(PositiveIntegerInput(value=39))
print(f"4. Устойчивость 39: {res4} (Ожидается: 3)")

# 5. Средняя квадратичная ошибка (MSE)
res5 = mse(VectorPairInput(predicted=[1, 2, 3], expected=[1, 2, 5]))
# (0^2 + 0^2 + (-2)^2) / 3 = 4 / 3 = 1.333...
print(f"5. MSE векторов: {res5:.3f} (Ожидается: 1.333)")

# 6. Разложение на простые множители
res6 = prime_factorization(PositiveIntegerInput(value=86240))
print(f"6. Множители 86240: {res6} (Ожидается: (2**5)(5)(7**2)(11))")

# 7. Пирамида из кубиков
res7a = pyramid(PositiveIntegerInput(value=14)) # 1 + 4 + 9
res7b = pyramid(PositiveIntegerInput(value=2))
print(f"7. Пирамида из 14: {res7a} (Ожидается: 3)")
print(f"   Пирамида из 2: {res7b} (Ожидается: It is impossible)")

# 8. Сбалансированное число
res8a = is_balanced_number(PositiveIntegerInput(value=1234006))
res8b = is_balanced_number(PositiveIntegerInput(value=123456))
print(f"8. Баланс 1234006: {res8a} (Ожидается: True)")
print(f"   Баланс 123456: {res8b} (Ожидается: False)")


# ==========================================
# ЧАСТЬ 2: NUMPY
# ==========================================
print("\n--- ЧАСТЬ 2: NUMPY ---")

# 1. Сумма произведений матриц на векторы
A1 = np.array([[1, 2], [3, 4]])
A2 = np.array([[1, 0], [0, 1]])
x1 = np.array([[1], [1]])
x2 = np.array([[2], [3]])
res_np1 = sum_prod(MatrixVectorBatchInput(matrices=[A1, A2], vectors=[x1, x2]))
print(f"1. Сумма произведений:\n{res_np1}")
print("   Ожидается:\n[[5]\n [10]]")

# 2. Бинаризация
M = np.array([[1, 2, 3], [4, 5, 6]])
res_np2 = binarize(BinarizeInput(matrix=M, threshold=3.5))
print(f"2. Бинаризация (порог 3.5):\n{res_np2}")
print("   Ожидается:\n[[0 0 0]\n [1 1 1]]")

# 3. Уникальные элементы
M3 = np.array([[1, 1, 2], [3, 3, 3]])
res_np3a = unique_rows(MatrixInput(matrix=M3))
res_np3b = unique_columns(MatrixInput(matrix=M3))
print(f"3a. Уник. строки: {res_np3a} (Ожидается: [[1, 2], [3]])")
print(f"3b. Уник. столбцы: {res_np3b} (Ожидается: [[1, 3], [1, 3], [2, 3]])")

# 4. Статистики случайной матрицы
data_np4 = RandomMatrixInput(rows=3, columns=4, mean=0, std=1, seed=42)
res_np4 = matrix_statistics(data_np4)
print(f"4. Статистики матрицы:\n   Форма матрицы: {res_np4.matrix.shape}")
print(f"   Средние по строкам (shape): {res_np4.row_means.shape}")
print(f"   Дисперсии по столбцам (shape): {res_np4.column_variances.shape}")

# 5. Шахматная матрица
res_np5 = chess(ChessInput(rows=3, columns=4, first=0, second=1))
print(f"5. Шахматная матрица:\n{res_np5}")
print("   Ожидается:\n[[0 1 0 1]\n [1 0 1 0]\n [0 1 0 1]]")

# 6. Прямоугольник и Эллипс
data_rect = RectangleInput(width=4, height=2, image_height=5, image_width=5, shape_color=(255,0,0), background_color=(0,0,0))
res_np6a = draw_rectangle(data_rect)
print(f"6a. Прямоугольник (форма): {res_np6a.shape} (Ожидается: (5, 5, 3))")

data_ell = EllipseInput(semi_axis_x=2, semi_axis_y=2, image_height=5, image_width=5, shape_color=(0,255,0), background_color=(0,0,0))
res_np6b = draw_ellipse(data_ell)
print(f"6b. Эллипс (форма): {res_np6b.shape} (Ожидается: (5, 5, 3))")

# 7. Анализ временного ряда
ts_data = TimeSeriesInput(values=[1, 3, 2, 5, 4, 0, 7], window=3)
res_np7 = analyze_time_series(ts_data)
print(f"7. Временной ряд:")
print(f"   Среднее: {res_np7.mean:.2f}")
print(f"   Индексы максимумов: {res_np7.local_maxima_indices} (Ожидается: [1 3])")
# ИСПРАВЛЕНО ЗДЕСЬ: теперь ожидаем [2 5]
print(f"   Индексы минимумов: {res_np7.local_minima_indices} (Ожидается: [2 5])")
print(f"   Скользящее среднее: {res_np7.moving_average} (Ожидается: [2. 3.333 3.667 3. 3.667])")

# 8. One-hot encoding
res_np8 = one_hot(OneHotInput(labels=[0, 2, 3, 0]))
print(f"8. One-hot:\n{res_np8}")
print("   Ожидается:\n[[1 0 0 0]\n [0 0 1 0]\n [0 0 0 1]\n [1 0 0 0]]")

print("\n" + "=" * 50)
print("ЕСЛИ ВЫВОД СОВПАЛ С ОЖИДАНИЯМИ — ВСЁ РАБОТАЕТ ОТЛИЧНО!")
print("=" * 50)
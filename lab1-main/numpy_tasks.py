"""Заготовки задач на NumPy."""

import numpy as np
from grader_contracts.numpy_tasks import (
    BinarizeInput, ChessInput, EllipseInput, MatrixInput, MatrixStatistics,
    MatrixVectorBatchInput, OneHotInput, RandomMatrixInput, RectangleInput,
    TimeSeriesInput, TimeSeriesStatistics,
)


def sum_prod(data: MatrixVectorBatchInput) -> np.ndarray:
    """
    Задача 1. Сумма произведений матриц на векторы.
    
    Что делает: перемножает каждую матрицу A_i на соответствующий вектор x_i, 
    а затем складывает результаты: A_1*x_1 + A_2*x_2 + ... + A_p*x_p.
    
    Как работает: создаём нулевой вектор нужного размера, затем в цикле 
    прибавляем к нему результат умножения A @ x (оператор @ — матричное умножение).
    
    Возвращает: numpy-вектор размером (n, 1).
    """
    matrices, vectors = data.matrices, data.vectors
    result = np.zeros_like(vectors[0], dtype=float)
    for A, x in zip(matrices, vectors):
        result += A @ x
    return result


def binarize(data: BinarizeInput) -> np.ndarray:
    """
    Задача 2. Бинаризация матрицы.
    
    Что делает: заменяет элементы матрицы на 1, если они строго больше порога, 
    иначе на 0. Исходную матрицу не изменяет.
    
    Как работает: (matrix > threshold) создаёт булев массив (True/False), 
    .astype(int) превращает его в 1 и 0. Так как операция создаёт новый массив, 
    исходная матрица остаётся нетронутой.
    
    Возвращает: новую numpy-матрицу из 0 и 1.
    """
    matrix, threshold = data.matrix, data.threshold
    return (matrix > threshold).astype(int)


def unique_rows(data: MatrixInput) -> list[list[float]]:
    """
    Задача 3a. Уникальные элементы строк.
    
    Что делает: для каждой строки матрицы находит её уникальные значения.
    
    Как работает: идём по строкам, применяем np.unique (возвращает 
    отсортированные уникальные значения) и превращаем результат в обычный список 
    через .tolist().
    
    Возвращает: список списков.
    """
    matrix = data.matrix
    return [np.unique(row).tolist() for row in matrix]


def unique_columns(data: MatrixInput) -> list[list[float]]:
    """
    Задача 3b. Уникальные элементы столбцов.
    
    Что делает: для каждого столбца матрицы находит его уникальные значения.
    
    Как работает: matrix[:, j] — срез j-го столбца. 
    Далее np.unique и .tolist().
    
    Возвращает: список списков.
    """
    matrix = data.matrix
    return [np.unique(matrix[:, j]).tolist() for j in range(matrix.shape[1])]


def matrix_statistics(data: RandomMatrixInput) -> MatrixStatistics:
    """
    Задача 4. Статистики случайной матрицы.
    
    Что делает: создаёт матрицу (rows, columns) из нормального распределения 
    с заданными mean и std (seed — для воспроизводимости). 
    Считает средние и дисперсии по строкам и по столбцам.
    
    Как работает: rng = np.random.default_rng(seed) создаёт генератор. 
    rng.normal(...) генерирует матрицу. 
    mean(axis=1) — среднее по строкам (по горизонтали), 
    mean(axis=0) — среднее по столбцам (по вертикали). 
    var() — дисперсия.
    
    Возвращает: объект MatrixStatistics с полями matrix, row_means, column_means, 
    row_variances, column_variances.
    """
    rows, columns, mean, std, seed = data.rows, data.columns, data.mean, data.std, data.seed
    rng = np.random.default_rng(seed)
    matrix = rng.normal(loc=mean, scale=std, size=(rows, columns))
    return MatrixStatistics(
        matrix=matrix,
        row_means=matrix.mean(axis=1),
        column_means=matrix.mean(axis=0),
        row_variances=matrix.var(axis=1),
        column_variances=matrix.var(axis=0),
    )


def chess(data: ChessInput) -> np.ndarray:
    """
    Задача 5. Шахматная матрица.
    
    Что делает: создаёт матрицу (rows, columns), заполненную в шахматном порядке 
    двумя числами. Левый верхний элемент = first.
    
    Как работает: np.indices создаёт две матрицы индексов — ii (номера строк) 
    и jj (номера столбцов). Сумма (ii + jj) чётна для "белых" клеток 
    и нечётна для "чёрных". np.where выбирает first или second.
    
    Возвращает: numpy-матрицу.
    Пример: 3×4, first=0, second=1 -> 
    0 1 0 1
    1 0 1 0
    0 1 0 1
    """
    rows, columns, first, second = data.rows, data.columns, data.first, data.second
    ii, jj = np.indices((rows, columns))
    return np.where((ii + jj) % 2 == 0, first, second)


def draw_rectangle(data: RectangleInput) -> np.ndarray:
    """
    Задача 6a. Прямоугольник на изображении.
    
    Что делает: создаёт RGB-изображение (image_height, image_width, 3) 
    и рисует в центре прямоугольник заданных width и height.
    
    Как работает: создаём массив, заливаем фоном background_color. 
    Находим центр (cy, cx). Вычисляем границы прямоугольника 
    с учётом того, что он может выходить за края (max/min). 
    Закрашиваем область img[y0:y1, x0:x1] цветом shape_color.
    
    Возвращает: numpy-массив формы (m, n, 3).
    """
    width, height = data.width, data.height
    image_height, image_width = data.image_height, data.image_width
    shape_color, background_color = data.shape_color, data.background_color

    img = np.zeros((image_height, image_width, 3), dtype=np.uint8)
    img[:] = background_color

    cy, cx = image_height // 2, image_width // 2
    y0 = max(0, cy - height // 2)
    y1 = min(image_height, cy + (height + 1) // 2)
    x0 = max(0, cx - width // 2)
    x1 = min(image_width, cx + (width + 1) // 2)

    img[y0:y1, x0:x1] = shape_color
    return img


def draw_ellipse(data: EllipseInput) -> np.ndarray:
    """
    Задача 6b. Эллипс на изображении.
    
    Что делает: создаёт RGB-изображение и рисует в центре закрашенный эллипс 
    с полуосями semi_axis_x и semi_axis_y.
    
    Как работает: создаём массив и заливаем фоном. 
    np.indices даёт координатную сетку (yy, xx). 
    По уравнению эллипса ((x-x0)/a)^2 + ((y-y0)/b)^2 <= 1 
    строим булеву маску — где True, там внутри эллипса. 
    Применяем маску: img[mask] = shape_color.
    
    Возвращает: numpy-массив формы (m, n, 3).
    """
    semi_axis_x, semi_axis_y = data.semi_axis_x, data.semi_axis_y
    image_height, image_width = data.image_height, data.image_width
    shape_color, background_color = data.shape_color, data.background_color

    img = np.zeros((image_height, image_width, 3), dtype=np.uint8)
    img[:] = background_color

    cy, cx = image_height // 2, image_width // 2
    yy, xx = np.indices((image_height, image_width))
    mask = ((xx - cx) ** 2) / (semi_axis_x ** 2) + ((yy - cy) ** 2) / (semi_axis_y ** 2) <= 1
    img[mask] = shape_color
    return img


def analyze_time_series(data: TimeSeriesInput) -> TimeSeriesStatistics:
    """
    Задача 7. Анализ временного ряда.
    
    Что делает: считает матожидание, дисперсию, СКО, 
    находит локальные максимумы и минимумы, строит скользящее среднее.
    
    Как работает:
    - mean/var/std — встроенные методы numpy.
    - Локальный экстремум: элемент строго больше (или меньше) обоих соседей. 
      Проверяем только внутренние элементы (i от 1 до n-2), 
      потому что крайние не считаются.
    - Скользящее среднее: np.convolve(x, ones(window)/window, mode='valid') 
      — это свёртка с окном, дающая средние для каждого участка длины window. 
      Результат длины n - window + 1.
    
    Возвращает: объект TimeSeriesStatistics.
    """
    values, window = data.values, data.window
    x = np.asarray(values, dtype=float)
    n = len(x)

    local_max = []
    local_min = []
    for i in range(1, n - 1):
        if x[i] > x[i - 1] and x[i] > x[i + 1]:
            local_max.append(i)
        if x[i] < x[i - 1] and x[i] < x[i + 1]:
            local_min.append(i)

    if window <= 0 or window > n:
        moving_avg = np.array([])
    else:
        moving_avg = np.convolve(x, np.ones(window) / window, mode="valid")

    # ИСПРАВЛЕНО: названия полей теперь строго по контракту преподавателя
    return TimeSeriesStatistics(
        mean=float(x.mean()),
        variance=float(x.var()),
        std=float(x.std()), # изменено с std_dev
        local_maxima_indices=np.array(local_max, dtype=int), # изменено с local_max_indices
        local_minima_indices=np.array(local_min, dtype=int), # изменено с local_min_indices
        moving_average=moving_avg,
    )


def one_hot(data: OneHotInput) -> np.ndarray:
    """
    Задача 8. One-hot encoding.
    
    Что делает: превращает вектор меток классов в матрицу, 
    где на позиции класса стоит 1, а в остальных местах — 0.
    
    Как работает: 
    - Если class_count не задан — берём max(labels) + 1.
    - Создаём матрицу нулей (len(labels), class_count).
    - result[номера строк, метки] = 1 — fancy indexing numpy ставит 
      единицы в нужные ячейки за один шаг.
    
    Возвращает: numpy-матрицу из 0 и 1.
    Пример: [0, 2, 3, 0] -> 
    [[1,0,0,0],
     [0,0,1,0],
     [0,0,0,1],
     [1,0,0,0]]
    """
    labels, class_count = data.labels, data.class_count
    labels = np.asarray(labels, dtype=int)

    if class_count is None:
        class_count = int(labels.max()) + 1 if labels.size else 0

    result = np.zeros((labels.size, class_count), dtype=int)
    if labels.size:
        result[np.arange(labels.size), labels] = 1
    return result
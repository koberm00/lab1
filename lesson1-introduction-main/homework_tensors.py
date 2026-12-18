"""Домашнее задание 1: создание, операции, индексация и формы тензоров.

Запуск: python homework_tensors.py
Результаты дополнительно проверяются на простых примерах через assert.
"""
import torch


def check_matrix_operands(a: torch.Tensor, b: torch.Tensor) -> None:
    """Проверить, что A (m×n) и B (n×m) совместимы с операциями задания."""
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("A и B должны быть тензорами torch.Tensor")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("A и B должны быть двумерными матрицами")
    if b.shape != (a.shape[1], a.shape[0]):
        raise ValueError("Форма B должна быть обратной форме A: (n, m)")
    if a.dtype != b.dtype or a.device != b.device:
        raise ValueError("A и B должны иметь одинаковые тип и устройство")


def task_creation() -> None:
    """1.1: создать тензоры четырьмя разными способами."""
    torch.manual_seed(42)  # одинаковые случайные числа при повторном запуске
    random_tensor = torch.rand(3, 4)  # числа в диапазоне [0, 1)
    zero_tensor = torch.zeros(2, 3, 4)
    one_tensor = torch.ones(5, 5)
    number_tensor = torch.arange(16).reshape(4, 4)

    assert random_tensor.shape == (3, 4) and bool(((random_tensor >= 0) & (random_tensor < 1)).all())
    assert zero_tensor.shape == (2, 3, 4) and torch.count_nonzero(zero_tensor) == 0
    assert one_tensor.shape == (5, 5) and bool((one_tensor == 1).all())
    assert number_tensor.shape == (4, 4) and number_tensor[3, 3].item() == 15
    print("\n1.1 Создание тензоров")
    print("Случайный 3×4:\n", random_tensor)
    print("Нули 2×3×4:\n", zero_tensor)
    print("Единицы 5×5:\n", one_tensor)
    print("Числа 0–15, форма 4×4:\n", number_tensor)


def task_operations() -> None:
    """1.2: транспонирование, матричные и поэлементные операции."""
    a = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
    b = torch.arange(1, 13, dtype=torch.float32).reshape(4, 3)
    check_matrix_operands(a, b)
    a_transposed = a.T         # 3×4 → 4×3
    matrix_product = a @ b     # матричное умножение: 3×4 @ 4×3 → 3×3
    elementwise = a * b.T      # поэлементно: 3×4 * 3×4 → 3×4
    total = a.sum()

    expected_product = torch.tensor([[70, 80, 90], [158, 184, 210], [246, 288, 330]], dtype=torch.float32)
    assert torch.equal(matrix_product, expected_product)
    assert elementwise.shape == (3, 4) and elementwise[0, 1].item() == 8
    assert a_transposed.shape == (4, 3) and total.item() == 78
    print("\n1.2 Операции")
    print("A:\n", a, "\nB:\n", b)
    print("A.T:\n", a_transposed, "\nA @ B:\n", matrix_product)
    print("A * B.T:\n", elementwise, "\nСумма A:", total.item())


def task_indexing() -> None:
    """1.3: срезы 3D-тensor; считать первую ось набором матриц 5×5."""
    tensor = torch.arange(125).reshape(5, 5, 5)
    # Первая строка и последний столбец каждой из пяти матриц.
    first_rows = tensor[:, 0, :]       # (5, 5)
    last_columns = tensor[:, :, -1]   # (5, 5)
    # У 5×5 не существует единственной центральной области 2×2: берём
    # строки/столбцы 1:3 в средней матрице; центральный элемент входит в срез.
    central_block = tensor[2, 1:3, 1:3]
    # Чётные индексы 0, 2, 4 по каждой из трёх осей, а не чётные значения.
    even_indices = tensor[::2, ::2, ::2]

    assert first_rows.shape == (5, 5) and first_rows[1, 0].item() == 25
    assert last_columns.shape == (5, 5) and last_columns[2, 1].item() == 59
    assert torch.equal(central_block, torch.tensor([[56, 57], [61, 62]]))
    assert even_indices.shape == (3, 3, 3) and even_indices[-1, -1, -1].item() == 124
    print("\n1.3 Индексация тензора 5×5×5")
    print("Первая строка каждой матрицы:\n", first_rows)
    print("Последний столбец каждой матрицы:\n", last_columns)
    print("Центральный блок 2×2 средней матрицы:\n", central_block)
    print("Чётные индексы по всем осям:\n", even_indices)


def task_shapes() -> None:
    """1.4: изменить форму, сохранив все 24 элемента и их порядок."""
    tensor = torch.arange(24)
    shapes = [(2, 12), (3, 8), (4, 6), (2, 3, 4), (2, 2, 2, 3)]
    print("\n1.4 Формы тензора из 24 элементов")
    for shape in shapes:
        result = tensor.reshape(shape)
        assert result.numel() == 24 and result.shape == shape
        assert torch.equal(result.reshape(-1), tensor)
        print(f"Форма {shape}:\n{result}")


def main() -> None:
    """Выполнить все разделы задания про тензоры."""
    task_creation()
    task_operations()
    task_indexing()
    task_shapes()
    print("\nВсе проверки задания 1 пройдены.")


if __name__ == "__main__":
    main()

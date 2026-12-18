"""Домашнее задание 3: сравнение операций на CPU и, если доступна, CUDA.

Полный эксперимент: python homework_performance.py
Быстрая проверка:   python homework_performance.py --quick --repeats 1
Время не включает создание и перенос данных; перенос обсуждается отдельно.
"""
import argparse
import statistics
import time
from collections.abc import Callable
import torch

# Каждый кортеж — пакет квадратных матриц: (количество, строки, столбцы).
SHAPES = [(64, 1024, 1024), (128, 512, 512), (256, 256, 256)]
QUICK_SHAPES = [(2, 32, 32), (4, 16, 16), (8, 8, 8)]


def validate_inputs(a: torch.Tensor, b: torch.Tensor) -> None:
    """Проверить размерности, тип и устройство для сравниваемых операций."""
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError("Аргументы должны быть тензорами PyTorch")
    if a.ndim != 3 or a.shape != b.shape or a.shape[1] != a.shape[2]:
        raise ValueError("Нужны два пакета квадратных матриц одинаковой формы")
    if not a.is_floating_point() or a.dtype != b.dtype or a.device != b.device:
        raise ValueError("Типы должны быть одинаковыми вещественными, устройство — одно")


def measure_ms(operation: Callable[[], torch.Tensor], device: torch.device,
               repeats: int = 3, warmup: int = 1, inner: int = 1) -> float:
    """Медианное время операции в мс: time.time для CPU, CUDA Events для GPU.

    inner > 1 усредняет очень короткие операции; прогрев не включён в результат.
    Для GPU синхронизация гарантирует завершение асинхронных операций.
    """
    if repeats < 1 or warmup < 0 or inner < 1:
        raise ValueError("repeats и inner >= 1, warmup >= 0")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Поддерживаются устройства CPU и CUDA")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA недоступна")
    for _ in range(warmup):
        result = operation()
        del result
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    samples = []
    for _ in range(repeats):
        if device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            with torch.cuda.device(device):
                start.record()
                for _ in range(inner):
                    result = operation()
                end.record()
                end.synchronize()
            elapsed = start.elapsed_time(end)  # миллисекунды на GPU
        else:
            start_time = time.time()
            for _ in range(inner):
                result = operation()
            elapsed = (time.time() - start_time) * 1000
        del result
        samples.append(elapsed / inner)
    return statistics.median(samples)


def benchmark(a: torch.Tensor, b: torch.Tensor, repeats: int, warmup: int) -> dict[str, float]:
    """Измерить пять операций на устройстве входных тензоров."""
    validate_inputs(a, b)
    operations = {
        "Матричное умножение": (lambda: torch.matmul(a, b), 1),
        "Сложение": (lambda: a + b, 1),
        "Поэлементное умножение": (lambda: a * b, 1),
        # transpose возвращает представление (view), а не копию всей матрицы.
        "Транспонирование (view)": (lambda: a.transpose(-2, -1), 1000),
        "Сумма элементов": (lambda: a.sum(), 1),
    }
    result = {}
    for name, (operation, inner) in operations.items():
        result[name] = measure_ms(operation, a.device, repeats, warmup, inner)
    return result


def print_results(shape: tuple[int, ...], cpu: dict[str, float],
                  gpu: dict[str, float] | None) -> None:
    """Напечатать времена и CPU/GPU только когда GPU реально измерен."""
    print(f"\nФорма {shape} (пакет квадратных матриц)")
    print(f"{'Операция':<26} {'CPU, мс':>12} {'CUDA, мс':>12} {'CPU/CUDA':>12}")
    print("-" * 65)
    for name, cpu_ms in cpu.items():
        gpu_ms = gpu.get(name) if gpu is not None else None
        gpu_text = f"{gpu_ms:.6f}" if gpu_ms is not None else "нет данных"
        # View-операция не запускает вычислительного ядра на GPU: такое
        # отношение не отражает ускорение транспонирования данных.
        speed = (f"{cpu_ms/gpu_ms:.2f}x" if gpu_ms is not None and gpu_ms > 0
                 and name != "Транспонирование (view)" else "—")
        print(f"{name:<26} {cpu_ms:>12.6f} {gpu_text:>12} {speed:>12}")


def sanity_checks() -> None:
    """Проверить операции на маленьких данных перед замерами."""
    a = torch.tensor([[[1., 2.], [3., 4.]]])
    b = torch.tensor([[[2., 0.], [0., 2.]]])
    validate_inputs(a, b)
    assert torch.equal(torch.matmul(a, b), 2*a)
    assert torch.equal(a + b, torch.tensor([[[3., 2.], [3., 6.]]]))
    assert torch.equal(a * b, torch.tensor([[[2., 0.], [0., 8.]]]))
    assert torch.equal(a.transpose(-2, -1), torch.tensor([[[1., 3.], [2., 4.]]]))
    assert a.sum().item() == 10


def main() -> None:
    """Запустить сравнительный эксперимент; CUDA — только при наличии устройства."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="маленькие матрицы для быстрой проверки")
    parser.add_argument("--repeats", type=int, default=3, help="число измерений, по умолчанию 3")
    parser.add_argument("--warmup", type=int, default=1, help="число прогревов, по умолчанию 1")
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        parser.error("--repeats должен быть >= 1, --warmup >= 0")
    sanity_checks()
    torch.manual_seed(42)
    has_cuda = torch.cuda.is_available()
    print(f"PyTorch: {torch.__version__}; потоков CPU: {torch.get_num_threads()}; CUDA доступна: {has_cuda}")
    if has_cuda:
        print("GPU:", torch.cuda.get_device_name(0))
    else:
        print("CUDA недоступна: измеряем только CPU; время GPU и ускорение не выдумываем.")
    print("Время — медиана измерений; создание и перенос тензоров в него не входят.")
    if args.quick:
        print("ВНИМАНИЕ: быстрый тест на уменьшенных формах, это не основные размеры задания.")

    for shape in QUICK_SHAPES if args.quick else SHAPES:
        # Два одинаковых по форме случайных пакета; CPU и GPU используют те же данные.
        a = torch.rand(shape, dtype=torch.float32)
        b = torch.rand(shape, dtype=torch.float32)
        cpu_result = benchmark(a, b, args.repeats, args.warmup)
        gpu_result = None
        if has_cuda:
            a_gpu = b_gpu = None
            try:
                a_gpu, b_gpu = a.to("cuda"), b.to("cuda")  # перенос за пределами замера
                gpu_result = benchmark(a_gpu, b_gpu, args.repeats, args.warmup)
            except torch.cuda.OutOfMemoryError:
                print(f"Для формы {shape} не хватило видеопамяти; GPU пропущен.")
            finally:
                # Если память закончилась после переноса только первого тензора,
                # всё равно освобождаем его перед следующей формой.
                del a_gpu, b_gpu
                torch.cuda.empty_cache()
        print_results(shape, cpu_result, gpu_result)
        del a, b
    print("\nТранспонирование — создание представления, поэтому отношение скоростей не выводится.")
    print("Результаты зависят от CPU, GPU, числа потоков, версии PyTorch и прогрева.")


if __name__ == "__main__":
    main()

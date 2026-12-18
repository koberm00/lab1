"""Домашнее задание 2: автоматическое дифференцирование PyTorch.

Запуск: python homework_autograd.py
Автоматические градиенты сверяются с аналитическими и простыми примерами.
"""
import math
import torch


def mse_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    """Средняя квадратичная ошибка; формы и типы должны совпадать."""
    if not isinstance(y_pred, torch.Tensor) or not isinstance(y_true, torch.Tensor):
        raise TypeError("Аргументы MSE должны быть тензорами")
    if y_pred.shape != y_true.shape or y_pred.numel() == 0:
        raise ValueError("Нужны непустые тензоры одинаковой формы")
    if not y_pred.is_floating_point() or y_pred.dtype != y_true.dtype:
        raise TypeError("Тензоры должны иметь одинаковый вещественный тип")
    if y_pred.device != y_true.device:
        raise ValueError("Оба тензора должны быть на одном устройстве")
    return ((y_pred - y_true) ** 2).mean()


def task_gradients() -> None:
    """2.1: сверить backward и производные для функции трёх переменных."""
    x = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    y = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    z = torch.tensor(3.0, dtype=torch.float64, requires_grad=True)
    f = x**2 + y**2 + z**2 + 2*x*y*z
    f.backward()  # заполняет x.grad, y.grad, z.grad
    # Аналитически: df/dx = 2x + 2yz и аналогично для остальных переменных.
    analytic = (2*x.item() + 2*y.item()*z.item(),
                2*y.item() + 2*x.item()*z.item(),
                2*z.item() + 2*x.item()*y.item())
    actual = (x.grad.item(), y.grad.item(), z.grad.item())
    assert all(math.isclose(got, expected, rel_tol=1e-9) for got, expected in zip(actual, analytic))
    print("\n2.1 Функция x²+y²+z²+2xyz")
    print("f =", f.item(), "градиенты (x, y, z) =", actual, "аналитически =", analytic)


def task_mse() -> None:
    """2.2: найти градиенты MSE для прямой y_pred = w*x + b."""
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    y_true = torch.tensor([2.0, 4.0, 6.0], dtype=torch.float64)
    w = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    y_pred = w*x + b
    loss = mse_loss(y_pred, y_true)
    loss.backward()
    # Производные MSE: dw = 2*mean((pred−true)*x), db = 2*mean(pred−true).
    with torch.no_grad():
        errors = y_pred - y_true
        expected_w = 2 * (errors*x).mean().item()
        expected_b = 2 * errors.mean().item()
    assert math.isclose(loss.item(), 14/3, rel_tol=1e-9)
    assert math.isclose(w.grad.item(), expected_w, rel_tol=1e-9)
    assert math.isclose(b.grad.item(), expected_b, rel_tol=1e-9)
    print("\n2.2 MSE линейной функции")
    print("Прогноз:", y_pred.detach().tolist(), "MSE:", loss.item())
    print("dMSE/dw =", w.grad.item(), "dMSE/db =", b.grad.item())
    print("Аналитически:", expected_w, expected_b)


def task_chain_rule() -> None:
    """2.3: цепное правило, backward и отдельная проверка autograd.grad."""
    x = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    f = torch.sin(x**2 + 1)
    f.backward()
    backward_grad = x.grad.item()
    # Пересоздаём граф: после backward PyTorch обычно освобождает старый.
    check_x = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    check_f = torch.sin(check_x**2 + 1)
    grad_via_function, = torch.autograd.grad(check_f, check_x)
    analytic = 2 * x.item() * math.cos(x.item()**2 + 1)
    assert math.isclose(backward_grad, analytic, rel_tol=1e-9)
    assert math.isclose(grad_via_function.item(), analytic, rel_tol=1e-9)
    print("\n2.3 Цепное правило: f(x) = sin(x²+1)")
    print("df/dx = 2x*cos(x²+1); backward:", backward_grad,
          "autograd.grad:", grad_via_function.item(), "аналитически:", analytic)


def main() -> None:
    """Выполнить три задания и проверки градиентов."""
    task_gradients()
    task_mse()
    task_chain_rule()
    print("\nВсе проверки задания 2 пройдены.")


if __name__ == "__main__":
    main()

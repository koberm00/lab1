# Как запустить домашнее задание

1. Установи Python и зависимости в виртуальном окружении: `python -m pip install -r requirements.txt`.
2. В терминале открой папку с этими файлами и последовательно выполни:

```bash
python homework_tensors.py
python homework_autograd.py
python homework_performance.py
python -m unittest -v test_homework.py
```

На некоторых компьютерах вместо `python` используется `py` или `python3`.
Полный тест производительности работает с большими матрицами и может занять время и память. Быстрая проверка: `python homework_performance.py --quick --repeats 1`.

Если доступной CUDA-видеокарты нет, скрипт корректно покажет только CPU. Чтобы получить настоящие GPU-замеры, необходимы NVIDIA GPU, совместимый драйвер и CUDA-версия PyTorch: инструкции для своей системы смотри на официальной странице установки PyTorch. Измерение в `performance_cpu_results.txt` выполнено пользователем без CUDA; см. `OTCHET.md`.

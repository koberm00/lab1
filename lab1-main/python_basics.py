"""Заготовки задач на базовый Python."""

from grader_contracts.python_basics import PositiveIntegerInput, TextInput, VectorPairInput


def count_vowels(data: TextInput) -> int:
    """
    Задача 1. Подсчёт гласных.
    
    Что делает: считает количество гласных латинских букв (a, e, i, o, u) 
    в строке без учёта регистра.
    
    Как работает: создаём множество гласных (и маленьких, и больших), 
    затем проходим по каждому символу строки и проверяем, есть ли он в этом множестве.
    
    Возвращает: целое число (количество гласных).
    """
    text = data.value
    vowels = set("aeiouAEIOU")
    return sum(1 for char in text if char in vowels)


def has_unique_characters(data: TextInput) -> bool:
    """
    Задача 2. Уникальные символы.
    
    Что делает: проверяет, встречается ли каждый символ строки не более одного раза.
    
    Как работает: если длина строки равна количеству её уникальных символов 
    (set отбрасывает дубликаты), значит все символы уникальны.
    
    Возвращает: True — если все символы уникальны, False — если есть повторения.
    """
    text = data.value
    return len(text) == len(set(text))


def count_one_bits(data: PositiveIntegerInput) -> int:
    """
    Задача 3. Единичные биты.
    
    Что делает: считает количество единиц в двоичной записи положительного числа.
    
    Как работает: функция bin() превращает число в строку вида '0b10101', 
    а метод count('1') считает, сколько в ней символов '1'.
    
    Возвращает: целое число (количество единичных битов).
    """
    number = data.value
    return bin(number).count('1')


def multiplicative_persistence(data: PositiveIntegerInput) -> int:
    """
    Задача 4. Мультипликативная устойчивость.
    
    Что делает: считает, сколько раз нужно перемножить цифры числа, 
    чтобы получить однозначное число.
    
    Как работает: пока число двузначное или больше (>= 10), 
    берём его строковое представление, перемножаем все цифры 
    и увеличиваем счётчик шагов.
    
    Возвращает: целое число (количество шагов).
    Пример: 39 -> 3 (3*9=27, 2*7=14, 1*4=4).
    """
    number = data.value
    steps = 0
    while number >= 10:
        product = 1
        for digit in str(number):
            product *= int(digit)
        number = product
        steps += 1
    return steps


def mse(data: VectorPairInput) -> float:
    """
    Задача 5. Средняя квадратичная ошибка (MSE).
    
    Что делает: вычисляет среднюю квадратичную ошибку между двумя векторами.
    
    Как работает: для каждой пары элементов (p, e) считаем (p - e)^2, 
    суммируем все квадраты и делим на количество элементов.
    
    Возвращает: вещественное число (MSE).
    """
    predicted, expected = data.predicted, data.expected
    total_error = 0.0
    for p, e in zip(predicted, expected):
        total_error += (p - e) ** 2
    return total_error / len(predicted)


def prime_factorization(data: PositiveIntegerInput) -> str:
    """
    Задача 6. Разложение на простые множители.
    
    Что делает: раскладывает число на простые множители и возвращает строку 
    вида (p1**e1)(p2**e2)..., где степень 1 не выводится.
    
    Как работает: перебираем делители от 2 до корня из числа. 
    Если число делится на делитель — считаем степень, 
    добавляем в список и делим число. Если после цикла осталось число > 1, 
    оно само простое — добавляем его.
    
    Возвращает: строку.
    Пример: 86240 -> "(2**5)(5)(7**2)(11)".
    """
    number = data.value
    parts = []
    divisor = 2
    while divisor * divisor <= number:
        if number % divisor == 0:
            power = 0
            while number % divisor == 0:
                number //= divisor
                power += 1
            if power == 1:
                parts.append(f"({divisor})")
            else:
                parts.append(f"({divisor}**{power})")
        divisor += 1
    if number > 1:
        parts.append(f"({number})")
    return "".join(parts)


def pyramid(data: PositiveIntegerInput) -> int | str:
    """
    Задача 7. Пирамида из кубиков.
    
    Что делает: проверяет, можно ли представить n в виде суммы квадратов 
    1^2 + 2^2 + ... + k^2. Если да — возвращает k, иначе строку.
    
    Как работает: накапливаем сумму квадратов, пока она меньше n. 
    Если после остановки сумма совпала с n — возвращаем k, 
    иначе пирамиду построить нельзя.
    
    Возвращает: k (int) или "It is impossible" (str).
    """
    cube_count = data.value
    total = 0
    k = 0
    while total < cube_count:
        k += 1
        total += k * k
    if total == cube_count:
        return k
    return "It is impossible"


def is_balanced_number(data: PositiveIntegerInput) -> bool:
    """
    Задача 8. Сбалансированное число.
    
    Что делает: проверяет, равна ли сумма цифр слева от середины 
    сумме цифр справа от середины. Средняя цифра (или две средние) 
    в суммы не входит.
    
    Как работает: превращаем число в список цифр. 
    Для чётной длины: левая часть — digits[:mid], правая — digits[mid:]. 
    Для нечётной: левая — digits[:mid], правая — digits[mid+1:] 
    (средняя цифра digits[mid] пропускается). 
    Сравниваем суммы.
    
    Возвращает: True/False.
    Пример: 1234006 -> True (1+2+3 == 0+0+6).
    """
    number = data.value
    digits = [int(d) for d in str(number)]
    length = len(digits)
    mid = length // 2
    if length % 2 == 0:
        left_part = digits[:mid]
        right_part = digits[mid:]
    else:
        left_part = digits[:mid]
        right_part = digits[mid+1:]
    return sum(left_part) == sum(right_part)
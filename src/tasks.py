"""Генератор заданий и проверка ответов."""
import numpy as np
import sympy as sp


def generate_task(seed: int = 0):
    """Генерирует задание: найти собственные числа матрицы 2x2.
    Возвращает словарь с условием, ответом и подсказкой."""
    rng = np.random.default_rng(seed)
    a, b, c, d = rng.integers(-3, 4, size=4)
    A = np.array([[a, b], [c, d]])
    # Собственные числа через SymPy для точности
    lam = sp.Matrix(A).eigenvals()
    answer = sorted([complex(k) for k in lam.keys()], key=lambda z: (z.real, z.imag))
    condition = (
        f"Найдите собственные числа матрицы A = [[{a}, {b}], [{c}, {d}]]. "
        f"Ответ введите как два числа через запятую (например: 1.0, 2.0)."
    )
    hint = "Решите характеристическое уравнение det(A - λI) = 0."
    return {"condition": condition, "answer": answer, "hint": hint, "matrix": A.tolist()}


def check_answer(user_answer, correct_answer, tol: float = 1e-6) -> bool:
    """Сравнивает ответ пользователя с эталоном.
    Поддерживает числа, списки чисел и символьные выражения (строки)."""
    # Символьное сравнение
    if isinstance(correct_answer, str):
        try:
            diff = sp.simplify(sp.sympify(user_answer) - sp.sympify(correct_answer))
            return diff == 0
        except Exception:
            return str(user_answer).strip() == str(correct_answer).strip()

    # Числовое сравнение
    try:
        if isinstance(user_answer, str):
            # "1.0, 2.0" -> [1.0, 2.0]
            parts = [p.strip() for p in user_answer.replace(";", ",").split(",") if p.strip()]
            user_vals = [complex(p) for p in parts]
        elif np.isscalar(user_answer):
            user_vals = [complex(user_answer)]
        else:
            user_vals = [complex(x) for x in user_answer]

        correct_vals = [complex(x) for x in np.atleast_1d(correct_answer)]
        if len(user_vals) != len(correct_vals):
            return False
        # Сортировка по (Re, Im) для устойчивого сравнения
        user_vals = sorted(user_vals, key=lambda z: (z.real, z.imag))
        correct_vals = sorted(correct_vals, key=lambda z: (z.real, z.imag))
        return all(abs(u - c) < tol for u, c in zip(user_vals, correct_vals))
    except Exception:
        return False


def generate_variants(n: int = 5, seed: int = 42):
    """Список из n заданий с разными seed."""
    return [generate_task(seed + i) for i in range(n)]
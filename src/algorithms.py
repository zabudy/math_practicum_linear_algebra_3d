"""Численные и символьные алгоритмы линейной алгебры."""
import numpy as np
import sympy as sp


def solve_linear_system(A, b):
    """Решает СЛАУ A x = b. Возвращает решение или None, если система вырождена."""
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    if abs(np.linalg.det(A)) < 1e-12:
        return None
    return np.linalg.solve(A, b)


def eigen_decomposition(A):
    """Собственные числа и векторы (вещественные, если возможно)."""
    A = np.asarray(A, dtype=float)
    vals, vecs = np.linalg.eig(A)
    # Сортировка по убыванию модуля собственного числа
    idx = np.argsort(-np.abs(vals))
    return vals[idx], vecs[:, idx]


def symbolic_det(matrix):
    """Символьный определитель через SymPy."""
    M = sp.Matrix(matrix)
    return sp.simplify(M.det())


def symbolic_solve(A, b):
    """Символьное решение СЛАУ."""
    A_s = sp.Matrix(A)
    b_s = sp.Matrix(b)
    return A_s.LUsolve(b_s)


def matrix_power_apply(A, v, n):
    """Применяет A^n к вектору v (для демонстрации итераций)."""
    A = np.asarray(A, dtype=float)
    v = np.asarray(v, dtype=float)
    for _ in range(n):
        v = A @ v
    return v
import numpy as np
import pytest

from src.algorithms import solve_linear_system, eigen_decomposition
from src.tasks import generate_task, check_answer, generate_variants


def test_solve_linear_system_known():
    A = [[2, 1], [1, 3]]
    b = [3, 5]
    x = solve_linear_system(A, b)
    assert np.allclose(x, [0.8, 1.4])


def test_singular_system_returns_none():
    A = [[1, 2], [2, 4]]
    b = [1, 2]
    assert solve_linear_system(A, b) is None


def test_eigen_decomposition_diagonal():
    A = [[3, 0], [0, -1]]
    vals, _ = eigen_decomposition(A)
    assert np.allclose(sorted(vals.real), [-1, 3])


def test_generate_task_fields():
    task = generate_task(seed=1)
    assert task["condition"]
    assert len(task["answer"]) == 2
    assert task["hint"]


def test_check_answer_correct_and_wrong():
    task = generate_task(seed=2)
    correct_str = ", ".join(f"{x.real:.6f}" for x in task["answer"])
    assert check_answer(correct_str, task["answer"])
    assert not check_answer("123, 456", task["answer"])


def test_generate_variants_unique():
    variants = generate_variants(3, seed=10)
    assert len(variants) == 3
    conditions = {v["condition"] for v in variants}
    assert len(conditions) == 3
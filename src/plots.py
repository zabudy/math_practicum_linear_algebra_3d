"""Визуализации линейных преобразований в 2D/3D."""
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


def plot_transformation_2d(A, vectors=None, ax=None):
    """Показывает, как матрица A преобразует базисные векторы и заданные векторы."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    A = np.asarray(A, dtype=float)

    # Исходный базис
    e1 = np.array([1, 0])
    e2 = np.array([0, 1])
    Ae1 = A @ e1
    Ae2 = A @ e2

    ax.quiver(0, 0, e1[0], e1[1], color="gray", angles="xy", scale_units="xy", scale=1, alpha=0.5)
    ax.quiver(0, 0, e2[0], e2[1], color="gray", angles="xy", scale_units="xy", scale=1, alpha=0.5)
    ax.quiver(0, 0, Ae1[0], Ae1[1], color="red", angles="xy", scale_units="xy", scale=1)
    ax.quiver(0, 0, Ae2[0], Ae2[1], color="blue", angles="xy", scale_units="xy", scale=1)

    if vectors is not None:
        for v in vectors:
            Av = A @ np.asarray(v, dtype=float)
            ax.quiver(0, 0, v[0], v[1], color="green", angles="xy", scale_units="xy", scale=1, alpha=0.7)
            ax.quiver(0, 0, Av[0], Av[1], color="orange", angles="xy", scale_units="xy", scale=1)

    lim = max(3, np.max(np.abs(A)) * 1.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_aspect("equal")
    ax.set_title("Линейное преобразование")
    return ax


def plot_eigenvectors_2d(A, ax=None):
    """Собственные векторы и их образы."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    A = np.asarray(A, dtype=float)
    vals, vecs = np.linalg.eig(A)
    colors = ["red", "blue"]
    for i in range(2):
        v = np.real(vecs[:, i])
        lam = np.real(vals[i])
        ax.quiver(0, 0, v[0], v[1], color=colors[i], angles="xy", scale_units="xy", scale=1)
        ax.quiver(0, 0, lam * v[0], lam * v[1], color=colors[i], angles="xy",
                  scale_units="xy", scale=1, alpha=0.4)
        ax.text(v[0], v[1], f"λ={lam:.2f}", color=colors[i])
    lim = max(3, np.max(np.abs(A)) * 1.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.axvline(0, color="black", linewidth=0.5)
    ax.set_aspect("equal")
    ax.set_title("Собственные векторы")
    return ax


def plot_transformation_3d(A, ax=None):
    """3D-визуализация преобразования базиса."""
    if ax is None:
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
    A = np.asarray(A, dtype=float)
    basis = np.eye(3)
    colors = ["red", "green", "blue"]
    for i in range(3):
        v = basis[:, i]
        Av = A @ v
        ax.quiver(0, 0, 0, v[0], v[1], v[2], color=colors[i], alpha=0.4)
        ax.quiver(0, 0, 0, Av[0], Av[1], Av[2], color=colors[i])
    lim = max(2, np.max(np.abs(A)) * 1.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_title("3D-преобразование базиса")
    return ax


def plot_iterations(A, v0, n_steps=10, ax=None):
    """Итерации A^n v0 — сходимость к собственному вектору."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))
    A = np.asarray(A, dtype=float)
    v = np.asarray(v0, dtype=float)
    points = [v.copy()]
    for _ in range(n_steps):
        v = A @ v
        norm = np.linalg.norm(v)
        if norm > 0:
            v = v / norm
        points.append(v.copy())
    points = np.array(points)
    ax.plot(points[:, 0], points[:, 1], "o-", markersize=3)
    ax.set_aspect("equal")
    ax.set_title("Итерации A^n v / ||A^n v||")
    return ax
# algorithms/tt_round.py

"""
TT-округление.
"""

import math

from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from processor_type.interface import BackendInterface
from algorithms.canonical_form import right_canonicalize


def tt_round(
    tt: TTTensor,
    backend: BackendInterface,
    max_rank: int | None = None,
    eps: float = 1e-10
) -> TTTensor:
    """
    Возвращает TTTensor — новый TT-тензор с уменьшенными рангами

    Args:
        tt:       исходный тензор
        backend:  интерфейс backend
        max_rank: максимальный TT-ранг (None = без ограничения)
        eps:      относительная точность усечения
    """
    d = tt.order

    if d == 1:
        return tt.copy()

    rc = right_canonicalize(tt, backend)
    cores = [core.copy() for core in rc.cores]

    norm = tt_full_norm = None
    # Норму нужно знать для вычисления delta. Право-канонические ядра
    # (кроме первого) ортонормированы по строкам, поэтому норма всего
    # тензора равна норме первого ядра.
    norm = backend.norm(cores[0])

    if norm == 0.0:
        delta = 0.0
    else:
        delta = (eps / math.sqrt(d - 1)) * norm

    r_prev = 1
    new_cores: list[DenseTensor] = []

    for k in range(d - 1):
        core = cores[k]
        r_left, n_k, r_right = core.shape
        mat = backend.reshape(core, (r_left * n_k, r_right))

        U, S, Vt = backend.svd(mat, full_matrices=False)
        rank = _compute_rank(S, delta, max_rank)

        U_trunc = _truncate_columns(U, rank, backend)
        S_trunc = _truncate_vector(S, rank, backend)
        Vt_trunc = _truncate_rows(Vt, rank, backend)

        new_core = backend.reshape(U_trunc, (r_prev, n_k, rank))
        new_cores.append(new_core)

        R = _multiply_diag_matrix(S_trunc, Vt_trunc, rank, backend)

        next_core = cores[k + 1]
        nr_left, nn_k, nr_right = next_core.shape
        next_mat = backend.reshape(next_core, (nr_left, nn_k * nr_right))
        new_next_mat = backend.matmul(R, next_mat)
        cores[k + 1] = backend.reshape(new_next_mat, (rank, nn_k, nr_right))

        r_prev = rank

    new_cores.append(cores[d - 1])

    return TTTensor(new_cores)


# ════════════════════════════════════════════════
# Вспомогательные функции
# ════════════════════════════════════════════════

def _compute_rank(
    S: DenseTensor,
    delta: float,
    max_rank: int | None
) -> int:
    """
    Возвращает int ранг усечения по вектору сингулярных значений.

    Args:
        S:        одномерный тензор формы (k,) — сингулярные значения
                  в порядке убывания
        delta:    абсолютный порог усечения (0 — без усечения по delta)
        max_rank: максимально допустимый ранг (None = без ограничения)
    """
    k = S.size
    if k == 0:
        return 0

    sigmas = S.data
    tail_sq = 0.0
    rank = k

    for i in range(k - 1, -1, -1):
        new_tail_sq = tail_sq + sigmas[i] * sigmas[i]
        if math.sqrt(new_tail_sq) > delta:
            break
        tail_sq = new_tail_sq
        rank = i

    rank = max(rank, 1)

    if max_rank is not None:
        rank = min(rank, max_rank)

    return rank


def _truncate_columns(
    matrix: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Возвращает матрицу, составленную из первых rank столбцов исходной матрицы.

    Args:
        matrix:  двумерный тензор формы (m, n)
        rank:    число сохраняемых столбцов
        backend: интерфейс backend
    """
    m, n = backend.shape(matrix)
    result = backend.zeros((m, rank))
    for i in range(m):
        for j in range(rank):
            backend.set_element(result, (i, j), backend.get_element(matrix, (i, j)))
    return result


def _truncate_rows(
    matrix: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Возвращает матрицу, составленную из первых rank строк исходной матрицы.

    Args:
        matrix:  двумерный тензор формы (k, n)
        rank:    число сохраняемых строк
        backend: интерфейс backend
    """
    k, n = backend.shape(matrix)
    result = backend.zeros((rank, n))
    for i in range(rank):
        for j in range(n):
            backend.set_element(result, (i, j), backend.get_element(matrix, (i, j)))
    return result


def _truncate_vector(
    vector: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Возвращает вектор, состоящий из первых rank элементов исходного вектора.

    Args:
        vector:  одномерный тензор формы (k,)
        rank:    число сохраняемых элементов
        backend: интерфейс backend
    """
    result = backend.zeros((rank,))
    for i in range(rank):
        backend.set_element(result, (i,), backend.get_element(vector, (i,)))
    return result


def _multiply_diag_matrix(
    diag_vec: DenseTensor,
    matrix: DenseTensor,
    rank: int,
    backend: BackendInterface
) -> DenseTensor:
    """
    Возвращает произведение диагональной матрицы на обычную матрицу:
        diag(diag_vec) @ matrix

    Args:
        diag_vec: одномерный тензор формы (rank,), содержащий диагональные элементы
        matrix:   двумерный тензор формы (rank, n)
        rank:     число строк матрицы и длина диагонального вектора
        backend:  интерфейс backend
    """
    _, n = backend.shape(matrix)
    result = backend.zeros((rank, n))
    for i in range(rank):
        d = backend.get_element(diag_vec, (i,))
        for j in range(n):
            val = d * backend.get_element(matrix, (i, j))
            backend.set_element(result, (i, j), val)
    return result
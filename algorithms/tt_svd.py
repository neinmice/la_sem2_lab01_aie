# algorithms/tt_svd.py

"""
TT-SVD алгоритм: разложение плотного тензора в TT-формат.
"""

import math

from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from processor_type.interface import BackendInterface


def tt_svd(
    tensor: DenseTensor,
    backend: BackendInterface,
    max_rank: int | None = None,
    eps: float = 1e-10
) -> TTTensor:
    """
    Возвращает TTTensor — тензор в TT-формате.

    Args:
        tensor:   DenseTensor с shape (n_0, n_1, ..., n_{d-1})
        backend:  интерфейс backend
        max_rank: максимальный TT-ранг (None = без ограничения)
        eps:      относительная точность усечения
    """
    shape = backend.shape(tensor)
    d = len(shape)
    norm = backend.norm(tensor)

    if d == 1:
        core = backend.reshape(tensor, (1, shape[0], 1))
        return TTTensor([core])

    if norm == 0.0:
        delta = 0.0
    else:
        delta = (eps / math.sqrt(d - 1)) * norm

    cores: list[DenseTensor] = []
    r_prev = 1
    # C хранит "остаток" в виде матрицы (r_prev * n_k, оставшийся размер)
    C = tensor

    for k in range(d - 1):
        n_k = shape[k]
        remaining_size = backend.size(C) // (r_prev * n_k)
        mat = backend.reshape(C, (r_prev * n_k, remaining_size))

        U, S, Vt = backend.svd(mat, full_matrices=False)
        rank = _compute_truncated_rank(S, delta, max_rank)

        U_trunc = _truncate_columns(U, rank, backend)
        S_trunc = _truncate_vector(S, rank, backend)
        Vt_trunc = _truncate_rows(Vt, rank, backend)

        core = backend.reshape(U_trunc, (r_prev, n_k, rank))
        cores.append(core)

        C = _multiply_diag_matrix(S_trunc, Vt_trunc, rank, backend)
        r_prev = rank

    last_n = shape[d - 1]
    last_core = backend.reshape(C, (r_prev, last_n, 1))
    cores.append(last_core)

    return TTTensor(cores)


# ════════════════════════════════════════════════
# Вспомогательные функции
# ════════════════════════════════════════════════

def _compute_truncated_rank(
    S: DenseTensor,
    delta: float,
    max_rank: int | None
) -> int:
    """
    Возвращает ранг усечения по сингулярным значениям.

    Args:
        S:        DenseTensor (k,) — сингулярные значения по убыванию
        delta:    порог усечения
        max_rank: максимальный ранг (None = без ограничения)
    """
    k = S.size
    if k == 0:
        return 0

    # Накопленная "хвостовая" энергия (в норме): сумма квадратов
    # сингулярных значений, начиная с конца.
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

    Используется после SVD для усечения матрицы левых сингулярных векторов:
        U in R^{m x n} -> U_trunc in R^{m x rank}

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
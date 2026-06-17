# algorithms/canonical_form.py

"""
Приведение TT-тензора в канонические формы (полная правая и
левая ортогонализация ядер).
"""

from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from processor_type.interface import BackendInterface


def left_canonicalize(tt: TTTensor, backend: BackendInterface) -> TTTensor:
    """
    Возвращает TTTensor — новый TT-тензор в лево-канонической форме.

    Args:
        tt:      исходный тензор
        backend: интерфейс backend
    """
    cores = [core.copy() for core in tt.cores]
    d = len(cores)

    for k in range(d - 1):
        r_left, n_k, r_right = cores[k].shape
        mat = backend.reshape(cores[k], (r_left * n_k, r_right))

        if r_left * n_k >= r_right:
            Q, R = backend.qr(mat)
            new_rank = backend.shape(Q)[1]
        else:
            # Избыточный ранг (r_right > r_left * n_k): тонкое QR неприменимо,
            # используем SVD, которое естественно сжимает ранг до
            # k = min(r_left * n_k, r_right).
            U, S, Vt = backend.svd(mat, full_matrices=False)
            new_rank = backend.shape(U)[1]
            Q = U
            m_rows, _ = backend.shape(Vt)
            R = backend.zeros((new_rank, r_right))
            for i in range(new_rank):
                s = backend.get_element(S, (i,))
                for j in range(r_right):
                    v_ij = backend.get_element(Vt, (i, j))
                    backend.set_element(R, (i, j), s * v_ij)

        cores[k] = backend.reshape(Q, (r_left, n_k, new_rank))

        next_core = cores[k + 1]
        nr_left, nn_k, nr_right = next_core.shape
        next_mat = backend.reshape(next_core, (nr_left, nn_k * nr_right))
        new_next_mat = backend.matmul(R, next_mat)
        cores[k + 1] = backend.reshape(new_next_mat, (new_rank, nn_k, nr_right))

    return TTTensor(cores)


def right_canonicalize(tt: TTTensor, backend: BackendInterface) -> TTTensor:
    """
    Возвращает TTTensor — новый TT-тензор в право-канонической форме.

    Args:
        tt:      исходный тензор
        backend: интерфейс backend
    """
    cores = [core.copy() for core in tt.cores]
    d = len(cores)

    for k in range(d - 1, 0, -1):
        r_left, n_k, r_right = cores[k].shape
        mat = backend.reshape(cores[k], (r_left, n_k * r_right))

        if r_left <= n_k * r_right:
            # Обычный случай: LQ через QR транспонированной матрицы.
            mat_t = backend.transpose(mat)
            Q, R = backend.qr(mat_t)
            new_rank = backend.shape(Q)[1]
            Q_t = backend.transpose(Q)
            R_t = backend.transpose(R)
        else:
            # Избыточный ранг (r_left > n_k * r_right): тонкое QR неприменимо,
            # используем SVD, которое естественно сжимает ранг до
            # k = min(r_left, n_k * r_right).
            U, S, Vt = backend.svd(mat, full_matrices=False)
            new_rank = backend.shape(Vt)[0]
            Q_t = Vt
            # L = U @ diag(S), такая, что mat = L @ Q_t
            L = backend.zeros((r_left, new_rank))
            for i in range(r_left):
                for j in range(new_rank):
                    s = backend.get_element(S, (j,))
                    u_ij = backend.get_element(U, (i, j))
                    backend.set_element(L, (i, j), u_ij * s)
            R_t = L

        cores[k] = backend.reshape(Q_t, (new_rank, n_k, r_right))

        prev_core = cores[k - 1]
        pr_left, pn_k, pr_right = prev_core.shape
        prev_mat = backend.reshape(prev_core, (pr_left * pn_k, pr_right))
        new_prev_mat = backend.matmul(prev_mat, R_t)
        cores[k - 1] = backend.reshape(new_prev_mat, (pr_left, pn_k, new_rank))

    return TTTensor(cores)


# ════════════════════════════════════════════════
# Вспомогательные функции
# ════════════════════════════════════════════════

def _numerical_rank(
    S: DenseTensor,
    rel_tol: float = 1e-8,
    abs_tol: float = 1e-12
) -> int:
    """
    Возвращает числовой ранг матрицы по вектору сингулярных значений.

    Сингулярное число σ_i считаем ненулевым, если:
        |σ_i| > max(abs_tol, rel_tol * max(σ_1, ..., σ_n))

    Args:
        S:       одномерный тензор формы (k,) — сингулярные значения
                 в порядке убывания
        rel_tol: относительный допуск (по умолчанию 1e-8)
        abs_tol: абсолютный допуск (по умолчанию 1e-12)
    """
    if S.size == 0:
        return 0

    max_sigma = max(S.data)
    threshold = max(abs_tol, rel_tol * max_sigma)

    rank = 0
    for sigma in S.data:
        if abs(sigma) > threshold:
            rank += 1
        else:
            break

    return max(rank, 1) if max_sigma > abs_tol else 0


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
        rank:     длина диагонального вектора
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


def _multiply_columns_by_diag(
    matrix: DenseTensor,
    diag_vec: DenseTensor,
    backend: BackendInterface
) -> DenseTensor:
    """
    Возвращает результат произведения обычной матрицы на диагональную:
        matrix @ diag(diag_vec)

    Args:
        matrix:   двумерный тензор формы (m, n)
        diag_vec: одномерный тензор формы (rank,), содержащий диагональные элементы
        backend:  интерфейс backend
    """
    m, n = backend.shape(matrix)
    result = backend.zeros((m, n))
    for i in range(m):
        for j in range(n):
            d = backend.get_element(diag_vec, (j,))
            val = backend.get_element(matrix, (i, j)) * d
            backend.set_element(result, (i, j), val)
    return result
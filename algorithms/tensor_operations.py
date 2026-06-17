# algorithms/tensor_operations.py

"""
Базовые операции с TT-тензорами.

Все операции работают напрямую с TT-ядрами,
не восстанавливая полный тензор.

Содержит:
    - tt_add:         поэлементное сложение
    - tt_scalar_mul:  умножение на скаляр
    - tt_hadamard:    поэлементное произведение (Адамар)
    - tt_dot:         скалярное произведение <A, B>
    - tt_norm:        Фробениусова норма
    - tt_diff_norm:   ||A - B||_F без восстановления полных тензоров

Все операции через backend.
"""

import math

from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from processor_type.interface import BackendInterface


Number = int | float


def tt_add(
    tt1: TTTensor,
    tt2: TTTensor,
    backend: BackendInterface
) -> TTTensor:
    """
    Возвращает результат поэлементного сложения двух TT-тензоров.

    Args:
        tt1, tt2: TTTensor с одинаковым shape
        backend:  интерфейс backend
    """
    if tt1.shape != tt2.shape:
        raise ValueError(
            f"Формы TT-тензоров не совпадают: {tt1.shape} != {tt2.shape}"
        )

    d = tt1.order
    new_cores: list[DenseTensor] = []

    if d == 1:
        # Особый случай 1D: ядра имеют форму (1, n_0, 1), сумма — поэлементное сложение
        core1 = tt1.cores[0]
        core2 = tt2.cores[0]
        new_core = backend.add(core1, core2)
        new_cores.append(new_core)
        return TTTensor(new_cores)

    for k in range(d):
        c1 = tt1.cores[k]
        c2 = tt2.cores[k]
        r1_left, n_k, r1_right = c1.shape
        r2_left, _, r2_right = c2.shape

        if k == 0:
            # Горизонтальная конкатенация по r_right
            new_r_left = 1
            new_r_right = r1_right + r2_right
            new_core = backend.zeros((new_r_left, n_k, new_r_right))
            for j in range(n_k):
                for l in range(r1_right):
                    val = backend.get_element(c1, (0, j, l))
                    backend.set_element(new_core, (0, j, l), val)
                for l in range(r2_right):
                    val = backend.get_element(c2, (0, j, l))
                    backend.set_element(new_core, (0, j, r1_right + l), val)
        elif k == d - 1:
            # Вертикальная конкатенация по r_left
            new_r_left = r1_left + r2_left
            new_r_right = 1
            new_core = backend.zeros((new_r_left, n_k, new_r_right))
            for j in range(n_k):
                for i in range(r1_left):
                    val = backend.get_element(c1, (i, j, 0))
                    backend.set_element(new_core, (i, j, 0), val)
                for i in range(r2_left):
                    val = backend.get_element(c2, (i, j, 0))
                    backend.set_element(new_core, (r1_left + i, j, 0), val)
        else:
            # Блочно-диагональная по (r_left, r_right)
            new_r_left = r1_left + r2_left
            new_r_right = r1_right + r2_right
            new_core = backend.zeros((new_r_left, n_k, new_r_right))
            for j in range(n_k):
                for i in range(r1_left):
                    for l in range(r1_right):
                        val = backend.get_element(c1, (i, j, l))
                        backend.set_element(new_core, (i, j, l), val)
                for i in range(r2_left):
                    for l in range(r2_right):
                        val = backend.get_element(c2, (i, j, l))
                        backend.set_element(new_core, (r1_left + i, j, r1_right + l), val)

        new_cores.append(new_core)

    return TTTensor(new_cores)


def tt_scalar_mul(
    tt: TTTensor,
    alpha: Number,
    backend: BackendInterface
) -> TTTensor:
    """
    Возвращает результат умножения TT-тензора на скаляр.
    Модифицируем только первое ядро.

    Args:
        tt:      TTTensor
        alpha:   число
        backend: интерфейс backend
    """
    new_cores = [core.copy() for core in tt.cores]
    new_cores[0] = backend.scale(new_cores[0], alpha)
    return TTTensor(new_cores)


def tt_hadamard(
    tt1: TTTensor,
    tt2: TTTensor,
    backend: BackendInterface
) -> TTTensor:
    """
    Возвращает результат поэлементного произведения (произведения Адамара).

    Args:
        tt1, tt2: TTTensor с одинаковым shape
        backend:  интерфейс backend
    """
    if tt1.shape != tt2.shape:
        raise ValueError(
            f"Формы TT-тензоров не совпадают: {tt1.shape} != {tt2.shape}"
        )

    d = tt1.order
    new_cores: list[DenseTensor] = []

    for k in range(d):
        c1 = tt1.cores[k]
        c2 = tt2.cores[k]
        r1_left, n_k, r1_right = c1.shape
        r2_left, _, r2_right = c2.shape

        new_r_left = r1_left * r2_left
        new_r_right = r1_right * r2_right
        new_core = backend.zeros((new_r_left, n_k, new_r_right))

        for i1 in range(r1_left):
            for i2 in range(r2_left):
                i = i1 * r2_left + i2
                for j in range(n_k):
                    for l1 in range(r1_right):
                        for l2 in range(r2_right):
                            l = l1 * r2_right + l2
                            val = (backend.get_element(c1, (i1, j, l1)) *
                                   backend.get_element(c2, (i2, j, l2)))
                            backend.set_element(new_core, (i, j, l), val)

        new_cores.append(new_core)

    return TTTensor(new_cores)


def tt_dot(
    tt1: TTTensor,
    tt2: TTTensor,
    backend: BackendInterface
) -> Number:
    """
    Возвращает скалярное произведение двух TT-тензоров: <tt1, tt2>.

    Args:
        tt1, tt2: TTTensor с одинаковым shape
        backend:  интерфейс backend
    """
    if tt1.shape != tt2.shape:
        raise ValueError(
            f"Формы TT-тензоров не совпадают: {tt1.shape} != {tt2.shape}"
        )

    d = tt1.order

    # M_k имеет форму (rA_k, rB_k); стартуем с M_0 = [[1.0]] (rA_0 = rB_0 = 1)
    M = [[1.0]]
    rA_cur, rB_cur = 1, 1

    for k in range(d):
        A = tt1.cores[k]
        B = tt2.cores[k]
        rA_left, n_k, rA_right = A.shape
        rB_left, _, rB_right = B.shape

        # Шаг 1: T[i_A, j, i_B] = Σ_{i_A_old} M[i_A_old, i_B_old? нет, сначала по A]
        # Эффективнее: сначала свернём M с A по rA_left:
        # X[i_B_old, j, i_A_new] = Σ_{i_A_old} M[i_A_old, i_B_old] * A[i_A_old, j, i_A_new]
        X = [[[0.0] * rA_right for _ in range(n_k)] for _ in range(rB_left)]
        for i_B_old in range(rB_left):
            for j in range(n_k):
                for i_A_new in range(rA_right):
                    s = 0.0
                    for i_A_old in range(rA_left):
                        s += (M[i_A_old][i_B_old] *
                              backend.get_element(A, (i_A_old, j, i_A_new)))
                    X[i_B_old][j][i_A_new] = s

        # Шаг 2: M_new[i_A_new, i_B_new] = Σ_{i_B_old, j} X[i_B_old, j, i_A_new] * B[i_B_old, j, i_B_new]
        new_M = [[0.0] * rB_right for _ in range(rA_right)]
        for i_A_new in range(rA_right):
            for i_B_new in range(rB_right):
                s = 0.0
                for i_B_old in range(rB_left):
                    for j in range(n_k):
                        s += (X[i_B_old][j][i_A_new] *
                              backend.get_element(B, (i_B_old, j, i_B_new)))
                new_M[i_A_new][i_B_new] = s

        M = new_M
        rA_cur, rB_cur = rA_right, rB_right

    # На выходе M имеет форму (1, 1)
    return M[0][0]


def tt_norm(
    tt: TTTensor,
    backend: BackendInterface
) -> float:
    """
    Возвращает Фробениусову норму TT-тензора.

    Args:
        tt:      TTTensor
        backend: интерфейс backend
    """
    dot = tt_dot(tt, tt, backend)
    return math.sqrt(max(dot, 0.0))


def tt_diff_norm(
    tt1: TTTensor,
    tt2: TTTensor,
    backend: BackendInterface
) -> float:
    """
    Возвращает норму разности: ||tt1 - tt2||_F.
    Вычисляется без восстановления полных тензоров:

    Args:
        tt1, tt2: TTTensor
        backend:  интерфейс backend
    """
    aa = tt_dot(tt1, tt1, backend)
    bb = tt_dot(tt2, tt2, backend)
    ab = tt_dot(tt1, tt2, backend)
    val = aa - 2.0 * ab + bb
    return math.sqrt(max(val, 0.0))
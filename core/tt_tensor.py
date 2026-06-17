# core/tt_tensor.py

"""
Тензор в TT-формате (Tensor Train).

TT-тензор порядка d с shape (n_0, n_1, ..., n_{d-1}) хранится как
список d ядер (cores), где k-е ядро — это 3D DenseTensor с shape:
    (r_k, n_k, r_{k+1})

Граничные условия: r_0 = r_d = 1.

TT-ранги: (r_0, r_1, ..., r_d) = (1, r_1, ..., r_{d-1}, 1).
"""

from __future__ import annotations

from core.dense_tensor import DenseTensor
from core.utils import validate_shape, compute_size


class TTTensor:
    """
    Тензор в TT-формате.

    Атрибуты:
        cores:  список DenseTensor, каждый с shape (r_k, n_k, r_{k+1})
        order:  порядок тензора d (число мод)
        shape:  кортеж (n_0, n_1, ..., n_{d-1})
        ranks:  кортеж TT-рангов (r_0, r_1, ..., r_d), r_0 = r_d = 1
    """

    __slots__ = ('cores', 'order', 'shape', 'ranks')

    # ────────────────────────────────────────────
    # Конструкторы
    # ────────────────────────────────────────────

    def __init__(self, cores: list[DenseTensor]) -> None:
        """
        Создаёт TT-тензор из списка ядер.

        Args:
            cores: список DenseTensor, каждый с shape (r_k, n_k, r_{k+1})
        """
        if not cores:
            raise ValueError("Список ядер не может быть пустым")

        order = len(cores)
        shape = []
        ranks = []

        for k, core in enumerate(cores):
            if core.ndim != 3:
                raise ValueError(
                    f"Ядро {k} должно быть 3D тензором, получено ndim={core.ndim}"
                )
            r_left, n_k, r_right = core.shape
            shape.append(n_k)
            ranks.append(r_left)

            if k > 0:
                prev_r_right = cores[k - 1].shape[2]
                if prev_r_right != r_left:
                    raise ValueError(
                        f"Несовместимые ранги между ядрами {k - 1} и {k}: "
                        f"{prev_r_right} != {r_left}"
                    )

        ranks.append(cores[-1].shape[2])

        if ranks[0] != 1:
            raise ValueError(f"Граничный ранг r_0 должен быть равен 1, получено {ranks[0]}")
        if ranks[-1] != 1:
            raise ValueError(f"Граничный ранг r_d должен быть равен 1, получено {ranks[-1]}")

        self.cores = cores
        self.order = order
        self.shape = tuple(shape)
        self.ranks = tuple(ranks)


    @staticmethod
    def random(shape, ranks, seed=None):
        """
        Создаёт случайный TT-тензор с заданными рангами.

        Args:
            shape:  кортеж размеров мод (n_0, ..., n_{d-1})
            ranks:  кортеж TT-рангов (r_0, r_1, ..., r_d)
                    или список внутренних рангов (r_1, ..., r_{d-1})
            seed:   seed для воспроизводимости

        NB: это отладочная функция, она не проверяется тестами
        """
        validated_shape = validate_shape(shape)
        d = len(validated_shape)

        ranks = list(ranks)
        if len(ranks) == d + 1:
            full_ranks = ranks
        elif len(ranks) == d - 1:
            full_ranks = [1] + ranks + [1]
        else:
            raise ValueError(
                f"ranks должен иметь длину {d - 1} (внутренние ранги) "
                f"или {d + 1} (полные ранги), получено {len(ranks)}"
            )

        rng_seed_offset = 0
        cores = []
        for k in range(d):
            r_left = full_ranks[k]
            n_k = validated_shape[k]
            r_right = full_ranks[k + 1]
            core_seed = None if seed is None else seed + rng_seed_offset
            core = DenseTensor.random(
                (r_left, n_k, r_right),
                low=-5,
                high=5,
                integer=True,
                seed=core_seed,
            )
            cores.append(core)
            rng_seed_offset += 1

        return TTTensor(cores)

    # ────────────────────────────────────────────
    # Доступ к элементам
    # ────────────────────────────────────────────

    def get_element(
        self,
        indices: tuple[int, ...] | list[int]
    ) -> float:
        """
        Возвращает элемент TT-тензора по его мультииндексу.

        Args:
            indices: кортеж/список длины d
        """
        indices = tuple(indices)
        if len(indices) != self.order:
            raise ValueError(
                f"Ожидалось {self.order} индексов, получено {len(indices)}"
            )

        # vec имеет форму (1, r_k) - "вектор-строка"
        vec = [1.0]

        for k in range(self.order):
            core = self.cores[k]
            r_left, n_k, r_right = core.shape
            idx = indices[k]

            # Слайс ядра по фиксированному idx моды: матрица (r_left, r_right)
            new_vec = [0.0] * r_right
            for j in range(r_right):
                s = 0.0
                for i in range(r_left):
                    s += vec[i] * core[i, idx, j]
                new_vec[j] = s
            vec = new_vec

        return vec[0]

    # ────────────────────────────────────────────
    # Восстановление полного тензора
    # ────────────────────────────────────────────

    def full(self) -> DenseTensor:
        """Возвращает полный DenseTensor из его TT-формата."""
        # result имеет форму (1, n_0 * ... * n_{k-1}, r_k) на каждом шаге
        # стартуем с формы (1, 1, r_0) = (1, 1, 1)
        result = self.cores[0].copy()  # (r_0=1, n_0, r_1)

        accumulated_size = self.cores[0].shape[1]
        r_right = self.cores[0].shape[2]
        result = result.reshape((accumulated_size, r_right))

        for k in range(1, self.order):
            core = self.cores[k]
            r_left, n_k, r_right_k = core.shape
            core_mat = core.reshape((r_left, n_k * r_right_k))

            # (accumulated_size, r_left) @ (r_left, n_k * r_right_k)
            new_result = DenseTensor.zeros((accumulated_size, n_k * r_right_k))
            for i in range(accumulated_size):
                for j in range(n_k * r_right_k):
                    s = 0.0
                    for p in range(r_left):
                        s += result[i, p] * core_mat[p, j]
                    new_result[i, j] = s

            accumulated_size *= n_k
            result = new_result.reshape((accumulated_size, r_right_k))

        # result имеет форму (n_0 * ... * n_{d-1}, 1)
        return result.reshape(self.shape)

    # ────────────────────────────────────────────
    # Информация и отладка
    # ────────────────────────────────────────────

    def core_sizes(self) -> list[tuple[int, ...]]:
        """Возвращает размеры всех ядер."""
        return [core.shape for core in self.cores]

    def total_storage(self) -> int:
        """
        Возвращает общее число элементов во всех ядрах.
        Это то, сколько памяти реально занимает TT-тензор.
        """
        return sum(core.size for core in self.cores)

    def compression_ratio(self) -> float:
        """
        Возвращает отношение числа элементов полного тензора к числу
        элементов TT-тензора. Показывает, насколько TT-формат компактнее.
        """
        full_size = compute_size(self.shape)
        return full_size / self.total_storage()

    def copy(self) -> TTTensor:
        """Возвращает глубокую копию TT-тензора."""
        return TTTensor([core.copy() for core in self.cores])

    def __repr__(self) -> str:
        """
        Возвращает строковое представление TT-тензора для отладки.

        Формирует многострочную строку с основной служебной информацией
        об объекте:
            - порядок тензора (order),
            - исходная форма (shape),
            - TT-ранги (ranks),
            - размеры TT-ядер (cores),
            - суммарный объём хранения в элементах.

        NB: это отладочная функция, которая не покрывается тестами
        """
        lines = [
            "TTTensor(",
            f"  order={self.order},",
            f"  shape={self.shape},",
            f"  ranks={self.ranks},",
            f"  cores={self.core_sizes()},",
            f"  total_storage={self.total_storage()}",
            ")",
        ]
        return "\n".join(lines)

    def __str__(self) -> str:
        """
        Возвращает строковое представление TT-тензора.

        Делегирует работу методу __repr__, обеспечивая единый формат
        отображения при вызове.
        """
        return self.__repr__()
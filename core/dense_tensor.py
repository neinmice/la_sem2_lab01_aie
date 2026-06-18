# core/dense_tensor.py

"""Функции для работы с тензорами в стандартной плотной форме."""


from __future__ import annotations

import random
import math

from core.utils import (
    validate_shape,
    compute_size,
    compute_strides,
    multi_index_to_flat,
    flat_to_multi_index,
check_shapes_match,
)


class DenseTensor:
    """
    Плотный тензор произвольного порядка.

    Атрибуты:
        shape:   кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
        ndim:    порядок тензора (число мод)
        size:    общее число элементов
        data:    плоский список значений (row-major / C-order)
        strides: шаги для перевода мультииндекса в плоский индекс
    """

    __slots__ = ('shape', 'ndim', 'size', 'data', 'strides')

    # ────────────────────────────────────────────
    # Конструкторы
    # ────────────────────────────────────────────

    def __init__(
        self,
        shape: tuple[int, ...] | list[int],
        data: list[float] | None = None,
        fill: float = 0.0
    ) -> None:
        """
        Создаёт тензор заданной формы.

        Args:
            shape: кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
            data:  плоский список значений (если None — заполняется fill)
            fill:  значение для заполнения (по умолчанию 0.0)
        """
        validated_shape = validate_shape(shape)
        size = compute_size(validated_shape)

        if data is None:
            data = [fill] * size
        else:
            if len(data) != size:
                raise ValueError(
                    f"Длина data ({len(data)}) не совпадает с size "
                    f"шейпа {validated_shape} ({size})"
                )
            data = list(data)

        self.shape = validated_shape
        self.ndim = len(validated_shape)
        self.size = size
        self.data = data
        self.strides = compute_strides(validated_shape)

    @staticmethod
    def zeros(shape: tuple[int, ...] | list[int]) -> DenseTensor:
        """
        Возвращает тензор, заполненный нулями.

        Args:
            shape: кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
        """
        return DenseTensor(shape, fill=0.0)

    @staticmethod
    def ones(shape: tuple[int, ...] | list[int]) -> DenseTensor:
        """
        Возвращает тензор, заполненный единицами.

        Args:
            shape: кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
        """
        return DenseTensor(shape, fill=1.0)

    @staticmethod
    def random(
        shape: tuple[int, ...] | list[int],
        low: int = -5,
        high: int = 5,
        integer: bool = True,
        seed: int | None = None
    ) -> DenseTensor:
        """
        Возвращает тензор со случайными значениями.

        Args:
            shape:   кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
            low:     нижняя граница значений тензора
            high:    верхняя граница значений тензора
            integer: True — целые числа, False — вещественные
            seed:    seed для воспроизводимости (None — без фиксации)

        NB: эта функция не тестируется, ее можно использовать для отладки
        """
        rng = random.Random(seed)
        validated_shape = validate_shape(shape)
        size = compute_size(validated_shape)

        if integer:
            data = [float(rng.randint(low, high)) for _ in range(size)]
        else:
            data = [rng.uniform(low, high) for _ in range(size)]

        return DenseTensor(validated_shape, data=data)

    @staticmethod
    def from_nested_list(nested: list) -> DenseTensor:
        """
        Создаёт тензор из вложенного списка Python.
        Автоматически определяет shape.

        Args:
            nested: список
        """
        shape = []
        level = nested
        while isinstance(level, (list, tuple)):
            shape.append(len(level))
            level = level[0] if len(level) > 0 else None

        data = []

        def _flatten(node, depth):
            if depth == len(shape):
                data.append(float(node))
                return
            if not isinstance(node, (list, tuple)) or len(node) != shape[depth]:
                raise ValueError(
                    "Вложенный список имеет несогласованную форму"
                )
            for item in node:
                _flatten(item, depth + 1)

        _flatten(nested, 0)

        return DenseTensor(tuple(shape), data=data)

    # ────────────────────────────────────────────
    # Индексация
    # ────────────────────────────────────────────

    def _validate_index(
        self,
        multi_index: tuple[int, ...] | int
    ) -> tuple[int, ...]:
        """
        Возвращает нормализованный мультииндекс в виде кортежа.

        Args:
            multi_index: кортеж индексов (i_0, i_1, ..., i_{d-1}) или целое число
        """
        if isinstance(multi_index, int):
            multi_index = (multi_index,)
        else:
            multi_index = tuple(multi_index)

        if len(multi_index) != self.ndim:
            raise IndexError(
                f"Ожидалось {self.ndim} индексов, получено {len(multi_index)}"
            )

        normalized = []
        for axis, idx in enumerate(multi_index):
            dim = self.shape[axis]
            if idx < 0:
                idx += dim
            if idx < 0 or idx >= dim:
                raise IndexError(
                    f"Индекс {multi_index[axis]} вне диапазона для моды "
                    f"{axis} размера {dim}"
                )
            normalized.append(idx)

        return tuple(normalized)

    def __getitem__(self, multi_index: tuple[int, ...] | int) -> float:
        """
        Возвращает значение элемента по заданному мультииндексу.

        Args:
            multi_index: кортеж индексов (i_0, i_1, ..., i_{d-1}) или целое число
        """
        normalized = self._validate_index(multi_index)
        flat = multi_index_to_flat(normalized, self.strides)
        return self.data[flat]

    def __setitem__(
        self,
        multi_index: tuple[int, ...] | int,
        value: float
    ) -> None:
        """
        Устанавливает новое значение элемента по заданному мультииндексу.

        Args:
            multi_index: кортеж индексов (i_0, i_1, ..., i_{d-1}) или целое число
            value:       новое значение (число)
        """
        normalized = self._validate_index(multi_index)
        flat = multi_index_to_flat(normalized, self.strides)
        self.data[flat] = value

    # ────────────────────────────────────────────
    # Преобразования формы
    # ────────────────────────────────────────────

    def reshape(self, new_shape: tuple[int, ...] | list[int]) -> DenseTensor:
        """
        Возвращает новый объект тензора с новой формой и скопированными данными.

        Args:
            new_shape: кортеж новых размеров (n'_0, n'_1, ..., n'_{k-1})
        """
        validated_shape = validate_shape(new_shape)
        new_size = compute_size(validated_shape)
        if new_size != self.size:
            raise ValueError(
                f"Невозможно сделать reshape тензора размера {self.size} "
                f"в форму {validated_shape} (размер {new_size})"
            )
        return DenseTensor(validated_shape, data=list(self.data))

    def unfolding(self, mode: int) -> DenseTensor:
        """
        Возвращает матрицу — развертку тензора по моде n.

        Args:
            mode: номер моды (0 ≤ mode < ndim), которая становится индексом строк
        """
        if mode < 0 or mode >= self.ndim:
            raise ValueError(
                f"mode должен быть в диапазоне [0, {self.ndim}), получено {mode}"
            )

        n_mode = self.shape[mode]
        other_modes = [m for m in range(self.ndim) if m != mode]
        n_cols = 1
        for m in other_modes:
            n_cols *= self.shape[m]

        result = DenseTensor.zeros((n_mode, n_cols))

        for flat_index in range(self.size):
            multi_index = flat_to_multi_index(flat_index, self.shape)
            row = multi_index[mode]
            col = 0
            for m in other_modes:
                col = col * self.shape[m] + multi_index[m]
            result[row, col] = self.data[flat_index]

        return result

    def left_unfolding(self, k: int) -> DenseTensor:
        """
        Возвращает матрицу — "левую развертку" тензора для TT-SVD.

        Args:
            k: номер границы разбиения (0 ≤ k < ndim - 1)
        """
        if k < 0 or k >= self.ndim - 1:
            raise ValueError(
                f"k должен быть в диапазоне [0, {self.ndim - 1}), получено {k}"
            )

        n_rows = 1
        for m in range(k + 1):
            n_rows *= self.shape[m]

        n_cols = 1
        for m in range(k + 1, self.ndim):
            n_cols *= self.shape[m]

        return self.reshape((n_rows, n_cols))

    # ────────────────────────────────────────────
    # Копирование
    # ────────────────────────────────────────────

    def copy(self) -> DenseTensor:
        """Возвращает глубокую копию тензора."""
        return DenseTensor(self.shape, data=list(self.data))

    # ────────────────────────────────────────────
    # Арифметика
    # ────────────────────────────────────────────

    def norm(self) -> float:
        """Возвращает Фробениусову норму тензора."""
        return math.sqrt(sum(x * x for x in self.data))

    def __add__(self, other: DenseTensor) -> DenseTensor:
        """
        Возвращает тензор — результат поэлементного сложения: t1 + t2.

        Args:
            other: t2
        """
        check_shapes_match(self.shape, other.shape)
        new_data = [a + b for a, b in zip(self.data, other.data)]
        return DenseTensor(self.shape, data=new_data)

    def __sub__(self, other: DenseTensor) -> DenseTensor:
        """
        Возвращает тензор — результат поэлементного вычитания: t1 - t2.

        Args:
            other: t2
        """
        check_shapes_match(self.shape, other.shape)
        new_data = [a - b for a, b in zip(self.data, other.data)]
        return DenseTensor(self.shape, data=new_data)

    def __mul__(self, scalar: float | int) -> DenseTensor:
        """
        Возвращает тензор — результат умножения тензора на скаляр: t1 * scalar.

        Args:
            scalar: число
        """
        new_data = [x * scalar for x in self.data]
        return DenseTensor(self.shape, data=new_data)

    def __rmul__(self, scalar: float | int) -> DenseTensor:
        """
        Возвращает тензор — результат умножения тензора на скаляр: scalar * t1.

        Args:
            scalar: число, на которое умножаем
        """
        return self.__mul__(scalar)

    def __neg__(self) -> DenseTensor:
        """Возвращает тензор — результат умножения тензора на -1."""
        return self.__mul__(-1)

    # ────────────────────────────────────────────
    # Сравнение и отладка
    # ────────────────────────────────────────────

    def allclose(
        self,
        other: DenseTensor,
        atol: float = 1e-8,
        rtol: float = 1e-5
    ) -> bool:
        """
        Возвращает True, если тензоры равны с заданной точностью.

        Условие равенства: shape равны и для каждой пары элементов
        тензоров с равными индексами выполняется:
            |a - b| <= atol + rtol * max(|a|, |b|)


        Args:
            other: DenseTensor для сравнения
            atol:  абсолютная погрешность (по умолчанию 1e-8)
            rtol:  относительная погрешность (по умолчанию 1e-5)
        """
        if self.shape != other.shape:
            return False

        for a, b in zip(self.data, other.data):
            if abs(a - b) > atol + rtol * max(abs(a), abs(b)):
                return False

        return True

    def to_nested_list(self) -> list:
        """Возвращает тензор в формате вложенного списка."""
        def _build(shape, data_iter):
            if len(shape) == 0:
                return next(data_iter)
            return [_build(shape[1:], data_iter) for _ in range(shape[0])]

        if self.ndim == 0:
            return self.data[0]

        data_iter = iter(self.data)
        return _build(self.shape, data_iter)

    def __repr__(self) -> str:
        """
        Возвращает строковое представление тензора для отладки.

        NB: эта функция не проверяется тестами, ее реализация может быть произвольной
        """
        return f"DenseTensor(shape={self.shape}, data={self.data})"

    def __str__(self) -> str:
        """Возвращает строковое представление тензора для отладки."""
        return self.__repr__()
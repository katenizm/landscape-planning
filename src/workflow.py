"""Связь между точкой запуска и этапами обработки.

Сейчас файл получает пути к границе и нормативным зонам, параметры слоёв и
размер ячейки. Этапы запускаются последовательно: граница, сетка, нормативная
проверка.

Результаты — объекты ``BoundaryReport``, ``GridReport`` и ``NormativeReport``.
Другие этапы будут добавляться только после отдельного согласования.
"""

from pathlib import Path

from .boundary import BoundaryReport, prepare_boundary
from .grid import GridReport, build_grid
from .standards import NormativeReport, run_normative_check


def run_boundary_stage(
    input_path: str | Path,
    *,
    layer: str | None = None,
    output_dir: str | Path = Path("data/output"),
) -> BoundaryReport:
    """Запустить реализованный этап проверки границы.

    Параметры:
        input_path: путь к исходному GeoPackage или GeoJSON.
        layer: название слоя GeoPackage или ``None``.
        output_dir: папка для рабочей границы и отчёта.
    Возвращает:
        ``BoundaryReport`` с результатами проверки.
    Ошибки:
        Передаёт выше ``BoundaryValidationError`` из модуля ``src.boundary``;
        точка запуска затем показывает эту ошибку пользователю.
    """

    return prepare_boundary(input_path, layer=layer, output_dir=output_dir)


def run_grid_stage(
    boundary_path: str | Path,
    *,
    manual_cell_size_m: float | None = None,
    recommended_cell_size_m: float = 500.0,
    output_dir: str | Path = Path("data/output"),
) -> GridReport:
    """Запустить этап построения квадратной сетки.

    Параметры:
        boundary_path: путь к проверенной рабочей границе.
        manual_cell_size_m: ручной размер ячейки или ``None``.
        recommended_cell_size_m: техническая рекомендация в метрах.
        output_dir: папка для сетки и отчёта.
    Возвращает:
        ``GridReport`` с настройками и результатами построения.
    Ошибки:
        Передаёт выше ``GridValidationError`` из модуля ``src.grid``.
    """

    return build_grid(
        boundary_path,
        manual_cell_size_m=manual_cell_size_m,
        recommended_cell_size_m=recommended_cell_size_m,
        output_dir=output_dir,
    )


def run_normative_stage(
    zones_path: str | Path,
    *,
    zones_layer: str | None = None,
    grid_path: str | Path,
    boundary_path: str | Path,
    output_dir: str | Path = Path("data/output"),
) -> NormativeReport:
    """Запустить нормативную проверку готовой сетки.

    Параметры:
        zones_path: путь к нормативным зонам.
        zones_layer: название слоя GeoPackage или ``None``.
        grid_path: путь к квадратной сетке.
        boundary_path: путь к рабочей границе.
        output_dir: папка для нормативной сетки и отчёта.
    Возвращает:
        ``NormativeReport`` со сводными результатами проверки.
    Ошибки:
        Передаёт выше ``NormativeValidationError`` из ``src.standards``.
    """

    return run_normative_check(
        zones_path,
        zones_layer=zones_layer,
        grid_path=grid_path,
        boundary_path=boundary_path,
        output_dir=output_dir,
    )

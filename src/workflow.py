"""Связь между точкой запуска и этапами обработки.

Сейчас файл получает путь к границе, параметры слоя и размеры ячейки. Сначала
он запускает проверку границы, а затем передаёт её рабочую копию модулю сетки.

Результаты — объекты ``BoundaryReport`` и ``GridReport``. Другие этапы будут
добавляться только после отдельного согласования.
"""

from pathlib import Path

from .boundary import BoundaryReport, prepare_boundary
from .grid import GridReport, build_grid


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

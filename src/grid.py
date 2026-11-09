"""Этап построения воспроизводимой квадратной сетки.

Модуль получает проверенную рабочую границу в метрической системе координат,
предварительно рекомендуемый размер ячейки и необязательный ручной размер.
Рекомендация ver1 равна 500 метрам и является технической настройкой первой
апробации, а не научным нормативом.

Результат работы — GeoPackage ``grid.gpkg`` с полными квадратами и JSON-отчёт
``grid_report.json``. Исходная и рабочая границы не изменяются.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import geopandas as gpd
from pyproj import CRS
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry


DEFAULT_RECOMMENDED_CELL_SIZE_M = 500.0
BOUNDARY_LAYER = "working_boundary"
GRID_LAYER = "grid"
POLYGON_TYPES = {"Polygon", "MultiPolygon"}


class GridValidationError(ValueError):
    """Ошибка, после которой строить сетку небезопасно.

    Текст ошибки предназначен для пользователя и объясняет, какое условие
    нарушено: например, отсутствует рабочая граница или размер ячейки неверен.
    """


@dataclass(frozen=True)
class GridReport:
    """Показатели, которые сохраняются в отчёте о построении сетки."""

    boundary_file: str
    boundary_layer: str
    working_crs: str
    territory_area_sq_km: float
    recommended_cell_size_m: float
    manual_cell_size_m: float | None
    used_cell_size_m: float
    cell_size_source: str
    rounding_applied: bool
    rounding_rule: str
    origin_x_m: float
    origin_y_m: float
    origin_rule: str
    extent_row_count: int
    extent_column_count: int
    saved_cell_count: int
    boundary_cell_count: int
    grid_file: str
    grid_layer: str

    def to_dict(self) -> dict[str, object]:
        """Подготовить отчёт для записи в JSON.

        Параметры: используются поля текущего объекта ``GridReport``.
        Возвращает: словарь с настройками и результатами построения сетки.
        Ошибки: самостоятельно ошибок проверки не создаёт.
        """

        return asdict(self)


def _crs_code(crs: CRS) -> str:
    """Получить короткое обозначение системы координат.

    Параметры:
        crs: система координат рабочей границы.
    Возвращает:
        Код вида ``EPSG:32648`` или полное описание, если короткого кода нет.
    Ошибки:
        Самостоятельно ошибок проверки не создаёт.
    """

    authority = crs.to_authority()
    if authority is not None:
        return f"{authority[0]}:{authority[1]}"
    return crs.to_string()


def _check_cell_size(value: float, parameter_name: str) -> float:
    """Проверить один размер стороны ячейки.

    Параметры:
        value: размер стороны в метрах.
        parameter_name: понятное название параметра для сообщения об ошибке.
    Возвращает:
        Проверенный размер как число с плавающей точкой.
    Ошибки:
        ``GridValidationError``, если размер не является конечным положительным
        числом.
    """

    checked_value = float(value)
    if not math.isfinite(checked_value) or checked_value <= 0:
        raise GridValidationError(
            f"{parameter_name} должен быть положительным числом в метрах."
        )
    return checked_value


def choose_cell_size(
    manual_cell_size_m: float | None,
    recommended_cell_size_m: float = DEFAULT_RECOMMENDED_CELL_SIZE_M,
) -> tuple[float, float, str]:
    """Выбрать размер, который будет использован для сетки.

    Параметры:
        manual_cell_size_m: ручной размер пользователя или ``None``.
        recommended_cell_size_m: настраиваемая техническая рекомендация.
    Возвращает:
        Проверенную рекомендацию, фактически используемый размер и источник
        выбора: ``recommended`` или ``manual``.
    Ошибки:
        ``GridValidationError``, если рекомендация или ручной размер не является
        положительным конечным числом.
    """

    recommendation = _check_cell_size(
        recommended_cell_size_m,
        "Рекомендуемый размер ячейки",
    )
    if manual_cell_size_m is None:
        return recommendation, recommendation, "recommended"

    manual_size = _check_cell_size(
        manual_cell_size_m,
        "Ручной размер ячейки",
    )
    return recommendation, manual_size, "manual"


def _read_working_boundary(
    boundary_path: Path,
    boundary_layer: str,
) -> tuple[BaseGeometry, CRS]:
    """Прочитать и проверить подготовленную рабочую границу.

    Параметры:
        boundary_path: путь к ``working_boundary.gpkg``.
        boundary_layer: название слоя с рабочей границей.
    Возвращает:
        Единственную геометрию территории и её метрическую систему координат.
    Ошибки:
        ``GridValidationError``, если файл не найден, не читается, содержит не
        одну геометрию или не использует корректную метрическую систему.
    """

    if not boundary_path.exists():
        raise GridValidationError(
            f"Рабочая граница не найдена: '{boundary_path}'. "
            "Сначала выполните этап проверки границы."
        )

    # Читаем только результат предыдущего, уже проверенного этапа.
    try:
        boundary_data = gpd.read_file(
            boundary_path,
            layer=boundary_layer,
            engine="pyogrio",
        )
    except Exception as exc:
        raise GridValidationError(
            f"Не удалось прочитать рабочую границу '{boundary_path}': {exc}"
        ) from exc

    if len(boundary_data) != 1:
        raise GridValidationError(
            "Рабочая граница должна содержать ровно один объединённый объект."
        )
    if boundary_data.crs is None:
        raise GridValidationError("У рабочей границы не указана система координат.")

    geometry = boundary_data.geometry.iloc[0]
    if geometry is None or geometry.is_empty:
        raise GridValidationError("Рабочая граница содержит пустую геометрию.")
    if geometry.geom_type not in POLYGON_TYPES or not geometry.is_valid:
        raise GridValidationError(
            "Рабочая граница должна быть корректным полигоном или мультиполигоном."
        )

    working_crs = CRS.from_user_input(boundary_data.crs)
    is_metric = working_crs.is_projected and all(
        axis.unit_name.lower() in {"metre", "meter"}
        for axis in working_crs.axis_info
    )
    if not is_metric:
        raise GridValidationError(
            "Рабочая граница должна находиться в проекционной системе с метрами."
        )

    return geometry, working_crs


def _calculate_grid_origin(
    minimum_x: float,
    minimum_y: float,
    cell_size_m: float,
) -> tuple[float, float]:
    """Определить воспроизводимое начало сетки.

    Параметры:
        minimum_x: минимальная координата X границы.
        minimum_y: минимальная координата Y границы.
        cell_size_m: выбранная сторона квадратной ячейки.
    Возвращает:
        Координаты левого нижнего угла сетки, кратные размеру ячейки.
    Ошибки:
        Самостоятельно ошибок проверки не создаёт; параметры проверяются раньше.
    """

    origin_x = math.floor(minimum_x / cell_size_m) * cell_size_m
    origin_y = math.floor(minimum_y / cell_size_m) * cell_size_m
    return origin_x, origin_y


def _create_grid_records(
    territory: BaseGeometry,
    cell_size_m: float,
) -> tuple[list[dict[str, object]], float, float, int, int, int]:
    """Создать полные квадраты, которые пересекают территорию по площади.

    Параметры:
        territory: проверенная геометрия исследуемой территории.
        cell_size_m: сторона квадратной ячейки в метрах.
    Возвращает:
        Записи ячеек, координаты начала сетки, число строк и столбцов охвата,
        а также количество граничных ячеек.
    Ошибки:
        ``GridValidationError``, если из корректной территории не удалось
        получить ни одной ячейки.
    """

    minimum_x, minimum_y, maximum_x, maximum_y = territory.bounds

    # Привязка к кратным координатам делает сетку одинаковой при повторном запуске.
    origin_x, origin_y = _calculate_grid_origin(
        minimum_x,
        minimum_y,
        cell_size_m,
    )
    column_count = math.ceil((maximum_x - origin_x) / cell_size_m)
    row_count = math.ceil((maximum_y - origin_y) / cell_size_m)
    full_cell_area = cell_size_m**2

    records: list[dict[str, object]] = []
    boundary_cell_count = 0

    # Строки считаются снизу вверх, а столбцы — слева направо, начиная с единицы.
    for row_index in range(row_count):
        lower_y = origin_y + row_index * cell_size_m
        upper_y = lower_y + cell_size_m

        for column_index in range(column_count):
            left_x = origin_x + column_index * cell_size_m
            right_x = left_x + cell_size_m
            square = box(left_x, lower_y, right_x, upper_y)

            # Для доли сохраняем только площадь квадрата внутри территории.
            inside_area = square.intersection(territory).area
            if inside_area <= 0:
                continue

            inside_share = min(1.0, inside_area / full_cell_area)
            is_boundary = inside_share < 1.0 - 1e-9
            if is_boundary:
                boundary_cell_count += 1

            row_number = row_index + 1
            column_number = column_index + 1
            records.append(
                {
                    "cell_id": f"r{row_number:06d}_c{column_number:06d}",
                    "row_number": row_number,
                    "column_number": column_number,
                    "cell_size_m": cell_size_m,
                    "full_area_m2": full_cell_area,
                    "inside_area_m2": inside_area,
                    "inside_share": inside_share,
                    "is_boundary": is_boundary,
                    "geometry": square,
                }
            )

    if not records:
        raise GridValidationError(
            "Не удалось создать ни одной ячейки, пересекающей территорию."
        )

    return (
        records,
        origin_x,
        origin_y,
        row_count,
        column_count,
        boundary_cell_count,
    )


def build_grid(
    boundary_path: str | Path = Path("data/output/working_boundary.gpkg"),
    *,
    boundary_layer: str = BOUNDARY_LAYER,
    manual_cell_size_m: float | None = None,
    recommended_cell_size_m: float = DEFAULT_RECOMMENDED_CELL_SIZE_M,
    output_dir: str | Path = Path("data/output"),
) -> GridReport:
    """Построить квадратную сетку и сохранить её вместе с отчётом.

    Параметры:
        boundary_path: путь к проверенной рабочей границе.
        boundary_layer: слой рабочей границы.
        manual_cell_size_m: необязательный ручной размер ячейки в метрах.
        recommended_cell_size_m: настраиваемая рекомендация; по умолчанию 500 м.
        output_dir: папка для ``grid.gpkg`` и ``grid_report.json``.
    Возвращает:
        ``GridReport`` с размером, правилом округления, началом сетки и числом
        созданных ячеек.
    Ошибки:
        ``GridValidationError`` при неверном размере, проблеме рабочей границы,
        построения или сохранения сетки.
    """

    input_boundary = Path(boundary_path).expanduser()
    territory, working_crs = _read_working_boundary(
        input_boundary,
        boundary_layer,
    )
    recommendation, used_cell_size, size_source = choose_cell_size(
        manual_cell_size_m,
        recommended_cell_size_m,
    )

    # Строим геометрию сетки только после проверки границы и размеров.
    (
        records,
        origin_x,
        origin_y,
        row_count,
        column_count,
        boundary_cell_count,
    ) = _create_grid_records(territory, used_cell_size)

    grid_data = gpd.GeoDataFrame(records, geometry="geometry", crs=working_crs)
    territory_area_sq_km = float(territory.area / 1_000_000)

    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    grid_output = output_directory / "grid.gpkg"
    report_output = output_directory / "grid_report.json"

    # Сохраняем полные квадраты; площади пересечений находятся в их атрибутах.
    try:
        grid_data.to_file(
            grid_output,
            layer=GRID_LAYER,
            driver="GPKG",
            engine="pyogrio",
        )
    except Exception as exc:
        raise GridValidationError(
            f"Не удалось сохранить квадратную сетку '{grid_output}': {exc}"
        ) from exc

    report = GridReport(
        boundary_file=str(input_boundary.resolve()),
        boundary_layer=boundary_layer,
        working_crs=_crs_code(working_crs),
        territory_area_sq_km=round(territory_area_sq_km, 6),
        recommended_cell_size_m=recommendation,
        manual_cell_size_m=(
            None if manual_cell_size_m is None else float(manual_cell_size_m)
        ),
        used_cell_size_m=used_cell_size,
        cell_size_source=size_source,
        rounding_applied=False,
        rounding_rule="Округление не применяется: размер задаётся напрямую в метрах.",
        origin_x_m=origin_x,
        origin_y_m=origin_y,
        origin_rule=(
            "Левый нижний угол привязан к координатам, кратным размеру ячейки, "
            "в рабочей метрической системе координат."
        ),
        extent_row_count=row_count,
        extent_column_count=column_count,
        saved_cell_count=len(grid_data),
        boundary_cell_count=boundary_cell_count,
        grid_file=str(grid_output.resolve()),
        grid_layer=GRID_LAYER,
    )

    # Сохраняем настройки вместе с результатом для воспроизводимости сетки.
    try:
        report_output.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise GridValidationError(
            f"Не удалось сохранить отчёт о сетке '{report_output}': {exc}"
        ) from exc

    return report

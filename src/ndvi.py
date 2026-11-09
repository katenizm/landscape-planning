"""Обработка одного заранее подготовленного растра NDVI.

Модуль получает GeoTIFF с одним каналом NDVI, готовую квадратную сетку и
проверенную границу территории. Он проверяет растр, при необходимости создаёт
виртуальную рабочую копию в системе координат сетки и рассчитывает статистику
для расчётной части каждой ячейки.

Результат — отдельный слой ``ndvi_grid.gpkg`` и отчёт
``ndvi_report.json``. Исходный GeoTIFF и исходная сетка не изменяются. NDVI из
спектральных каналов здесь не рассчитывается.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import geopandas as gpd
import numpy as np
from pyproj import CRS
import rasterio
from rasterio.enums import MaskFlags, Resampling
from rasterio.errors import RasterioIOError, WindowError
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform
from rasterio.windows import Window, from_bounds, transform as window_transform
from shapely.geometry import box, mapping
from shapely.geometry.base import BaseGeometry


GRID_LAYER = "grid"
BOUNDARY_LAYER = "working_boundary"
OUTPUT_LAYER = "ndvi_grid"
DEFAULT_VALID_SHARE_THRESHOLD = 0.8
DEFAULT_MIN_PIXELS_PER_SIDE = 3.0


class NDVIValidationError(ValueError):
    """Ошибка, после которой обработку NDVI продолжать небезопасно."""


@dataclass(frozen=True)
class NDVIReport:
    """Показатели качества исходного растра и результатов по ячейкам."""

    ndvi_file: str
    grid_file: str
    original_crs: str
    working_crs: str
    reprojected_to_grid_crs: bool
    resampling_method: str
    original_pixel_width: float
    original_pixel_height: float
    original_pixel_units: str
    working_pixel_width_m: float
    working_pixel_height_m: float
    nodata_value: float | str | None
    has_explicit_mask: bool
    valid_share_threshold: float
    min_pixels_per_side: float
    total_cell_count: int
    insufficient_data_cell_count: int
    insufficient_resolution_cell_count: int
    cells_without_pixel_centers: int
    out_of_range_value_count: int
    observed_raw_min: float | None
    observed_raw_max: float | None
    warnings: list[str]
    output_file: str
    output_layer: str

    def to_dict(self) -> dict[str, object]:
        """Подготовить отчёт для записи в JSON.

        Параметры: используются поля текущего объекта ``NDVIReport``.
        Возвращает: словарь с проверками растра и итогами по ячейкам.
        Ошибки: самостоятельно ошибок не создаёт.
        """

        return asdict(self)


def _crs_code(crs: CRS) -> str:
    """Получить короткое обозначение системы координат.

    Параметры:
        crs: система координат растра или сетки.
    Возвращает:
        Код вида ``EPSG:32648`` или полное описание.
    Ошибки:
        Самостоятельно ошибок не создаёт.
    """

    authority = crs.to_authority()
    if authority is not None:
        return f"{authority[0]}:{authority[1]}"
    return crs.to_string()


def _check_threshold(value: float, name: str, maximum: float | None = None) -> float:
    """Проверить одну числовую техническую настройку.

    Параметры:
        value: проверяемое число.
        name: русское название для сообщения об ошибке.
        maximum: необязательная верхняя граница.
    Возвращает:
        Проверенное число с плавающей точкой.
    Ошибки:
        ``NDVIValidationError`` при неположительном или слишком большом числе.
    """

    checked_value = float(value)
    if not math.isfinite(checked_value) or checked_value <= 0:
        raise NDVIValidationError(f"{name} должен быть положительным числом.")
    if maximum is not None and checked_value > maximum:
        raise NDVIValidationError(f"{name} не должен превышать {maximum}.")
    return checked_value


def _read_cells_and_boundary(
    grid_path: Path,
    boundary_path: Path,
) -> tuple[gpd.GeoDataFrame, BaseGeometry, CRS]:
    """Прочитать независимую сетку и рабочую границу.

    Параметры:
        grid_path: путь к ``grid.gpkg``.
        boundary_path: путь к ``working_boundary.gpkg``.
    Возвращает:
        Копию сетки, геометрию территории и систему координат сетки.
    Ошибки:
        ``NDVIValidationError``, если файлы отсутствуют, не читаются или имеют
        неверную структуру.
    """

    if not grid_path.exists():
        raise NDVIValidationError(
            f"Сетка не найдена: '{grid_path}'. Сначала постройте сетку."
        )
    if not boundary_path.exists():
        raise NDVIValidationError(
            f"Рабочая граница не найдена: '{boundary_path}'."
        )

    # Читаем результаты этапов границы и сетки без изменения их файлов.
    try:
        grid_data = gpd.read_file(grid_path, layer=GRID_LAYER, engine="pyogrio")
        boundary_data = gpd.read_file(
            boundary_path,
            layer=BOUNDARY_LAYER,
            engine="pyogrio",
        )
    except Exception as exc:
        raise NDVIValidationError(
            f"Не удалось прочитать сетку или рабочую границу: {exc}"
        ) from exc

    required_grid_fields = {
        "cell_id",
        "cell_size_m",
        "inside_area_m2",
    }
    missing_fields = sorted(required_grid_fields - set(grid_data.columns))
    if grid_data.empty or missing_fields:
        details = ", ".join(missing_fields) or "слой пуст"
        raise NDVIValidationError(
            f"Рабочая сетка не прошла проверку структуры: {details}."
        )
    if grid_data.crs is None:
        raise NDVIValidationError("У рабочей сетки нет системы координат.")
    if len(boundary_data) != 1 or boundary_data.crs is None:
        raise NDVIValidationError(
            "Рабочая граница должна содержать один объект и систему координат."
        )

    grid_crs = CRS.from_user_input(grid_data.crs)
    boundary_in_grid_crs = boundary_data.to_crs(grid_crs)
    territory = boundary_in_grid_crs.geometry.iloc[0]
    if territory is None or territory.is_empty or not territory.is_valid:
        raise NDVIValidationError("Рабочая граница содержит неверную геометрию.")

    return grid_data.copy(deep=True), territory, grid_crs


def _validate_raster_source(source) -> tuple[CRS, bool]:
    """Проверить основные свойства открытого GeoTIFF.

    Параметры:
        source: открытый Rasterio-набор данных.
    Возвращает:
        Систему координат и признак явной маски отсутствующих данных.
    Ошибки:
        ``NDVIValidationError`` при нескольких каналах, отсутствии привязки,
        системы координат, NoData, числового типа или корректного пикселя.
    """

    if source.count != 1:
        raise NDVIValidationError(
            "GeoTIFF NDVI должен содержать ровно один основной канал."
        )
    if source.crs is None:
        raise NDVIValidationError("У GeoTIFF NDVI не указана система координат.")
    if source.transform == Affine.identity():
        raise NDVIValidationError("У GeoTIFF NDVI отсутствует геопривязка.")
    if source.width <= 0 or source.height <= 0:
        raise NDVIValidationError("GeoTIFF NDVI имеет нулевой размер.")
    if not np.issubdtype(np.dtype(source.dtypes[0]), np.number) or np.issubdtype(
        np.dtype(source.dtypes[0]),
        np.complexfloating,
    ):
        raise NDVIValidationError("Канал NDVI должен содержать действительные числа.")

    transform = source.transform
    if transform.a <= 0 or transform.e >= 0:
        raise NDVIValidationError("Размер пикселя GeoTIFF указан некорректно.")
    if not math.isclose(transform.b, 0.0) or not math.isclose(transform.d, 0.0):
        raise NDVIValidationError(
            "GeoTIFF имеет поворот или скос, который ver1 не обрабатывает."
        )

    mask_flags = source.mask_flag_enums[0]
    has_explicit_mask = any(flag != MaskFlags.all_valid for flag in mask_flags)
    if source.nodata is None and not has_explicit_mask:
        raise NDVIValidationError(
            "В GeoTIFF не задано значение NoData и нет маски отсутствующих данных."
        )

    return CRS.from_user_input(source.crs), has_explicit_mask


def _integer_window_for_geometry(
    geometry: BaseGeometry,
    raster_transform: Affine,
) -> Window:
    """Создать целочисленное окно растра вокруг геометрии.

    Параметры:
        geometry: расчётная часть ячейки.
        raster_transform: привязка рабочего растра.
    Возвращает:
        Окно, включающее все возможные центры пикселей внутри геометрии.
    Ошибки:
        Самостоятельно ошибок не создаёт.
    """

    floating_window = from_bounds(*geometry.bounds, transform=raster_transform)
    column_start = math.floor(floating_window.col_off + 1e-9)
    row_start = math.floor(floating_window.row_off + 1e-9)
    column_stop = math.ceil(
        floating_window.col_off + floating_window.width - 1e-9
    )
    row_stop = math.ceil(floating_window.row_off + floating_window.height - 1e-9)
    return Window(
        column_start,
        row_start,
        max(0, column_stop - column_start),
        max(0, row_stop - row_start),
    )


def _calculate_cell_statistics(
    dataset,
    calculation_geometry: BaseGeometry,
    valid_share_threshold: float,
    minimum_pixels_per_side: float,
    cell_size_m: float,
) -> dict[str, object]:
    """Рассчитать показатели NDVI одной расчётной части ячейки.

    Параметры:
        dataset: исходный или виртуально преобразованный растр в системе сетки.
        calculation_geometry: часть квадратной ячейки внутри территории.
        valid_share_threshold: порог доли действительных пикселей.
        minimum_pixels_per_side: рекомендация разрешения растра.
        cell_size_m: полная сторона квадратной ячейки.
    Возвращает:
        Статистику, долю покрытия и две независимые проверки качества.
    Ошибки:
        Самостоятельно ошибок не создаёт; растр и настройки проверены раньше.
    """

    full_window = _integer_window_for_geometry(
        calculation_geometry,
        dataset.transform,
    )
    if full_window.width == 0 or full_window.height == 0:
        expected_pixel_count = 0
    else:
        full_window_shape = (int(full_window.height), int(full_window.width))
        full_geometry_mask = geometry_mask(
            [mapping(calculation_geometry)],
            out_shape=full_window_shape,
            transform=window_transform(full_window, dataset.transform),
            invert=True,
            all_touched=False,
        )
        expected_pixel_count = int(full_geometry_mask.sum())

    raw_values = np.array([], dtype=float)
    raster_window = Window(0, 0, dataset.width, dataset.height)
    try:
        clipped_window = full_window.intersection(raster_window)
    except WindowError:
        clipped_window = None

    if clipped_window is not None and clipped_window.width and clipped_window.height:
        clipped_shape = (int(clipped_window.height), int(clipped_window.width))
        inside_clipped_geometry = geometry_mask(
            [mapping(calculation_geometry)],
            out_shape=clipped_shape,
            transform=window_transform(clipped_window, dataset.transform),
            invert=True,
            all_touched=False,
        )
        raster_values = dataset.read(1, window=clipped_window, masked=True)
        raster_mask = np.ma.getmaskarray(raster_values)
        selected = inside_clipped_geometry & ~raster_mask
        raw_values = np.asarray(raster_values.data[selected], dtype=float)

    finite_values = np.isfinite(raw_values)
    in_range = finite_values & (raw_values >= -1.0) & (raw_values <= 1.0)
    valid_values = raw_values[in_range]
    out_of_range_count = int((~in_range).sum())
    valid_pixel_count = int(valid_values.size)
    valid_pixel_share = (
        0.0
        if expected_pixel_count == 0
        else valid_pixel_count / expected_pixel_count
    )

    pixel_width = abs(dataset.transform.a)
    pixel_height = abs(dataset.transform.e)
    pixels_per_side_x = cell_size_m / pixel_width
    pixels_per_side_y = cell_size_m / pixel_height
    resolution_ok = (
        pixels_per_side_x >= minimum_pixels_per_side
        and pixels_per_side_y >= minimum_pixels_per_side
    )

    if valid_pixel_count:
        ndvi_mean = float(valid_values.mean())
        ndvi_minimum = float(valid_values.min())
        ndvi_maximum = float(valid_values.max())
    else:
        ndvi_mean = None
        ndvi_minimum = None
        ndvi_maximum = None

    sufficient_data = valid_pixel_share >= valid_share_threshold
    return {
        "ndvi_mean": ndvi_mean,
        "ndvi_min": ndvi_minimum,
        "ndvi_max": ndvi_maximum,
        "ndvi_total_count": expected_pixel_count,
        "ndvi_valid_count": valid_pixel_count,
        "ndvi_valid_share": min(1.0, valid_pixel_share),
        "insufficient_ndvi_data": not sufficient_data,
        "ndvi_out_of_range_count": out_of_range_count,
        "ndvi_pixels_per_side_x": pixels_per_side_x,
        "ndvi_pixels_per_side_y": pixels_per_side_y,
        "ndvi_resolution_ok": resolution_ok,
        "raw_min": (
            None if not finite_values.any() else float(raw_values[finite_values].min())
        ),
        "raw_max": (
            None if not finite_values.any() else float(raw_values[finite_values].max())
        ),
    }


def _nodata_for_report(nodata_value) -> float | str | None:
    """Подготовить значение NoData для корректного JSON.

    Параметры:
        nodata_value: значение NoData из метаданных GeoTIFF.
    Возвращает:
        Число, строку ``NaN`` или ``None`` при использовании только маски.
    Ошибки:
        Самостоятельно ошибок не создаёт.
    """

    if nodata_value is None:
        return None
    if isinstance(nodata_value, float) and math.isnan(nodata_value):
        return "NaN"
    return float(nodata_value)


def process_ndvi(
    ndvi_path: str | Path,
    *,
    grid_path: str | Path = Path("data/output/grid.gpkg"),
    boundary_path: str | Path = Path("data/output/working_boundary.gpkg"),
    valid_share_threshold: float = DEFAULT_VALID_SHARE_THRESHOLD,
    minimum_pixels_per_side: float = DEFAULT_MIN_PIXELS_PER_SIDE,
    output_dir: str | Path = Path("data/output"),
) -> NDVIReport:
    """Проверить GeoTIFF и добавить показатели NDVI к копии сетки.

    Параметры:
        ndvi_path: путь к одному подготовленному одноканальному GeoTIFF.
        grid_path: путь к независимому ``grid.gpkg``.
        boundary_path: путь к проверенной рабочей границе.
        valid_share_threshold: настраиваемый порог, по умолчанию 0.8.
        minimum_pixels_per_side: отдельная рекомендация разрешения, по умолчанию 3.
        output_dir: папка для NDVI-сетки и отчёта.
    Возвращает:
        ``NDVIReport`` с проверками растра и сводными показателями ячеек.
    Ошибки:
        ``NDVIValidationError`` при неверном GeoTIFF, отсутствии пересечения,
        ошибке преобразования, расчёта или сохранения.
    """

    input_raster = Path(ndvi_path).expanduser()
    if not input_raster.exists() or not input_raster.is_file():
        raise NDVIValidationError(f"GeoTIFF NDVI не найден: '{input_raster}'.")
    if input_raster.suffix.lower() not in {".tif", ".tiff"}:
        raise NDVIValidationError("Подготовленный NDVI должен быть файлом GeoTIFF.")

    coverage_threshold = _check_threshold(
        valid_share_threshold,
        "Порог действительных пикселей",
        maximum=1.0,
    )
    resolution_threshold = _check_threshold(
        minimum_pixels_per_side,
        "Минимальное число пикселей по стороне",
    )
    grid_data, territory, grid_crs = _read_cells_and_boundary(
        Path(grid_path).expanduser(),
        Path(boundary_path).expanduser(),
    )

    try:
        source_context = rasterio.open(input_raster)
    except RasterioIOError as exc:
        raise NDVIValidationError(
            f"Не удалось открыть GeoTIFF NDVI '{input_raster}': {exc}"
        ) from exc

    with ExitStack() as context_stack:
        source = context_stack.enter_context(source_context)
        original_crs, has_explicit_mask = _validate_raster_source(source)
        original_transform = source.transform
        original_pixel_units = (
            original_crs.axis_info[0].unit_name if original_crs.axis_info else "неизвестно"
        )

        if original_crs == grid_crs:
            working_raster = source
            reprojected = False
        else:
            # Виртуальная копия меняет только рабочее представление в памяти.
            destination_transform, destination_width, destination_height = (
                calculate_default_transform(
                    source.crs,
                    grid_crs,
                    source.width,
                    source.height,
                    *source.bounds,
                )
            )
            working_raster = context_stack.enter_context(
                WarpedVRT(
                    source,
                    crs=grid_crs,
                    transform=destination_transform,
                    width=destination_width,
                    height=destination_height,
                    resampling=Resampling.nearest,
                    nodata=source.nodata,
                )
            )
            reprojected = True

        # Пересечение проверяется уже в общей системе координат сетки.
        raster_footprint = box(*working_raster.bounds)
        if raster_footprint.intersection(territory).area <= 0:
            raise NDVIValidationError(
                "GeoTIFF NDVI не пересекает исследуемую территорию."
            )

        cell_results: list[dict[str, object]] = []
        for _, cell in grid_data.iterrows():
            calculation_geometry = cell.geometry.intersection(territory)
            cell_results.append(
                _calculate_cell_statistics(
                    working_raster,
                    calculation_geometry,
                    coverage_threshold,
                    resolution_threshold,
                    float(cell["cell_size_m"]),
                )
            )

        result_grid = grid_data.copy(deep=True)
        output_fields = [
            "ndvi_mean",
            "ndvi_min",
            "ndvi_max",
            "ndvi_total_count",
            "ndvi_valid_count",
            "ndvi_valid_share",
            "insufficient_ndvi_data",
            "ndvi_out_of_range_count",
            "ndvi_pixels_per_side_x",
            "ndvi_pixels_per_side_y",
            "ndvi_resolution_ok",
        ]
        for field_name in output_fields:
            result_grid[field_name] = [result[field_name] for result in cell_results]

        raw_minimums = [
            result["raw_min"] for result in cell_results if result["raw_min"] is not None
        ]
        raw_maximums = [
            result["raw_max"] for result in cell_results if result["raw_max"] is not None
        ]
        out_of_range_count = sum(
            int(result["ndvi_out_of_range_count"]) for result in cell_results
        )
        insufficient_data_count = sum(
            bool(result["insufficient_ndvi_data"]) for result in cell_results
        )
        insufficient_resolution_count = sum(
            not bool(result["ndvi_resolution_ok"]) for result in cell_results
        )
        cells_without_centers = sum(
            int(result["ndvi_total_count"]) == 0 for result in cell_results
        )

        warnings: list[str] = []
        if reprojected:
            warnings.append(
                "Создана виртуальная рабочая копия растра в системе сетки "
                "методом ближайшего соседа. Исходный GeoTIFF не изменён."
            )
        if out_of_range_count:
            warnings.append(
                "Значения NDVI вне диапазона [-1; 1] исключены из статистики: "
                f"{out_of_range_count}."
            )
        if insufficient_data_count:
            warnings.append(
                "Ячейки ниже порога действительных пикселей: "
                f"{insufficient_data_count}."
            )
        if insufficient_resolution_count:
            warnings.append(
                "Ячейки, для которых разрешение меньше рекомендации: "
                f"{insufficient_resolution_count}."
            )

        output_directory = Path(output_dir)
        output_directory.mkdir(parents=True, exist_ok=True)
        grid_output = output_directory / "ndvi_grid.gpkg"
        report_output = output_directory / "ndvi_report.json"

        # Сохраняем отдельную копию сетки с показателями NDVI.
        try:
            result_grid.to_file(
                grid_output,
                layer=OUTPUT_LAYER,
                driver="GPKG",
                engine="pyogrio",
            )
        except Exception as exc:
            raise NDVIValidationError(
                f"Не удалось сохранить NDVI-сетку '{grid_output}': {exc}"
            ) from exc

        report = NDVIReport(
            ndvi_file=str(input_raster.resolve()),
            grid_file=str(Path(grid_path).resolve()),
            original_crs=_crs_code(original_crs),
            working_crs=_crs_code(grid_crs),
            reprojected_to_grid_crs=reprojected,
            resampling_method="nearest" if reprojected else "not_applied",
            original_pixel_width=abs(original_transform.a),
            original_pixel_height=abs(original_transform.e),
            original_pixel_units=original_pixel_units,
            working_pixel_width_m=abs(working_raster.transform.a),
            working_pixel_height_m=abs(working_raster.transform.e),
            nodata_value=_nodata_for_report(source.nodata),
            has_explicit_mask=has_explicit_mask,
            valid_share_threshold=coverage_threshold,
            min_pixels_per_side=resolution_threshold,
            total_cell_count=len(result_grid),
            insufficient_data_cell_count=insufficient_data_count,
            insufficient_resolution_cell_count=insufficient_resolution_count,
            cells_without_pixel_centers=cells_without_centers,
            out_of_range_value_count=out_of_range_count,
            observed_raw_min=(min(raw_minimums) if raw_minimums else None),
            observed_raw_max=(max(raw_maximums) if raw_maximums else None),
            warnings=warnings,
            output_file=str(grid_output.resolve()),
            output_layer=OUTPUT_LAYER,
        )

        # Отчёт хранит проверки покрытия и разрешения раздельно.
        report_output.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return report

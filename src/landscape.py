"""Подготовка четырёх показателей ландшафтной чувствительности.

Модуль получает нормативную сетку, рабочую границу, цифровую модель рельефа,
гидрографию, классифицированный растр покрова и полигоны существующих зданий.
Он работает только с копиями данных и рассчитывает показатели для нормативно
допустимых частей сетки; исходные файлы никогда не изменяются.

Результат — ``landscape_indicators.gpkg``, таблица
``landscape_indicators.csv`` и ``landscape_report.json``. Эти показатели затем
передаются в ``src.scenarios`` для нормализации, взвешивания и назначения
рекомендуемых режимов.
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
from rasterio.enums import Resampling
from rasterio.errors import WindowError
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window, from_bounds, transform as window_transform
from shapely import make_valid, union_all
from shapely.geometry.base import BaseGeometry


NORMATIVE_LAYER = "normative_grid"
BOUNDARY_LAYER = "working_boundary"
OUTPUT_LAYER = "landscape_indicators"
VECTOR_SUFFIXES = {".gpkg", ".geojson", ".json"}
HYDRO_GEOMETRY_TYPES = {"LineString", "MultiLineString", "Polygon", "MultiPolygon"}
BUILDING_GEOMETRY_TYPES = {"Polygon", "MultiPolygon"}


class LandscapeValidationError(ValueError):
    """Ошибка, после которой подготовку показателей продолжать небезопасно."""


@dataclass(frozen=True)
class LandscapeReport:
    """Сводка исходных слоёв, правил и рассчитанных показателей."""

    normative_grid_file: str
    boundary_file: str
    dem_file: str
    hydrography_file: str
    natural_cover_file: str
    buildings_file: str
    working_crs: str
    natural_class_values: list[int]
    slope_rule: str
    distance_rule: str
    natural_cover_rule: str
    dem_resampling: str
    natural_cover_resampling: str
    total_cell_count: int
    normatively_permitted_cell_count: int
    calculated_cell_count: int
    cells_with_incomplete_landscape_data: int
    warnings: list[str]
    output_file: str
    csv_file: str
    report_file: str

    def to_dict(self) -> dict[str, object]:
        """Преобразовать отчёт в словарь для JSON.

        Параметры: используются поля текущего объекта ``LandscapeReport``.
        Возвращает: словарь со сводными результатами.
        Ошибки: самостоятельно ошибок не создаёт.
        """

        return asdict(self)


def _crs_code(crs: CRS) -> str:
    """Получить короткое обозначение системы координат.

    Параметры:
        crs: система координат сетки.
    Возвращает:
        Код вида ``EPSG:32648`` или текстовое описание.
    Ошибки: самостоятельно ошибок не создаёт.
    """

    authority = crs.to_authority()
    if authority is not None:
        return f"{authority[0]}:{authority[1]}"
    return crs.to_string()


def _read_grid_and_boundary(
    normative_grid_path: Path,
    boundary_path: Path,
) -> tuple[gpd.GeoDataFrame, BaseGeometry, CRS]:
    """Прочитать нормативную сетку и рабочую границу.

    Параметры:
        normative_grid_path: путь к готовой нормативной сетке.
        boundary_path: путь к проверенной рабочей границе.
    Возвращает:
        Копию сетки, геометрию территории и метрическую систему координат.
    Ошибки:
        ``LandscapeValidationError`` при отсутствии файлов, полей, системы
        координат или корректной геометрии.
    """

    if not normative_grid_path.is_file():
        raise LandscapeValidationError(
            f"Нормативная сетка не найдена: '{normative_grid_path}'."
        )
    if not boundary_path.is_file():
        raise LandscapeValidationError(
            f"Рабочая граница не найдена: '{boundary_path}'."
        )
    try:
        grid = gpd.read_file(
            normative_grid_path,
            layer=NORMATIVE_LAYER,
            engine="pyogrio",
        )
        boundary = gpd.read_file(
            boundary_path,
            layer=BOUNDARY_LAYER,
            engine="pyogrio",
        )
    except Exception as exc:
        raise LandscapeValidationError(
            f"Не удалось прочитать нормативную сетку или границу: {exc}"
        ) from exc

    required = {
        "cell_id",
        "norm_status",
        "prohibited_share",
        "unclassified_share",
        "not_assessed_share",
    }
    missing = sorted(required - set(grid.columns))
    if grid.empty or missing:
        details = ", ".join(missing) or "слой пуст"
        raise LandscapeValidationError(
            f"Нормативная сетка не прошла проверку структуры: {details}."
        )
    if grid.crs is None:
        raise LandscapeValidationError("У нормативной сетки нет системы координат.")
    if len(boundary) != 1 or boundary.crs is None:
        raise LandscapeValidationError(
            "Рабочая граница должна содержать один объект и систему координат."
        )

    grid_crs = CRS.from_user_input(grid.crs)
    if not grid_crs.is_projected or not all(
        axis.unit_name.lower() in {"metre", "meter"} for axis in grid_crs.axis_info
    ):
        raise LandscapeValidationError(
            "Показатели расстояния и крутизны нужно рассчитывать в метрической системе координат."
        )
    territory = boundary.to_crs(grid_crs).geometry.iloc[0]
    if territory is None or territory.is_empty or not territory.is_valid:
        raise LandscapeValidationError("Рабочая граница содержит неверную геометрию.")
    return grid.copy(deep=True), territory, grid_crs


def _choose_vector_layer(path: Path, requested_layer: str | None, label: str) -> str | None:
    """Выбрать слой GeoPackage или проверить GeoJSON.

    Параметры:
        path: путь к векторному файлу.
        requested_layer: название слоя или ``None``.
        label: русское название данных для сообщения.
    Возвращает:
        Название слоя GeoPackage либо ``None`` для GeoJSON.
    Ошибки:
        ``LandscapeValidationError`` при неподдерживаемом формате или
        неоднозначном выборе слоя.
    """

    if not path.is_file():
        raise LandscapeValidationError(f"Файл '{label}' не найден: '{path}'.")
    if path.suffix.lower() not in VECTOR_SUFFIXES:
        raise LandscapeValidationError(
            f"Для '{label}' используйте GeoPackage или GeoJSON."
        )
    if path.suffix.lower() != ".gpkg":
        if requested_layer is not None:
            raise LandscapeValidationError(
                f"Название слоя для '{label}' можно задавать только у GeoPackage."
            )
        return None
    try:
        layer_names = gpd.list_layers(path)["name"].astype(str).tolist()
    except Exception as exc:
        raise LandscapeValidationError(
            f"Не удалось открыть GeoPackage '{label}': {exc}"
        ) from exc
    if requested_layer is not None:
        if requested_layer not in layer_names:
            raise LandscapeValidationError(
                f"Слой '{requested_layer}' не найден в '{label}'. Доступны: "
                + ", ".join(layer_names)
            )
        return requested_layer
    if len(layer_names) != 1:
        raise LandscapeValidationError(
            f"В '{label}' несколько слоёв. Укажите нужный явно: "
            + ", ".join(layer_names)
        )
    return layer_names[0]


def _read_vector_union(
    path: Path,
    requested_layer: str | None,
    grid_crs: CRS,
    allowed_types: set[str],
    label: str,
) -> BaseGeometry:
    """Проверить векторный слой и объединить геометрии рабочей копии.

    Параметры:
        path: путь к GeoPackage или GeoJSON.
        requested_layer: слой GeoPackage или ``None``.
        grid_crs: рабочая система сетки.
        allowed_types: допустимые типы геометрии.
        label: русское название слоя.
    Возвращает:
        Объединённую геометрию в системе сетки.
    Ошибки:
        ``LandscapeValidationError`` при пустом слое, отсутствии CRS,
        неподходящей или неисправимой геометрии.
    """

    selected_layer = _choose_vector_layer(path, requested_layer, label)
    try:
        data = gpd.read_file(path, layer=selected_layer, engine="pyogrio")
    except Exception as exc:
        raise LandscapeValidationError(f"Не удалось прочитать '{label}': {exc}") from exc
    if data.empty or data.crs is None:
        raise LandscapeValidationError(
            f"Слой '{label}' пуст или не содержит систему координат."
        )
    if data.geometry.isna().any() or data.geometry.is_empty.any():
        raise LandscapeValidationError(f"В слое '{label}' есть пустые геометрии.")

    repaired: list[BaseGeometry] = []
    for geometry in data.geometry:
        working_geometry = geometry if geometry.is_valid else make_valid(geometry)
        if (
            working_geometry.is_empty
            or working_geometry.geom_type not in allowed_types
        ):
            raise LandscapeValidationError(
                f"Слой '{label}' содержит неподдерживаемую или неисправимую геометрию."
            )
        repaired.append(working_geometry)
    working = data.copy(deep=True).set_geometry(repaired).to_crs(grid_crs)
    return union_all(list(working.geometry))


def _open_working_raster(
    stack: ExitStack,
    path: Path,
    grid_crs: CRS,
    resampling: Resampling,
    label: str,
):
    """Открыть одноканальный растр как рабочую копию в системе сетки.

    Параметры:
        stack: менеджер, закрывающий исходный и виртуальный растр.
        path: путь к GeoTIFF.
        grid_crs: система координат сетки.
        resampling: метод преобразования пикселей.
        label: русское название растра.
    Возвращает:
        Исходный набор либо виртуальную перепроецированную копию.
    Ошибки:
        ``LandscapeValidationError`` при отсутствии файла, CRS, привязки,
        числового одноканального содержимого или корректного размера пикселя.
    """

    if not path.is_file() or path.suffix.lower() not in {".tif", ".tiff"}:
        raise LandscapeValidationError(
            f"Для '{label}' нужен существующий GeoTIFF: '{path}'."
        )
    try:
        source = stack.enter_context(rasterio.open(path))
    except Exception as exc:
        raise LandscapeValidationError(f"Не удалось открыть '{label}': {exc}") from exc
    if source.count != 1 or source.crs is None:
        raise LandscapeValidationError(
            f"Растр '{label}' должен иметь один канал и систему координат."
        )
    if source.transform == Affine.identity() or source.width <= 0 or source.height <= 0:
        raise LandscapeValidationError(f"У растра '{label}' нет корректной привязки.")
    if not np.issubdtype(np.dtype(source.dtypes[0]), np.number):
        raise LandscapeValidationError(f"Растр '{label}' должен быть числовым.")
    if source.transform.a <= 0 or source.transform.e >= 0:
        raise LandscapeValidationError(f"У растра '{label}' неверный размер пикселя.")

    source_crs = CRS.from_user_input(source.crs)
    if source_crs == grid_crs:
        return source
    return stack.enter_context(
        WarpedVRT(
            source,
            crs=grid_crs.to_wkt(),
            resampling=resampling,
        )
    )


def _values_inside_geometry(
    values: np.ndarray,
    valid_mask: np.ndarray,
    transform: Affine,
    geometry: BaseGeometry,
) -> tuple[np.ndarray, int]:
    """Выбрать значения пикселей, центры которых находятся внутри геометрии.

    Параметры:
        values: полный двумерный массив растра.
        valid_mask: маска действительных значений.
        transform: привязка массива.
        geometry: расчётная часть ячейки.
    Возвращает:
        Действительные значения и общее число центров пикселей внутри.
    Ошибки: самостоятельно ошибок не создаёт.
    """

    floating_window = from_bounds(*geometry.bounds, transform=transform)
    column_start = math.floor(floating_window.col_off + 1e-9)
    row_start = math.floor(floating_window.row_off + 1e-9)
    column_stop = math.ceil(
        floating_window.col_off + floating_window.width - 1e-9
    )
    row_stop = math.ceil(floating_window.row_off + floating_window.height - 1e-9)
    full_window = Window(
        column_start,
        row_start,
        max(0, column_stop - column_start),
        max(0, row_stop - row_start),
    )
    if full_window.width == 0 or full_window.height == 0:
        return np.array([], dtype=float), 0
    full_inside = geometry_mask(
        [geometry.__geo_interface__],
        out_shape=(int(full_window.height), int(full_window.width)),
        transform=window_transform(full_window, transform),
        invert=True,
        all_touched=False,
    )
    total_count = int(full_inside.sum())

    raster_window = Window(0, 0, values.shape[1], values.shape[0])
    try:
        clipped_window = full_window.intersection(raster_window)
    except WindowError:
        return np.array([], dtype=float), total_count
    if clipped_window.width == 0 or clipped_window.height == 0:
        return np.array([], dtype=float), total_count

    clipped_row_start = int(clipped_window.row_off)
    clipped_row_stop = clipped_row_start + int(clipped_window.height)
    clipped_column_start = int(clipped_window.col_off)
    clipped_column_stop = clipped_column_start + int(clipped_window.width)
    window_values = values[
        clipped_row_start:clipped_row_stop,
        clipped_column_start:clipped_column_stop,
    ]
    window_valid = valid_mask[
        clipped_row_start:clipped_row_stop,
        clipped_column_start:clipped_column_stop,
    ]
    clipped_inside = geometry_mask(
        [geometry.__geo_interface__],
        out_shape=window_values.shape,
        transform=window_transform(clipped_window, transform),
        invert=True,
        all_touched=False,
    )
    return (
        np.asarray(window_values[clipped_inside & window_valid], dtype=float),
        total_count,
    )


def _slope_array(dem_dataset) -> tuple[np.ndarray, np.ndarray]:
    """Рассчитать крутизну в градусах по рабочей цифровой модели рельефа.

    Параметры:
        dem_dataset: DEM в метрической системе сетки.
    Возвращает:
        Массив крутизны и маску действительных пикселей.
    Ошибки:
        ``LandscapeValidationError``, если разрешение неметрическое или данных
        недостаточно для вычисления градиента.
    """

    dem = dem_dataset.read(1, masked=True).astype("float64")
    if dem.shape[0] < 2 or dem.shape[1] < 2:
        raise LandscapeValidationError(
            "Цифровая модель рельефа должна содержать хотя бы 2 × 2 пикселя."
        )
    elevation = np.asarray(dem.filled(np.nan), dtype=float)
    pixel_width = abs(dem_dataset.transform.a)
    pixel_height = abs(dem_dataset.transform.e)
    gradient_y, gradient_x = np.gradient(elevation, pixel_height, pixel_width)
    slope = np.degrees(np.arctan(np.hypot(gradient_x, gradient_y)))
    valid = np.isfinite(slope) & ~np.ma.getmaskarray(dem)
    return slope, valid


def _permitted(row) -> bool:
    """Проверить нормативный допуск одной ячейки.

    Параметры:
        row: строка нормативной сетки.
    Возвращает:
        ``True`` для ячейки без известных ограничений либо для полностью
        проверенной allowed/conditional ячейки.
    Ошибки: самостоятельно ошибок не создаёт.
    """

    tolerance = 1e-9
    return (
        str(row["norm_status"])
        in {"allowed", "conditional", "no_known_restrictions"}
        and float(row["prohibited_share"]) <= tolerance
        and float(row["unclassified_share"]) <= tolerance
        and float(row["not_assessed_share"]) <= tolerance
    )


def prepare_landscape_indicators(
    normative_grid_path: str | Path,
    boundary_path: str | Path,
    dem_path: str | Path,
    hydrography_path: str | Path,
    natural_cover_path: str | Path,
    buildings_path: str | Path,
    *,
    natural_class_values: set[int] | list[int] | tuple[int, ...],
    hydrography_layer: str | None = None,
    buildings_layer: str | None = None,
    output_dir: str | Path = Path("data/output"),
) -> LandscapeReport:
    """Рассчитать четыре показателя для нормативно допустимых ячеек.

    Параметры:
        normative_grid_path: готовая нормативная сетка.
        boundary_path: проверенная рабочая граница.
        dem_path: одноканальная цифровая модель рельефа в метрах.
        hydrography_path: линии или полигоны гидрографической сети.
        natural_cover_path: классифицированный одноканальный GeoTIFF.
        buildings_path: полигоны существующих зданий.
        natural_class_values: значения классов природного и полуприродного покрова.
        hydrography_layer: слой гидрографии GeoPackage или ``None``.
        buildings_layer: слой зданий GeoPackage или ``None``.
        output_dir: папка результатов.
    Возвращает:
        ``LandscapeReport`` с правилами, качеством и путями результатов.
    Ошибки:
        ``LandscapeValidationError`` при ошибках входных данных или сохранения.
    """

    natural_classes = sorted({int(value) for value in natural_class_values})
    if not natural_classes:
        raise LandscapeValidationError(
            "Нужно явно указать хотя бы один класс природного покрова."
        )

    normative_path = Path(normative_grid_path).expanduser()
    working_boundary_path = Path(boundary_path).expanduser()
    dem_file = Path(dem_path).expanduser()
    hydro_file = Path(hydrography_path).expanduser()
    cover_file = Path(natural_cover_path).expanduser()
    buildings_file = Path(buildings_path).expanduser()

    grid, territory, grid_crs = _read_grid_and_boundary(
        normative_path,
        working_boundary_path,
    )
    # Векторные слои исправляются и преобразуются только в оперативной памяти.
    hydrography = _read_vector_union(
        hydro_file,
        hydrography_layer,
        grid_crs,
        HYDRO_GEOMETRY_TYPES,
        "гидрография",
    )
    buildings = _read_vector_union(
        buildings_file,
        buildings_layer,
        grid_crs,
        BUILDING_GEOMETRY_TYPES,
        "существующая застройка",
    )

    with ExitStack() as stack:
        # DEM преобразуется билинейно, а дискретные классы — ближайшим соседом.
        dem_dataset = _open_working_raster(
            stack,
            dem_file,
            grid_crs,
            Resampling.bilinear,
            "цифровая модель рельефа",
        )
        cover_dataset = _open_working_raster(
            stack,
            cover_file,
            grid_crs,
            Resampling.nearest,
            "классифицированный природный покров",
        )
        slope_values, slope_valid = _slope_array(dem_dataset)
        cover_masked = cover_dataset.read(1, masked=True)
        cover_values = np.asarray(cover_masked.data)
        cover_valid = ~np.ma.getmaskarray(cover_masked) & np.isfinite(cover_values)

        records: list[dict[str, object]] = []
        permitted_count = 0
        complete_count = 0
        for _, cell in grid.iterrows():
            record: dict[str, object] = {"cell_id": str(cell["cell_id"])}
            if not _permitted(cell):
                record.update(
                    {
                        "slope_degrees": None,
                        "hydro_distance_m": None,
                        "natural_cover_share": None,
                        "development_distance_m": None,
                        "slope_valid_share": None,
                        "natural_cover_valid_share": None,
                        "landscape_input_status": "not_normatively_permitted",
                    }
                )
                records.append(record)
                continue

            permitted_count += 1
            calculation_geometry = cell.geometry.intersection(territory)
            slope_cell_values, slope_total = _values_inside_geometry(
                slope_values,
                slope_valid,
                dem_dataset.transform,
                calculation_geometry,
            )
            cover_cell_values, cover_total = _values_inside_geometry(
                cover_values,
                cover_valid,
                cover_dataset.transform,
                calculation_geometry,
            )
            slope_share = (
                0.0 if slope_total == 0 else len(slope_cell_values) / slope_total
            )
            cover_share_valid = (
                0.0 if cover_total == 0 else len(cover_cell_values) / cover_total
            )
            natural_share = (
                None
                if len(cover_cell_values) == 0
                else float(np.isin(cover_cell_values, natural_classes).mean())
            )
            slope_mean = (
                None if len(slope_cell_values) == 0 else float(slope_cell_values.mean())
            )
            complete = slope_mean is not None and natural_share is not None
            if complete:
                complete_count += 1
            record.update(
                {
                    "slope_degrees": slope_mean,
                    "hydro_distance_m": float(calculation_geometry.distance(hydrography)),
                    "natural_cover_share": natural_share,
                    "development_distance_m": float(calculation_geometry.distance(buildings)),
                    "slope_valid_share": slope_share,
                    "natural_cover_valid_share": cover_share_valid,
                    "landscape_input_status": "complete" if complete else "incomplete_raster_data",
                }
            )
            records.append(record)

    indicators = gpd.GeoDataFrame(
        records,
        geometry=grid.geometry.copy(),
        crs=grid.crs,
    )
    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    gpkg_output = output_directory / "landscape_indicators.gpkg"
    csv_output = output_directory / "landscape_indicators.csv"
    report_output = output_directory / "landscape_report.json"
    try:
        indicators.to_file(
            gpkg_output,
            layer=OUTPUT_LAYER,
            driver="GPKG",
            engine="pyogrio",
        )
        indicators.drop(columns="geometry").to_csv(csv_output, index=False)
    except Exception as exc:
        raise LandscapeValidationError(
            f"Не удалось сохранить четыре показателя: {exc}"
        ) from exc

    warnings: list[str] = []
    if not hydrography.intersects(territory):
        warnings.append("Гидрография не пересекает территорию; расстояния остаются вычислимыми.")
    if not buildings.intersects(territory):
        warnings.append("Здания не пересекают территорию; расстояния остаются вычислимыми.")
    report = LandscapeReport(
        normative_grid_file=str(normative_path.resolve()),
        boundary_file=str(working_boundary_path.resolve()),
        dem_file=str(dem_file.resolve()),
        hydrography_file=str(hydro_file.resolve()),
        natural_cover_file=str(cover_file.resolve()),
        buildings_file=str(buildings_file.resolve()),
        working_crs=_crs_code(grid_crs),
        natural_class_values=natural_classes,
        slope_rule="Средняя крутизна в градусах по центрам действительных пикселей внутри расчётной части ячейки.",
        distance_rule="Минимальное расстояние в метрах от расчётной части ячейки до ближайшей геометрии слоя.",
        natural_cover_rule="Доля центров действительных пикселей указанных природных классов внутри расчётной части ячейки.",
        dem_resampling="bilinear",
        natural_cover_resampling="nearest",
        total_cell_count=len(grid),
        normatively_permitted_cell_count=permitted_count,
        calculated_cell_count=complete_count,
        cells_with_incomplete_landscape_data=permitted_count - complete_count,
        warnings=warnings,
        output_file=str(gpkg_output.resolve()),
        csv_file=str(csv_output.resolve()),
        report_file=str(report_output.resolve()),
    )
    try:
        report_output.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise LandscapeValidationError(f"Не удалось сохранить отчёт: {exc}") from exc
    return report

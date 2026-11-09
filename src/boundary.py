"""Загрузка, проверка и подготовка границы исследуемой территории."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import geopandas as gpd
from pyproj import CRS
from pyproj.aoi import AreaOfInterest
from pyproj.database import query_utm_crs_info
from shapely import make_valid, union_all
from shapely.geometry.base import BaseGeometry


SUPPORTED_SUFFIXES = {".gpkg", ".geojson", ".json"}
POLYGON_TYPES = {"Polygon", "MultiPolygon"}
OUTPUT_LAYER = "working_boundary"


class BoundaryValidationError(ValueError):
    """Понятная пользователю ошибка проверки границы."""


@dataclass(frozen=True)
class BoundaryReport:
    """Краткий результат подготовки границы."""

    input_file: str
    input_layer: str | None
    source_crs: str
    source_crs_name: str
    working_crs: str
    working_crs_name: str
    feature_count_before_merge: int
    area_sq_km: float
    geometries_repaired: bool
    repaired_feature_count: int
    warnings: list[str]
    output_file: str
    output_layer: str

    def to_dict(self) -> dict[str, object]:
        """Преобразовать отчёт в структуру для JSON."""

        return asdict(self)


def _crs_code(crs: CRS) -> str:
    """Вернуть короткое обозначение CRS, сохранив полный текст как запасной вариант."""

    authority = crs.to_authority()
    if authority is not None:
        return f"{authority[0]}:{authority[1]}"
    return crs.to_string()


def _select_gpkg_layer(path: Path, requested_layer: str | None) -> str:
    """Выбрать слой GeoPackage или запросить у пользователя однозначный выбор."""

    try:
        layers = gpd.list_layers(path)
    except Exception as exc:  # библиотека возвращает разные ошибки для повреждённых файлов
        raise BoundaryValidationError(
            f"Не удалось открыть GeoPackage '{path}': {exc}"
        ) from exc

    layer_names = layers["name"].astype(str).tolist()
    if not layer_names:
        raise BoundaryValidationError(f"GeoPackage '{path}' не содержит слоёв.")

    if requested_layer is not None:
        if requested_layer not in layer_names:
            available = ", ".join(layer_names)
            raise BoundaryValidationError(
                f"Слой '{requested_layer}' не найден. Доступные слои: {available}."
            )
        return requested_layer

    if len(layer_names) > 1:
        available = ", ".join(layer_names)
        raise BoundaryValidationError(
            "GeoPackage содержит несколько слоёв. "
            f"Укажите нужный через --layer. Доступные слои: {available}."
        )

    return layer_names[0]


def _read_boundary(path: Path, layer: str | None) -> tuple[gpd.GeoDataFrame, str | None]:
    """Открыть поддерживаемый файл и вернуть данные вместе с выбранным слоем."""

    if not path.exists():
        raise BoundaryValidationError(f"Файл границы не найден: '{path}'.")
    if not path.is_file():
        raise BoundaryValidationError(f"Путь к границе не является файлом: '{path}'.")

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise BoundaryValidationError(
            "Неподдерживаемый формат границы. Используйте GeoPackage (.gpkg) "
            "или GeoJSON (.geojson, .json)."
        )

    selected_layer: str | None = None
    if suffix == ".gpkg":
        selected_layer = _select_gpkg_layer(path, layer)
    elif layer is not None:
        raise BoundaryValidationError(
            "Название слоя можно указывать только для файла GeoPackage."
        )

    try:
        frame = gpd.read_file(path, layer=selected_layer, engine="pyogrio")
    except Exception as exc:
        raise BoundaryValidationError(
            f"Не удалось прочитать файл границы '{path}': {exc}"
        ) from exc

    return frame, selected_layer


def _validate_and_repair(
    frame: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, int]:
    """Проверить геометрии и исправить простые ошибки в копии."""

    if frame.empty:
        raise BoundaryValidationError("Слой границы пуст.")
    if frame.crs is None:
        raise BoundaryValidationError(
            "У файла границы не указана система координат. "
            "Задайте корректную CRS в исходных данных и повторите проверку."
        )

    missing_mask = frame.geometry.isna()
    if missing_mask.any():
        positions = [str(index) for index in frame.index[missing_mask].tolist()]
        raise BoundaryValidationError(
            "В слое есть объекты без геометрии: " + ", ".join(positions) + "."
        )

    empty_mask = frame.geometry.is_empty
    if empty_mask.any():
        positions = [str(index) for index in frame.index[empty_mask].tolist()]
        raise BoundaryValidationError(
            "В слое есть пустые геометрии: " + ", ".join(positions) + "."
        )

    unsupported_mask = ~frame.geometry.geom_type.isin(POLYGON_TYPES)
    if unsupported_mask.any():
        types = sorted(frame.geometry[unsupported_mask].geom_type.unique().tolist())
        raise BoundaryValidationError(
            "Граница должна содержать только полигоны или мультиполигоны. "
            "Найдены неподдерживаемые типы: " + ", ".join(types) + "."
        )

    working = frame.copy(deep=True)
    repaired_count = 0
    repaired_geometries: list[BaseGeometry] = []

    for index, geometry in working.geometry.items():
        if geometry.is_valid:
            repaired_geometries.append(geometry)
            continue

        repaired = make_valid(geometry)
        if (
            repaired.is_empty
            or not repaired.is_valid
            or repaired.geom_type not in POLYGON_TYPES
        ):
            raise BoundaryValidationError(
                "Геометрию объекта "
                f"'{index}' не удалось безопасно исправить в рабочей копии."
            )

        repaired_geometries.append(repaired)
        repaired_count += 1

    working = working.set_geometry(repaired_geometries)
    return working, repaired_count


def _merge_geometries(frame: gpd.GeoDataFrame) -> BaseGeometry:
    """Объединить проверенные объекты в одну рабочую геометрию."""

    merged = union_all(frame.geometry.to_numpy())
    if not merged.is_valid:
        merged = make_valid(merged)

    if merged.is_empty or not merged.is_valid or merged.geom_type not in POLYGON_TYPES:
        raise BoundaryValidationError(
            "После объединения не удалось получить корректную полигональную границу."
        )
    return merged


def _choose_working_crs(geometry: BaseGeometry, source_crs: CRS) -> CRS:
    """Однозначно выбрать метрическую WGS 84 / UTM проекцию для всей территории."""

    try:
        geographic_geometry = gpd.GeoSeries(
            [geometry], crs=source_crs
        ).to_crs("EPSG:4326").iloc[0]
    except Exception as exc:
        raise BoundaryValidationError(
            "Не удалось преобразовать границу в географические координаты для "
            f"выбора рабочей системы: {exc}"
        ) from exc

    west, south, east, north = geographic_geometry.bounds
    if not all(math.isfinite(value) for value in (west, south, east, north)):
        raise BoundaryValidationError(
            "Не удалось определить географическое положение территории."
        )

    area = AreaOfInterest(
        west_lon_degree=west,
        south_lat_degree=south,
        east_lon_degree=east,
        north_lat_degree=north,
    )
    candidates = query_utm_crs_info(
        datum_name="WGS 84",
        area_of_interest=area,
        contains=True,
    )

    if len(candidates) != 1:
        raise BoundaryValidationError(
            "Не удалось однозначно выбрать рабочую метрическую систему координат. "
            "Территория может пересекать несколько зон UTM или находиться за "
            "пределами их применения. Требуется выбрать рабочую проекцию вручную."
        )

    working_crs = CRS.from_epsg(candidates[0].code)
    if not working_crs.is_projected or any(
        axis.unit_name.lower() not in {"metre", "meter"}
        for axis in working_crs.axis_info
    ):
        raise BoundaryValidationError(
            "Автоматически выбранная рабочая система не является метрической."
        )
    return working_crs


def prepare_boundary(
    input_path: str | Path,
    *,
    layer: str | None = None,
    output_dir: str | Path = Path("data/output"),
) -> BoundaryReport:
    """Проверить границу, подготовить рабочую копию и сохранить отчёт."""

    path = Path(input_path).expanduser()
    frame, selected_layer = _read_boundary(path, layer)
    working_frame, repaired_count = _validate_and_repair(frame)

    feature_count = len(working_frame)
    warnings: list[str] = []
    if repaired_count:
        warnings.append(
            f"Исправлены геометрии в рабочей копии: {repaired_count}. "
            "Исходный файл не изменён."
        )
    if feature_count > 1:
        warnings.append(
            f"Объекты границы объединены в одну рабочую геометрию: {feature_count}. "
            "Исходный файл не изменён."
        )

    merged = _merge_geometries(working_frame)
    source_crs = CRS.from_user_input(working_frame.crs)
    working_crs = _choose_working_crs(merged, source_crs)

    prepared = gpd.GeoDataFrame(
        {
            "boundary_id": [1],
            "source_count": [feature_count],
        },
        geometry=[merged],
        crs=source_crs,
    ).to_crs(working_crs)
    area_sq_km = float(prepared.geometry.area.iloc[0] / 1_000_000)
    prepared["area_sq_km"] = area_sq_km

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    boundary_output = destination / "working_boundary.gpkg"
    report_output = destination / "boundary_report.json"

    try:
        prepared.to_file(
            boundary_output,
            layer=OUTPUT_LAYER,
            driver="GPKG",
            engine="pyogrio",
        )
    except Exception as exc:
        raise BoundaryValidationError(
            f"Не удалось сохранить рабочую границу '{boundary_output}': {exc}"
        ) from exc

    report = BoundaryReport(
        input_file=str(path.resolve()),
        input_layer=selected_layer,
        source_crs=_crs_code(source_crs),
        source_crs_name=source_crs.name,
        working_crs=_crs_code(working_crs),
        working_crs_name=working_crs.name,
        feature_count_before_merge=feature_count,
        area_sq_km=round(area_sq_km, 6),
        geometries_repaired=repaired_count > 0,
        repaired_feature_count=repaired_count,
        warnings=warnings,
        output_file=str(boundary_output.resolve()),
        output_layer=OUTPUT_LAYER,
    )

    try:
        report_output.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise BoundaryValidationError(
            f"Не удалось сохранить отчёт '{report_output}': {exc}"
        ) from exc

    return report

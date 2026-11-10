"""Этап нормативной проверки ячеек квадратной сетки.

Модуль получает готовую сетку, проверенную рабочую границу и нормативные зоны
в формате GeoPackage или GeoJSON. Он проверяет обязательные поля, исправляет
простые ошибки только в рабочей копии, разделяет мультиполигоны на отдельные
контуры и рассчитывает нормативные показатели каждой ячейки.

Результат — ``normative_grid.gpkg`` с полными квадратами и нормативными полями,
а также ``normative_report.json``. Исходные геоданные не изменяются.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import geopandas as gpd
from pyproj import CRS
from shapely import make_valid, union_all
from shapely.geometry import GeometryCollection, MultiPolygon
from shapely.geometry.base import BaseGeometry


SUPPORTED_SUFFIXES = {".gpkg", ".geojson", ".json"}
ALLOWED_STATUSES = {"allowed", "conditional", "prohibited", "unclassified"}
COVERAGE_MODES = {"complete_zoning", "restrictions_only"}
REQUIRED_ZONE_FIELDS = {"zone_id", "status_code", "source"}
POLYGON_TYPES = {"Polygon", "MultiPolygon"}
GRID_LAYER = "grid"
BOUNDARY_LAYER = "working_boundary"
OUTPUT_LAYER = "normative_grid"


class NormativeValidationError(ValueError):
    """Ошибка, после которой нормативную проверку продолжать небезопасно."""


@dataclass(frozen=True)
class NormativeReport:
    """Краткие показатели загрузки зон и нормативной проверки сетки."""

    zones_file: str
    zones_layer: str | None
    grid_file: str
    working_crs: str
    coverage_mode: str
    uncovered_area_interpretation: str
    input_zone_count: int
    contour_count: int
    repaired_zone_count: int
    zones_touching_territory_count: int
    assessed_cell_count: int
    total_cell_count: int
    status_cell_counts: dict[str, int]
    warnings: list[str]
    output_file: str
    output_layer: str

    def to_dict(self) -> dict[str, object]:
        """Подготовить отчёт для записи в JSON.

        Параметры: используются поля текущего объекта ``NormativeReport``.
        Возвращает: словарь с показателями проверки.
        Ошибки: самостоятельно ошибок проверки не создаёт.
        """

        return asdict(self)


def _crs_code(crs: CRS) -> str:
    """Получить короткое обозначение системы координат.

    Параметры:
        crs: система координат сетки.
    Возвращает:
        Код вида ``EPSG:32648`` или полное текстовое описание.
    Ошибки:
        Самостоятельно ошибок проверки не создаёт.
    """

    authority = crs.to_authority()
    if authority is not None:
        return f"{authority[0]}:{authority[1]}"
    return crs.to_string()


def _select_gpkg_layer(path: Path, requested_layer: str | None) -> str:
    """Выбрать один слой нормативных зон внутри GeoPackage.

    Параметры:
        path: путь к GeoPackage.
        requested_layer: название слоя от пользователя или ``None``.
    Возвращает:
        Название единственного или явно указанного слоя.
    Ошибки:
        ``NormativeValidationError``, если файл не открывается, слой отсутствует
        или без пользователя нельзя выбрать один слой из нескольких.
    """

    # Сначала читаем только перечень слоёв, не загружая все зоны.
    try:
        layers = gpd.list_layers(path)
    except Exception as exc:
        raise NormativeValidationError(
            f"Не удалось открыть GeoPackage нормативных зон '{path}': {exc}"
        ) from exc

    layer_names = layers["name"].astype(str).tolist()
    if not layer_names:
        raise NormativeValidationError(
            f"GeoPackage нормативных зон '{path}' не содержит слоёв."
        )
    if requested_layer is not None:
        if requested_layer not in layer_names:
            available = ", ".join(layer_names)
            raise NormativeValidationError(
                f"Слой '{requested_layer}' не найден. Доступные слои: {available}."
            )
        return requested_layer
    if len(layer_names) > 1:
        available = ", ".join(layer_names)
        raise NormativeValidationError(
            "GeoPackage нормативных зон содержит несколько слоёв. "
            f"Укажите нужный через --normative-layer. Доступные слои: {available}."
        )
    return layer_names[0]


def _read_zones(
    zones_path: Path,
    requested_layer: str | None,
) -> tuple[gpd.GeoDataFrame, str | None]:
    """Прочитать нормативные зоны поддерживаемого формата.

    Параметры:
        zones_path: путь к GeoPackage или GeoJSON.
        requested_layer: название слоя GeoPackage или ``None``.
    Возвращает:
        Таблицу нормативных зон и выбранное название слоя.
    Ошибки:
        ``NormativeValidationError``, если файл отсутствует, формат не
        поддерживается или геоданные не читаются.
    """

    if not zones_path.exists():
        raise NormativeValidationError(
            f"Файл нормативных зон не найден: '{zones_path}'."
        )
    if not zones_path.is_file():
        raise NormativeValidationError(
            f"Путь к нормативным зонам не является файлом: '{zones_path}'."
        )

    suffix = zones_path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise NormativeValidationError(
            "Неподдерживаемый формат нормативных зон. Используйте GeoPackage "
            "(.gpkg) или GeoJSON (.geojson, .json)."
        )

    selected_layer: str | None = None
    if suffix == ".gpkg":
        selected_layer = _select_gpkg_layer(zones_path, requested_layer)
    elif requested_layer is not None:
        raise NormativeValidationError(
            "Название слоя нормативных зон можно указывать только для GeoPackage."
        )

    # Читаем нормативные геоданные после проверки файла и слоя.
    try:
        zones_data = gpd.read_file(
            zones_path,
            layer=selected_layer,
            engine="pyogrio",
        )
    except Exception as exc:
        raise NormativeValidationError(
            f"Не удалось прочитать нормативные зоны '{zones_path}': {exc}"
        ) from exc

    return zones_data, selected_layer


def _validate_and_repair_zones(
    zones_data: gpd.GeoDataFrame,
) -> tuple[gpd.GeoDataFrame, int]:
    """Проверить атрибуты и геометрию нормативных зон.

    Параметры:
        zones_data: прочитанные нормативные зоны.
    Возвращает:
        Рабочую копию зон и количество исправленных геометрий.
    Ошибки:
        ``NormativeValidationError`` при пустом слое, отсутствии системы
        координат, обязательного поля, допустимого статуса или безопасной
        полигональной геометрии.
    """

    if zones_data.empty:
        raise NormativeValidationError("Слой нормативных зон пуст.")
    if zones_data.crs is None:
        raise NormativeValidationError(
            "У нормативных зон не указана система координат."
        )

    missing_fields = sorted(REQUIRED_ZONE_FIELDS - set(zones_data.columns))
    if missing_fields:
        raise NormativeValidationError(
            "В нормативных зонах отсутствуют обязательные поля: "
            + ", ".join(missing_fields)
            + "."
        )

    # Копия защищает исходный файл от исправлений и преобразований.
    working_zones = zones_data.copy(deep=True)
    for field_name in REQUIRED_ZONE_FIELDS:
        if working_zones[field_name].isna().any():
            raise NormativeValidationError(
                f"Обязательное поле '{field_name}' содержит пустые значения."
            )
        working_zones[field_name] = working_zones[field_name].astype(str).str.strip()
        if (working_zones[field_name] == "").any():
            raise NormativeValidationError(
                f"Обязательное поле '{field_name}' содержит пустые строки."
            )

    if working_zones["zone_id"].duplicated().any():
        duplicate_ids = sorted(
            working_zones.loc[
                working_zones["zone_id"].duplicated(keep=False),
                "zone_id",
            ].unique()
        )
        raise NormativeValidationError(
            "Поле 'zone_id' должно быть уникальным. Повторяются значения: "
            + ", ".join(duplicate_ids)
            + "."
        )

    unknown_statuses = sorted(
        set(working_zones["status_code"]) - ALLOWED_STATUSES
    )
    if unknown_statuses:
        raise NormativeValidationError(
            "Найдены неизвестные нормативные статусы: "
            + ", ".join(unknown_statuses)
            + ". Допустимы: allowed, conditional, prohibited, unclassified."
        )

    # Проверяем наличие и полигональный тип геометрии до исправления ошибок.
    if working_zones.geometry.isna().any():
        raise NormativeValidationError(
            "В нормативных зонах есть объекты без геометрии."
        )
    if working_zones.geometry.is_empty.any():
        raise NormativeValidationError("В нормативных зонах есть пустые геометрии.")
    unsupported = ~working_zones.geometry.geom_type.isin(POLYGON_TYPES)
    if unsupported.any():
        geometry_types = sorted(
            working_zones.loc[unsupported].geometry.geom_type.unique().tolist()
        )
        raise NormativeValidationError(
            "Нормативные зоны должны быть полигонами или мультиполигонами. "
            "Найдены типы: " + ", ".join(geometry_types) + "."
        )

    repaired_count = 0
    repaired_geometries: list[BaseGeometry] = []

    # Простые ошибки исправляются только в рабочей копии нормативных зон.
    for row_index, geometry in working_zones.geometry.items():
        if geometry.is_valid:
            repaired_geometries.append(geometry)
            continue

        repaired = make_valid(geometry)
        if (
            repaired.is_empty
            or not repaired.is_valid
            or repaired.geom_type not in POLYGON_TYPES
        ):
            zone_id = working_zones.loc[row_index, "zone_id"]
            raise NormativeValidationError(
                f"Геометрию зоны '{zone_id}' не удалось безопасно исправить."
            )
        repaired_geometries.append(repaired)
        repaired_count += 1

    working_zones = working_zones.set_geometry(repaired_geometries)
    return working_zones, repaired_count


def _split_multipolygons(zones_data: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Разделить мультиполигоны на отдельные полигональные контуры.

    Параметры:
        zones_data: проверенная рабочая копия нормативных зон.
    Возвращает:
        Таблицу отдельных контуров с исходными ``zone_id`` и ``source``.
    Ошибки:
        ``NormativeValidationError``, если после разделения не осталось контуров.
    """

    contour_records: list[dict[str, object]] = []
    for _, zone in zones_data.iterrows():
        geometry = zone.geometry
        parts = list(geometry.geoms) if isinstance(geometry, MultiPolygon) else [geometry]

        for part_number, polygon in enumerate(parts, start=1):
            contour_records.append(
                {
                    "zone_id": zone["zone_id"],
                    "status_code": zone["status_code"],
                    "source": zone["source"],
                    "part_number": part_number,
                    "geometry": polygon,
                }
            )

    if not contour_records:
        raise NormativeValidationError(
            "После разделения нормативных зон не осталось полигональных контуров."
        )

    return gpd.GeoDataFrame(
        contour_records,
        geometry="geometry",
        crs=zones_data.crs,
    )


def _read_grid_and_boundary(
    grid_path: Path,
    boundary_path: Path,
) -> tuple[gpd.GeoDataFrame, BaseGeometry, CRS]:
    """Прочитать сетку и рабочую границу предыдущих этапов.

    Параметры:
        grid_path: путь к ``grid.gpkg``.
        boundary_path: путь к ``working_boundary.gpkg``.
    Возвращает:
        Копию сетки, геометрию территории и систему координат сетки.
    Ошибки:
        ``NormativeValidationError``, если файлы не читаются, пусты, имеют
        неверную структуру или несовместимую геометрию.
    """

    if not grid_path.exists():
        raise NormativeValidationError(
            f"Сетка не найдена: '{grid_path}'. Сначала постройте сетку."
        )
    if not boundary_path.exists():
        raise NormativeValidationError(
            f"Рабочая граница не найдена: '{boundary_path}'."
        )

    # Читаем результаты двух предыдущих этапов, не изменяя их файлы.
    try:
        grid_data = gpd.read_file(grid_path, layer=GRID_LAYER, engine="pyogrio")
        boundary_data = gpd.read_file(
            boundary_path,
            layer=BOUNDARY_LAYER,
            engine="pyogrio",
        )
    except Exception as exc:
        raise NormativeValidationError(
            f"Не удалось прочитать рабочую сетку или границу: {exc}"
        ) from exc

    required_grid_fields = {
        "cell_id",
        "row_number",
        "column_number",
        "inside_area_m2",
    }
    missing_grid_fields = sorted(required_grid_fields - set(grid_data.columns))
    if grid_data.empty or missing_grid_fields:
        details = ", ".join(missing_grid_fields) or "слой пуст"
        raise NormativeValidationError(
            f"Рабочая сетка не прошла проверку структуры: {details}."
        )
    if grid_data.crs is None:
        raise NormativeValidationError("У рабочей сетки нет системы координат.")
    if len(boundary_data) != 1 or boundary_data.crs is None:
        raise NormativeValidationError(
            "Рабочая граница должна содержать один объект и систему координат."
        )

    grid_crs = CRS.from_user_input(grid_data.crs)
    boundary_copy = boundary_data.to_crs(grid_crs)
    territory = boundary_copy.geometry.iloc[0]
    if territory is None or territory.is_empty or not territory.is_valid:
        raise NormativeValidationError(
            "Рабочая граница содержит некорректную геометрию."
        )

    return grid_data.copy(deep=True), territory, grid_crs


def _union_or_empty(geometries: list[BaseGeometry]) -> BaseGeometry:
    """Объединить геометрии или вернуть пустую геометрию.

    Параметры:
        geometries: список областей нормативного влияния.
    Возвращает:
        Геометрическое объединение без повторного учёта площади.
    Ошибки:
        Самостоятельно ошибок проверки не создаёт.
    """

    if not geometries:
        return GeometryCollection()
    return union_all(geometries)


def _assess_one_cell(
    calculation_geometry: BaseGeometry,
    influences: list[dict[str, object]],
    coverage_mode: str,
) -> dict[str, object]:
    """Рассчитать нормативные показатели одной ячейки.

    Параметры:
        calculation_geometry: часть квадрата внутри исследуемой территории.
        influences: области влияния всех затронувших ячейку зон.
        coverage_mode: способ трактовки площади вне нормативных зон.
    Возвращает:
        Итоговый статус, пять долей и JSON-список идентификаторов с источниками.
    Ошибки:
        ``NormativeValidationError``, если расчётная площадь равна нулю.
    """

    calculation_area = calculation_geometry.area
    if calculation_area <= 0:
        raise NormativeValidationError(
            "Обнаружена ячейка с нулевой расчётной площадью."
        )

    geometries_by_status: dict[str, list[BaseGeometry]] = {
        status: [] for status in ALLOWED_STATUSES
    }
    references: set[tuple[str, str]] = set()

    for influence in influences:
        status = str(influence["status_code"])
        geometries_by_status[status].append(influence["geometry"])
        references.add((str(influence["zone_id"]), str(influence["source"])))

    prohibited_area = _union_or_empty(geometries_by_status["prohibited"])
    conditional_area_raw = _union_or_empty(geometries_by_status["conditional"])
    allowed_area_raw = _union_or_empty(geometries_by_status["allowed"])
    unclassified_area = _union_or_empty(geometries_by_status["unclassified"])

    # Приоритет исключает повторный подсчёт известных статусов на наложениях.
    conditional_area = conditional_area_raw.difference(prohibited_area)
    stronger_known_area = _union_or_empty([prohibited_area, conditional_area_raw])
    allowed_area = allowed_area_raw.difference(stronger_known_area)

    # Остаток без зон имеет разный смысл для двух типов исходного слоя.
    # В сплошном зонировании это пробел данных. В полном реестре ограничений
    # отсутствие зоны означает отсутствие известного ограничения и позволяет
    # перейти к ландшафтной оценке, не называя участок нормативно разрешённым.
    all_influence_area = _union_or_empty(
        [
            prohibited_area,
            conditional_area_raw,
            allowed_area_raw,
            unclassified_area,
        ]
    )
    uncovered_area = calculation_geometry.difference(all_influence_area)
    if coverage_mode == "restrictions_only":
        no_known_restrictions_area = uncovered_area
        not_assessed_area = GeometryCollection()
    else:
        no_known_restrictions_area = GeometryCollection()
        not_assessed_area = uncovered_area

    prohibited_share = prohibited_area.area / calculation_area
    conditional_share = conditional_area.area / calculation_area
    allowed_share = allowed_area.area / calculation_area
    unclassified_share = unclassified_area.area / calculation_area
    no_known_restrictions_share = (
        no_known_restrictions_area.area / calculation_area
    )
    not_assessed_share = not_assessed_area.area / calculation_area

    if prohibited_area.area > 0:
        norm_status = "prohibited"
    elif conditional_area_raw.area > 0:
        norm_status = "conditional"
    elif allowed_area_raw.area > 0:
        norm_status = "allowed"
    elif unclassified_area.area > 0:
        norm_status = "unclassified"
    elif no_known_restrictions_area.area > 0:
        norm_status = "no_known_restrictions"
    else:
        norm_status = "not_assessed"

    zone_references = [
        {"zone_id": zone_id, "source": source}
        for zone_id, source in sorted(references)
    ]
    return {
        "norm_status": norm_status,
        "prohibited_share": min(1.0, prohibited_share),
        "conditional_share": min(1.0, conditional_share),
        "allowed_share": min(1.0, allowed_share),
        "unclassified_share": min(1.0, unclassified_share),
        "no_known_restrictions_share": min(
            1.0, no_known_restrictions_share
        ),
        "not_assessed_share": min(1.0, not_assessed_share),
        "zone_refs": json.dumps(zone_references, ensure_ascii=False),
    }


def _assess_grid(
    grid_data: gpd.GeoDataFrame,
    territory: BaseGeometry,
    contours: gpd.GeoDataFrame,
    coverage_mode: str,
) -> tuple[gpd.GeoDataFrame, set[str]]:
    """Сопоставить контуры зонам сетки и рассчитать все ячейки.

    Параметры:
        grid_data: копия полной квадратной сетки.
        territory: рабочая граница территории.
        contours: отдельные контуры нормативных зон в системе сетки.
        coverage_mode: способ трактовки площади вне нормативных зон.
    Возвращает:
        Сетку с нормативными полями и множество ``zone_id``, которые реально
        затронули расчётную территорию.
    Ошибки:
        Передаёт ``NormativeValidationError`` из расчёта отдельной ячейки.
    """

    calculation_geometries = [
        square.intersection(territory) for square in grid_data.geometry
    ]
    influences_by_position: dict[int, list[dict[str, object]]] = {
        position: [] for position in range(len(grid_data))
    }
    touching_zone_ids: set[str] = set()
    spatial_index = grid_data.sindex

    # Пространственный индекс быстро находит только возможные пересечения.
    for _, contour in contours.iterrows():
        contour_geometry = contour.geometry
        candidate_positions = spatial_index.query(
            contour_geometry,
            predicate="intersects",
        )

        for position in candidate_positions:
            position_number = int(position)
            square = grid_data.geometry.iloc[position_number]
            calculation_geometry = calculation_geometries[position_number]
            actual_intersection = contour_geometry.intersection(calculation_geometry)
            if actual_intersection.is_empty or actual_intersection.area <= 0:
                continue

            # Общая граница означает пересекающий контур; иначе он обособленный.
            is_enclosed = square.covers(contour_geometry) and not (
                contour_geometry.boundary.intersects(square.boundary)
            )
            influence_geometry = (
                calculation_geometry if is_enclosed else actual_intersection
            )
            influences_by_position[position_number].append(
                {
                    "zone_id": contour["zone_id"],
                    "status_code": contour["status_code"],
                    "source": contour["source"],
                    "geometry": influence_geometry,
                }
            )
            touching_zone_ids.add(str(contour["zone_id"]))

    results = [
        _assess_one_cell(
            calculation_geometries[position],
            influences_by_position[position],
            coverage_mode,
        )
        for position in range(len(grid_data))
    ]
    result_data = grid_data.copy(deep=True)
    for field_name in results[0]:
        result_data[field_name] = [result[field_name] for result in results]

    return result_data, touching_zone_ids


def run_normative_check(
    zones_path: str | Path,
    *,
    zones_layer: str | None = None,
    grid_path: str | Path = Path("data/output/grid.gpkg"),
    boundary_path: str | Path = Path("data/output/working_boundary.gpkg"),
    coverage_mode: str = "complete_zoning",
    output_dir: str | Path = Path("data/output"),
) -> NormativeReport:
    """Выполнить нормативную проверку всей квадратной сетки.

    Параметры:
        zones_path: путь к GeoPackage или GeoJSON нормативных зон.
        zones_layer: название слоя GeoPackage или ``None``.
        grid_path: путь к готовой квадратной сетке.
        boundary_path: путь к проверенной рабочей границе.
        coverage_mode: ``complete_zoning`` для сплошного зонирования или
            ``restrictions_only`` для полного реестра ограничений.
        output_dir: папка для нормативной сетки и отчёта.
    Возвращает:
        ``NormativeReport`` со сводными показателями проверки.
    Ошибки:
        ``NormativeValidationError`` при ошибке входных данных, геометрии,
        обязательных полей, расчёта или сохранения.
    """

    input_zones = Path(zones_path).expanduser()
    input_grid = Path(grid_path).expanduser()
    input_boundary = Path(boundary_path).expanduser()

    if coverage_mode not in COVERAGE_MODES:
        raise NormativeValidationError(
            "Неизвестный режим нормативного покрытия. Используйте "
            "complete_zoning или restrictions_only."
        )

    zones_data, selected_layer = _read_zones(input_zones, zones_layer)
    working_zones, repaired_count = _validate_and_repair_zones(zones_data)
    input_zone_count = len(working_zones)

    grid_data, territory, grid_crs = _read_grid_and_boundary(
        input_grid,
        input_boundary,
    )

    # Все пространственные расчёты выполняются в системе координат сетки.
    try:
        projected_zones = working_zones.to_crs(grid_crs)
    except Exception as exc:
        raise NormativeValidationError(
            f"Не удалось привести нормативные зоны к системе сетки: {exc}"
        ) from exc

    # Мультиполигоны разделяются после преобразования рабочей копии.
    contours = _split_multipolygons(projected_zones)
    normative_grid, touching_zone_ids = _assess_grid(
        grid_data,
        territory,
        contours,
        coverage_mode,
    )

    warnings: list[str] = []
    if repaired_count:
        warnings.append(
            f"Исправлены геометрии в рабочей копии нормативных зон: {repaired_count}. "
            "Исходный файл не изменён."
        )
    zones_outside_count = input_zone_count - len(touching_zone_ids)
    if zones_outside_count:
        warnings.append(
            "Нормативные зоны, не затронувшие расчётную территорию: "
            f"{zones_outside_count}."
        )
    if coverage_mode == "restrictions_only":
        warnings.append(
            "Слой трактуется как полный реестр ограничений: площадь вне зон "
            "имеет состояние no_known_restrictions и передаётся в "
            "ландшафтный расчёт. Это не равнозначно юридическому allowed."
        )

    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    grid_output = output_directory / "normative_grid.gpkg"
    report_output = output_directory / "normative_report.json"

    # Сохраняем полные квадраты сетки вместе с нормативными результатами.
    try:
        normative_grid.to_file(
            grid_output,
            layer=OUTPUT_LAYER,
            driver="GPKG",
            engine="pyogrio",
        )
    except Exception as exc:
        raise NormativeValidationError(
            f"Не удалось сохранить нормативную сетку '{grid_output}': {exc}"
        ) from exc

    status_counts = {
        str(status): int(count)
        for status, count in normative_grid["norm_status"].value_counts().items()
    }
    assessed_cell_count = int(
        (normative_grid["norm_status"] != "not_assessed").sum()
    )
    report = NormativeReport(
        zones_file=str(input_zones.resolve()),
        zones_layer=selected_layer,
        grid_file=str(input_grid.resolve()),
        working_crs=_crs_code(grid_crs),
        coverage_mode=coverage_mode,
        uncovered_area_interpretation=(
            "no_known_restrictions"
            if coverage_mode == "restrictions_only"
            else "not_assessed"
        ),
        input_zone_count=input_zone_count,
        contour_count=len(contours),
        repaired_zone_count=repaired_count,
        zones_touching_territory_count=len(touching_zone_ids),
        assessed_cell_count=assessed_cell_count,
        total_cell_count=len(normative_grid),
        status_cell_counts=status_counts,
        warnings=warnings,
        output_file=str(grid_output.resolve()),
        output_layer=OUTPUT_LAYER,
    )

    # Отчёт фиксирует проверки, предупреждения и итоговое распределение статусов.
    try:
        report_output.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise NormativeValidationError(
            f"Не удалось сохранить нормативный отчёт '{report_output}': {exc}"
        ) from exc

    return report

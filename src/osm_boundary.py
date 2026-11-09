"""Поиск административной границы в OpenStreetMap и сравнение сеток.

Модуль получает текстовое название территории, обращается к поисковой службе
OpenStreetMap Nominatim и возвращает список полигональных административных
объектов. Выбранный пользователем вариант сохраняется как новый исходный
GeoPackage; полученная копия не редактируется.

После выбора модуль может запустить уже готовые функции проверки границы и
сетки для размеров 500 и 1000 метров, сохранить карты и сводный JSON-отчёт.
Нормативные данные, NDVI и сценарные расчёты здесь не используются.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import ssl
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import geopandas as gpd
import certifi
from shapely.geometry import MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry

from .boundary import BoundaryValidationError, prepare_boundary
from .grid import GridValidationError, build_grid


NOMINATIM_SEARCH_URL = "https://nominatim.openstreetmap.org/search"
OSM_BOUNDARY_LAYER = "osm_boundary"
OSM_ATTRIBUTION = "© OpenStreetMap contributors, данные ODbL"


class OSMBoundaryError(ValueError):
    """Понятная ошибка поиска, выбора или сохранения границы OSM."""


class OSMSelectionRequired(OSMBoundaryError):
    """Сигнал, что найдено несколько вариантов и требуется выбор пользователя."""


@dataclass(frozen=True)
class OSMBoundaryCandidate:
    """Один найденный полигональный объект OpenStreetMap."""

    display_name: str
    short_name: str
    osm_type: str
    osm_id: str
    object_type: str
    admin_level: str | None
    importance: float
    geometry: BaseGeometry

    @property
    def osm_reference(self) -> str:
        """Сформировать устойчивую ссылку на тип и идентификатор OSM.

        Параметры: используются поля текущего кандидата.
        Возвращает: строку вида ``relation/123``.
        Ошибки: самостоятельно ошибок не создаёт.
        """

        return f"{self.osm_type}/{self.osm_id}"


@dataclass(frozen=True)
class GridVariantSummary:
    """Краткий результат одной сетки в сравнении размеров."""

    cell_size_m: float
    cell_count: int
    boundary_cell_count: int
    territory_share_in_boundary_cells: float
    grid_file: str
    grid_report_file: str
    map_file: str


@dataclass(frozen=True)
class OSMGridComparisonReport:
    """Сводный отчёт проверки OSM-границы и двух вариантов сетки."""

    source_boundary_file: str
    working_boundary_file: str
    territory_area_sq_km: float
    osm_attribution: str
    warning: str
    variants: list[dict[str, object]]
    report_file: str

    def to_dict(self) -> dict[str, object]:
        """Подготовить отчёт сравнения для записи в JSON.

        Параметры: используются поля текущего объекта отчёта.
        Возвращает: словарь с результатами двух сеток.
        Ошибки: самостоятельно ошибок не создаёт.
        """

        return asdict(self)


def parse_nominatim_response(response_data: dict) -> list[OSMBoundaryCandidate]:
    """Преобразовать ответ Nominatim в список административных границ.

    Параметры:
        response_data: разобранный GeoJSON-ответ поисковой службы.
    Возвращает:
        Полигональные административные кандидаты, отсортированные по значимости.
    Ошибки:
        ``OSMBoundaryError``, если структура ответа повреждена.
    """

    features = response_data.get("features")
    if not isinstance(features, list):
        raise OSMBoundaryError("Служба OSM вернула ответ неизвестного формата.")

    candidates: list[OSMBoundaryCandidate] = []
    for feature in features:
        if not isinstance(feature, dict):
            continue
        properties = feature.get("properties") or {}
        geometry_data = feature.get("geometry")
        if not isinstance(properties, dict) or geometry_data is None:
            continue

        try:
            geometry = shape(geometry_data)
        except Exception:
            continue
        if not isinstance(geometry, (Polygon, MultiPolygon)) or geometry.is_empty:
            continue

        extra_tags = properties.get("extratags") or {}
        if not isinstance(extra_tags, dict):
            extra_tags = {}
        category = str(properties.get("category") or "")
        object_type = str(
            properties.get("type")
            or properties.get("addresstype")
            or "не указан"
        )
        admin_level_value = extra_tags.get("admin_level") or properties.get(
            "admin_level"
        )
        admin_level = (
            None if admin_level_value in (None, "") else str(admin_level_value)
        )

        # Оставляем только объекты с признаками административной границы.
        is_administrative = (
            category == "boundary"
            or object_type == "administrative"
            or admin_level is not None
        )
        if not is_administrative:
            continue

        display_name = str(properties.get("display_name") or "Без названия")
        short_name = str(properties.get("name") or display_name.split(",")[0])
        try:
            importance = float(properties.get("importance") or 0.0)
        except (TypeError, ValueError):
            importance = 0.0

        candidates.append(
            OSMBoundaryCandidate(
                display_name=display_name,
                short_name=short_name,
                osm_type=str(properties.get("osm_type") or "unknown"),
                osm_id=str(properties.get("osm_id") or "unknown"),
                object_type=object_type,
                admin_level=admin_level,
                importance=importance,
                geometry=geometry,
            )
        )

    return sorted(candidates, key=lambda candidate: candidate.importance, reverse=True)


def search_osm_boundaries(
    territory_name: str,
    *,
    result_limit: int = 10,
    timeout_seconds: int = 30,
    open_url: Callable | None = None,
) -> list[OSMBoundaryCandidate]:
    """Найти полигональные административные границы по названию.

    Параметры:
        territory_name: название территории, введённое пользователем.
        result_limit: максимальное число результатов Nominatim.
        timeout_seconds: время ожидания сетевого ответа.
        open_url: необязательная функция открытия адреса; в тестах заменяет сеть.
    Возвращает:
        Список подходящих кандидатов OSM.
    Ошибки:
        ``OSMBoundaryError`` при пустом запросе, сетевой ошибке, неверном JSON
        или отсутствии полигональных административных объектов.
    """

    query_text = territory_name.strip()
    if not query_text:
        raise OSMBoundaryError("Название территории не должно быть пустым.")

    query_parameters = urlencode(
        {
            "q": query_text,
            "format": "geojson",
            "polygon_geojson": 1,
            "addressdetails": 1,
            "extratags": 1,
            "namedetails": 1,
            "countrycodes": "ru",
            "limit": result_limit,
        }
    )
    request = Request(
        f"{NOMINATIM_SEARCH_URL}?{query_parameters}",
        headers={
            "User-Agent": "ver1-territory-research/1.0 (academic demonstration)",
            "Accept-Language": "ru",
        },
    )

    # Актуальный список доверенных сертификатов нужен для безопасного HTTPS.
    if open_url is None:
        secure_context = ssl.create_default_context(cafile=certifi.where())

        def open_request(request_object, timeout):
            """Открыть HTTPS-запрос с доверенными сертификатами.

            Параметры: объект запроса и время ожидания.
            Возвращает: сетевой ответ Nominatim.
            Ошибки: передаёт стандартную сетевую ошибку внешнему обработчику.
            """

            return urlopen(
                request_object,
                timeout=timeout,
                context=secure_context,
            )

    else:
        open_request = open_url

    # Выполняем один именованный поисковый запрос к Nominatim.
    try:
        with open_request(request, timeout=timeout_seconds) as response:
            raw_response = response.read().decode("utf-8")
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise OSMBoundaryError(
            "Не удалось выполнить поиск в OpenStreetMap. Проверьте доступ к "
            f"интернету и повторите запрос. Техническая причина: {exc}"
        ) from exc

    try:
        response_data = json.loads(raw_response)
    except json.JSONDecodeError as exc:
        raise OSMBoundaryError(
            "Служба OSM вернула ответ, который не удалось прочитать как JSON."
        ) from exc

    candidates = parse_nominatim_response(response_data)
    if not candidates:
        raise OSMBoundaryError(
            "По этому названию не найдены полигональные административные границы."
        )
    return candidates


def choose_osm_candidate(
    candidates: list[OSMBoundaryCandidate],
    choice_number: int | None,
) -> OSMBoundaryCandidate:
    """Выбрать один результат без молчаливого разрешения неоднозначности.

    Параметры:
        candidates: найденные границы в порядке показа пользователю.
        choice_number: номер варианта, начиная с единицы, или ``None``.
    Возвращает:
        Единственный или явно выбранный кандидат.
    Ошибки:
        ``OSMSelectionRequired`` при нескольких вариантах без выбора;
        ``OSMBoundaryError`` при пустом списке или неверном номере.
    """

    if not candidates:
        raise OSMBoundaryError("Список найденных границ пуст.")
    if choice_number is None:
        if len(candidates) == 1:
            return candidates[0]
        raise OSMSelectionRequired(
            "Найдено несколько похожих объектов. Укажите номер через --choice."
        )
    if choice_number < 1 or choice_number > len(candidates):
        raise OSMBoundaryError(
            f"Номер варианта должен быть от 1 до {len(candidates)}."
        )
    return candidates[choice_number - 1]


def save_osm_boundary(
    candidate: OSMBoundaryCandidate,
    output_path: str | Path,
) -> Path:
    """Сохранить выбранную OSM-границу как новый исходный GeoPackage.

    Параметры:
        candidate: вариант, явно выбранный пользователем.
        output_path: новый файл внутри ``data/input`` или другой указанной папки.
    Возвращает:
        Полный путь к созданному GeoPackage.
    Ошибки:
        ``OSMBoundaryError``, если файл уже существует или запись не удалась.
    """

    destination = Path(output_path).expanduser()
    if destination.suffix.lower() != ".gpkg":
        raise OSMBoundaryError("Граница OSM должна сохраняться в файл .gpkg.")
    if destination.exists():
        raise OSMBoundaryError(
            f"Файл '{destination}' уже существует. Исходные данные не "
            "перезаписываются; укажите другой путь."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    source_data = gpd.GeoDataFrame(
        {
            "name": [candidate.short_name],
            "osm_type": [candidate.osm_type],
            "osm_id": [candidate.osm_id],
            "osm_ref": [candidate.osm_reference],
            "obj_type": [candidate.object_type],
            "admin_lvl": [candidate.admin_level],
            "source": [OSM_ATTRIBUTION],
            "loaded_utc": [datetime.now(timezone.utc).isoformat()],
        },
        geometry=[candidate.geometry],
        crs="EPSG:4326",
    )

    # Записываем полученную геометрию как новый исходный файл без исправлений.
    try:
        source_data.to_file(
            destination,
            layer=OSM_BOUNDARY_LAYER,
            driver="GPKG",
            engine="pyogrio",
        )
    except Exception as exc:
        raise OSMBoundaryError(
            f"Не удалось сохранить выбранную границу OSM: {exc}"
        ) from exc

    return destination.resolve()


def _save_grid_map(
    grid_path: Path,
    working_boundary_path: Path,
    cell_size_m: float,
    output_path: Path,
) -> None:
    """Сохранить статическую карту одного варианта сетки.

    Параметры:
        grid_path: GeoPackage созданной сетки.
        working_boundary_path: проверенная рабочая граница.
        cell_size_m: сторона ячейки для заголовка карты.
        output_path: путь к изображению PNG.
    Возвращает:
        Ничего; функция создаёт файл карты.
    Ошибки:
        ``OSMBoundaryError``, если геоданные или изображение не читаются.
    """

    # Графическая библиотека загружается только при фактическом создании карты.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        grid_data = gpd.read_file(grid_path, layer="grid", engine="pyogrio")
        boundary_data = gpd.read_file(
            working_boundary_path,
            layer="working_boundary",
            engine="pyogrio",
        )
        figure, axes = plt.subplots(figsize=(9, 9))
        grid_data.boundary.plot(ax=axes, color="#4878a8", linewidth=0.35)
        boundary_data.boundary.plot(ax=axes, color="#b22222", linewidth=1.2)
        axes.set_title(f"Квадратная сетка: сторона {cell_size_m:g} м")
        axes.set_aspect("equal")
        axes.set_axis_off()
        figure.text(
            0.01,
            0.01,
            OSM_ATTRIBUTION,
            fontsize=8,
            color="#555555",
        )
        figure.tight_layout()
        figure.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(figure)
    except Exception as exc:
        raise OSMBoundaryError(f"Не удалось создать карту сетки: {exc}") from exc


def compare_osm_grid_sizes(
    source_boundary_path: str | Path,
    *,
    cell_sizes_m: tuple[float, ...] = (500.0, 1000.0),
    output_dir: str | Path = Path("data/output/osm_comparison"),
) -> OSMGridComparisonReport:
    """Проверить OSM-границу и сравнить несколько размеров сетки.

    Параметры:
        source_boundary_path: сохранённый исходный GeoPackage OSM.
        cell_sizes_m: размеры сторон квадратов в метрах.
        output_dir: отдельная папка результатов сравнения.
    Возвращает:
        Отчёт с числом ячеек, долей территории в граничных ячейках и картами.
    Ошибки:
        Передаёт понятные ошибки проверки границы и сетки или создаёт
        ``OSMBoundaryError`` при чтении результатов и сохранении карт.
    """

    source_path = Path(source_boundary_path).expanduser()
    comparison_directory = Path(output_dir)
    comparison_directory.mkdir(parents=True, exist_ok=True)

    # Сначала используем общий этап проверки границы проекта.
    try:
        boundary_report = prepare_boundary(
            source_path,
            layer=OSM_BOUNDARY_LAYER,
            output_dir=comparison_directory,
        )
    except BoundaryValidationError as exc:
        raise OSMBoundaryError(str(exc)) from exc

    working_boundary_path = Path(boundary_report.output_file)
    variant_summaries: list[GridVariantSummary] = []

    for cell_size_m in cell_sizes_m:
        size_label = f"{cell_size_m:g}m"
        variant_directory = comparison_directory / f"grid_{size_label}"
        try:
            grid_report = build_grid(
                working_boundary_path,
                manual_cell_size_m=cell_size_m,
                output_dir=variant_directory,
            )
        except GridValidationError as exc:
            raise OSMBoundaryError(str(exc)) from exc

        grid_path = Path(grid_report.grid_file)
        try:
            grid_data = gpd.read_file(grid_path, layer="grid", engine="pyogrio")
        except Exception as exc:
            raise OSMBoundaryError(
                f"Не удалось прочитать построенную сетку {cell_size_m:g} м: {exc}"
            ) from exc

        total_inside_area = float(grid_data["inside_area_m2"].sum())
        boundary_inside_area = float(
            grid_data.loc[grid_data["is_boundary"], "inside_area_m2"].sum()
        )
        boundary_territory_share = (
            0.0 if total_inside_area <= 0 else boundary_inside_area / total_inside_area
        )

        map_path = comparison_directory / f"grid_{size_label}.png"
        _save_grid_map(
            grid_path,
            working_boundary_path,
            cell_size_m,
            map_path,
        )
        variant_summaries.append(
            GridVariantSummary(
                cell_size_m=cell_size_m,
                cell_count=grid_report.saved_cell_count,
                boundary_cell_count=grid_report.boundary_cell_count,
                territory_share_in_boundary_cells=round(
                    boundary_territory_share,
                    6,
                ),
                grid_file=str(grid_path.resolve()),
                grid_report_file=str(
                    (variant_directory / "grid_report.json").resolve()
                ),
                map_file=str(map_path.resolve()),
            )
        )

    report_path = comparison_directory / "osm_grid_comparison.json"
    warning = (
        "Граница OpenStreetMap может не совпадать с официальной "
        "административной границей. Перед научными выводами её нужно сверить "
        "с официальным источником."
    )
    report = OSMGridComparisonReport(
        source_boundary_file=str(source_path.resolve()),
        working_boundary_file=str(working_boundary_path.resolve()),
        territory_area_sq_km=boundary_report.area_sq_km,
        osm_attribution=OSM_ATTRIBUTION,
        warning=warning,
        variants=[asdict(summary) for summary in variant_summaries],
        report_file=str(report_path.resolve()),
    )

    # Сохраняем сводку двух вариантов рядом с картами.
    report_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report

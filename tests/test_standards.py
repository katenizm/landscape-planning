"""Автоматическая проверка нормативной оценки ячеек.

Тесты создают временную рабочую границу, квадратную сетку и искусственные
нормативные зоны. Проверяются обособленный контур, пересечение границы ячейки,
приоритет наложений, разделение мультиполигона и непокрытая территория.
Настоящие геоданные не используются.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import MultiPolygon, box

from src.grid import build_grid
from src.standards import run_normative_check


def _prepare_grid(
    temporary_directory: Path,
    territory,
    cell_size_m: float = 500,
) -> tuple[Path, Path]:
    """Создать временную рабочую границу и сетку.

    Параметры:
        temporary_directory: папка одного теста.
        territory: искусственная геометрия территории.
        cell_size_m: сторона ячейки в метрах.
    Возвращает:
        Пути к рабочей границе и сетке.
    Ошибки:
        Ошибка записи или построения означает сбой подготовки теста.
    """

    boundary_path = temporary_directory / "working_boundary.gpkg"
    boundary_data = gpd.GeoDataFrame(
        {"boundary_id": [1]},
        geometry=[territory],
        crs="EPSG:32648",
    )
    boundary_data.to_file(
        boundary_path,
        layer="working_boundary",
        driver="GPKG",
        engine="pyogrio",
    )
    build_grid(
        boundary_path,
        manual_cell_size_m=cell_size_m,
        output_dir=temporary_directory,
    )
    return boundary_path, temporary_directory / "grid.gpkg"


def _write_zones(
    path: Path,
    geometries: list,
    statuses: list[str],
    zone_ids: list[str] | None = None,
) -> None:
    """Записать искусственные нормативные зоны в GeoPackage или GeoJSON.

    Параметры:
        path: путь к временному файлу зон.
        geometries: полигоны или мультиполигоны.
        statuses: нормативные статусы в том же порядке.
        zone_ids: необязательные идентификаторы; по умолчанию создаются Z1, Z2.
    Возвращает:
        Ничего; функция создаёт временный файл нормативных зон.
    Ошибки:
        Ошибка записи означает сбой подготовки тестовых данных.
    """

    identifiers = zone_ids or [f"Z{number}" for number in range(1, len(geometries) + 1)]
    zones_data = gpd.GeoDataFrame(
        {
            "zone_id": identifiers,
            "status_code": statuses,
            "source": [f"Источник {zone_id}" for zone_id in identifiers],
        },
        geometry=geometries,
        crs="EPSG:32648",
    )
    if path.suffix.lower() == ".gpkg":
        zones_data.to_file(
            path,
            layer="zones",
            driver="GPKG",
            engine="pyogrio",
        )
    else:
        zones_data.to_file(path, driver="GeoJSON", engine="pyogrio")


def _read_result(output_directory: Path) -> gpd.GeoDataFrame:
    """Прочитать нормативную сетку одного теста.

    Параметры:
        output_directory: папка, куда нормативный этап сохранил результат.
    Возвращает:
        Нормативную сетку, отсортированную по строкам и столбцам.
    Ошибки:
        Ошибка чтения означает, что проверяемый этап не сохранил результат.
    """

    return gpd.read_file(
        output_directory / "normative_grid.gpkg",
        layer="normative_grid",
        engine="pyogrio",
    ).sort_values(["row_number", "column_number"])


def test_enclosed_zone_applies_to_whole_cell(tmp_path: Path) -> None:
    """Проверить правило обособленного контура внутри одной ячейки.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяются статус, доля и ссылка на зону.
    Ошибки: тест падает, если маленький внутренний контур не распространяет
        статус на всю расчётную часть своей ячейки.
    """

    boundary_path, grid_path = _prepare_grid(
        tmp_path,
        box(500_000, 5_700_000, 501_000, 5_700_500),
    )
    zones_path = tmp_path / "zones.geojson"
    _write_zones(
        zones_path,
        [box(500_100, 5_700_100, 500_200, 5_700_200)],
        ["prohibited"],
    )

    run_normative_check(
        zones_path,
        zones_layer=None,
        grid_path=grid_path,
        boundary_path=boundary_path,
        output_dir=tmp_path,
    )
    result = _read_result(tmp_path)
    first_cell = result.iloc[0]
    second_cell = result.iloc[1]

    assert first_cell["norm_status"] == "prohibited"
    assert first_cell["prohibited_share"] == pytest.approx(1.0)
    assert first_cell["not_assessed_share"] == pytest.approx(0.0)
    assert json.loads(first_cell["zone_refs"])[0]["zone_id"] == "Z1"
    assert second_cell["norm_status"] == "not_assessed"
    assert second_cell["not_assessed_share"] == pytest.approx(1.0)


def test_crossing_zone_uses_intersection_share(tmp_path: Path) -> None:
    """Проверить долю зоны, пересекающей границу ячейки.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяется половина расчётной площади.
    Ошибки: тест падает, если пересекающий контур ошибочно распространяется на
        всю ячейку или площадь считается не от расчётной части.
    """

    boundary_path, grid_path = _prepare_grid(
        tmp_path,
        box(500_000, 5_700_000, 500_500, 5_700_500),
    )
    zones_path = tmp_path / "zones.gpkg"
    _write_zones(
        zones_path,
        [box(499_900, 5_699_900, 500_250, 5_700_600)],
        ["conditional"],
    )

    run_normative_check(
        zones_path,
        zones_layer="zones",
        grid_path=grid_path,
        boundary_path=boundary_path,
        output_dir=tmp_path,
    )
    cell = _read_result(tmp_path).iloc[0]

    assert cell["norm_status"] == "conditional"
    assert cell["conditional_share"] == pytest.approx(0.5)
    assert cell["not_assessed_share"] == pytest.approx(0.5)


def test_overlaps_follow_priority_and_keep_uncertainty(tmp_path: Path) -> None:
    """Проверить приоритет известных статусов и отдельный unclassified.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяются непересекающиеся известные доли.
    Ошибки: тест падает при двойном подсчёте площади или потере неопределённости.
    """

    boundary_path, grid_path = _prepare_grid(
        tmp_path,
        box(500_000, 5_700_000, 500_500, 5_700_500),
    )
    zones_path = tmp_path / "zones.gpkg"
    _write_zones(
        zones_path,
        [
            box(500_000, 5_700_000, 500_500, 5_700_500),
            box(500_125, 5_699_900, 500_600, 5_700_600),
            box(500_250, 5_699_900, 500_600, 5_700_600),
            box(499_900, 5_699_900, 500_125, 5_700_600),
        ],
        ["allowed", "conditional", "prohibited", "unclassified"],
    )

    run_normative_check(
        zones_path,
        zones_layer="zones",
        grid_path=grid_path,
        boundary_path=boundary_path,
        output_dir=tmp_path,
    )
    cell = _read_result(tmp_path).iloc[0]

    assert cell["norm_status"] == "prohibited"
    assert cell["prohibited_share"] == pytest.approx(0.5)
    assert cell["conditional_share"] == pytest.approx(0.25)
    assert cell["allowed_share"] == pytest.approx(0.25)
    assert cell["unclassified_share"] == pytest.approx(0.25)
    assert cell["not_assessed_share"] == pytest.approx(0.0)
    assert len(json.loads(cell["zone_refs"])) == 4


def test_multipolygon_parts_keep_source_zone_id(tmp_path: Path) -> None:
    """Проверить разделение мультиполигона с сохранением zone_id.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяются два контура одного исходного объекта.
    Ошибки: тест падает, если часть потеряна или связь с исходной зоной нарушена.
    """

    boundary_path, grid_path = _prepare_grid(
        tmp_path,
        box(500_000, 5_700_000, 501_000, 5_700_500),
    )
    zones_path = tmp_path / "zones.gpkg"
    multipolygon = MultiPolygon(
        [
            box(500_100, 5_700_100, 500_200, 5_700_200),
            box(500_600, 5_700_100, 500_700, 5_700_200),
        ]
    )
    _write_zones(
        zones_path,
        [multipolygon],
        ["prohibited"],
        zone_ids=["MULTI-1"],
    )

    report = run_normative_check(
        zones_path,
        zones_layer="zones",
        grid_path=grid_path,
        boundary_path=boundary_path,
        output_dir=tmp_path,
    )
    result = _read_result(tmp_path)

    assert report.input_zone_count == 1
    assert report.contour_count == 2
    assert result["norm_status"].tolist() == ["prohibited", "prohibited"]
    for references_json in result["zone_refs"]:
        assert json.loads(references_json)[0]["zone_id"] == "MULTI-1"


def test_uncovered_cell_is_not_assessed(tmp_path: Path) -> None:
    """Проверить состояние ячейки без нормативного покрытия.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяются not_assessed и пустой список зон.
    Ошибки: тест падает, если отсутствие зоны принимается за allowed.
    """

    boundary_path, grid_path = _prepare_grid(
        tmp_path,
        box(500_000, 5_700_000, 500_500, 5_700_500),
    )
    zones_path = tmp_path / "zones.gpkg"
    _write_zones(
        zones_path,
        [box(510_000, 5_710_000, 510_500, 5_710_500)],
        ["allowed"],
    )

    report = run_normative_check(
        zones_path,
        zones_layer="zones",
        grid_path=grid_path,
        boundary_path=boundary_path,
        output_dir=tmp_path,
    )
    cell = _read_result(tmp_path).iloc[0]

    assert cell["norm_status"] == "not_assessed"
    assert cell["allowed_share"] == pytest.approx(0.0)
    assert cell["not_assessed_share"] == pytest.approx(1.0)
    assert json.loads(cell["zone_refs"]) == []
    assert report.zones_touching_territory_count == 0
    assert report.warnings


def test_restrictions_registry_sends_uncovered_area_to_landscape_stage(
    tmp_path: Path,
) -> None:
    """Проверить трактовку полного реестра нормативных ограничений.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяется отдельное состояние территории без
        известных ограничений и отсутствие ложного статуса ``allowed``.
    Ошибки: тест падает, если свободная от зон площадь становится
        ``not_assessed`` или юридически разрешённой без основания.
    """

    boundary_path, grid_path = _prepare_grid(
        tmp_path,
        box(500_000, 5_700_000, 500_500, 5_700_500),
    )
    zones_path = tmp_path / "zones.gpkg"
    _write_zones(
        zones_path,
        [box(510_000, 5_710_000, 510_500, 5_710_500)],
        ["conditional"],
    )

    report = run_normative_check(
        zones_path,
        zones_layer="zones",
        grid_path=grid_path,
        boundary_path=boundary_path,
        coverage_mode="restrictions_only",
        output_dir=tmp_path,
    )
    cell = _read_result(tmp_path).iloc[0]

    assert cell["norm_status"] == "no_known_restrictions"
    assert cell["no_known_restrictions_share"] == pytest.approx(1.0)
    assert cell["allowed_share"] == pytest.approx(0.0)
    assert cell["not_assessed_share"] == pytest.approx(0.0)
    assert report.coverage_mode == "restrictions_only"
    assert report.uncovered_area_interpretation == "no_known_restrictions"

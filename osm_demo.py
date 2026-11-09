"""Командный запуск поиска границы в OSM и сравнения двух сеток.

Файл получает название территории и необязательный номер найденного варианта.
Без однозначного выбора он только показывает кандидатов и завершает работу.
После выбора сохраняет новый исходный GeoPackage и строит сетки 500 и 1000 м.
Дополнительный режим выполняет полный сценарный путь на явно искусственных
данных и проверяет готовность настоящих данных Байкальска без сетевого запроса.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

from src.landscape import LandscapeValidationError
from src.osm_boundary import (
    OSMBoundaryError,
    OSMSelectionRequired,
    choose_osm_candidate,
    compare_osm_grid_sizes,
    save_osm_boundary,
    search_osm_boundaries,
)
from src.scenarios import ScenarioValidationError
from src.workflow import (
    run_grid_stage,
    run_landscape_indicators_stage,
    run_normative_stage,
    run_scenario_stage,
)


def _build_parser() -> argparse.ArgumentParser:
    """Описать параметры OSM-демонстрации.

    Параметры: функция не принимает параметров.
    Возвращает: настроенный разборщик командной строки.
    Ошибки: неверный формат параметров объясняет стандартный модуль argparse.
    """

    parser = argparse.ArgumentParser(
        description="Найти границу OSM и сравнить сетки 500 и 1000 метров."
    )
    parser.add_argument("name", help="название исследуемой территории")
    parser.add_argument(
        "--choice",
        type=int,
        help="номер выбранного результата поиска, начиная с 1",
    )
    parser.add_argument(
        "--boundary-output",
        type=Path,
        default=Path("data/input/baikalsk_osm_boundary.gpkg"),
        help="новый GeoPackage для выбранной исходной границы OSM",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/output/osm_comparison"),
        help="папка сеток, карт и сводного отчёта",
    )
    parser.add_argument(
        "--scenario-demo-only",
        action="store_true",
        help=(
            "без интернета выполнить жилищный сценарий на явно искусственном "
            "наборе и проверить наличие настоящих слоёв Байкальска"
        ),
    )
    return parser


def _create_scenario_demo_inputs(
    output_directory: Path,
) -> tuple[Path, Path, Path, Path, Path, Path]:
    """Создать маленький явно искусственный набор для сквозной проверки.

    Параметры:
        output_directory: отдельная папка демонстрационного запуска.
    Возвращает:
        Пути к границе, зонам, DEM, гидрографии, покрову и зданиям.
    Ошибки:
        Ошибки GeoPandas или Pandas означают, что демонстрационные файлы не
        удалось сохранить; они будут показаны пользователю верхним уровнем.

    Эти файлы не изображают Байкальск и сохраняются в ``data/output``, а не в
    папке настоящих входных данных.
    """

    inputs_directory = output_directory / "demo_inputs"
    inputs_directory.mkdir(parents=True, exist_ok=True)
    boundary_path = inputs_directory / "working_boundary.gpkg"
    zones_path = inputs_directory / "normative_zones.gpkg"
    dem_path = inputs_directory / "dem.tif"
    hydrography_path = inputs_directory / "hydrography.gpkg"
    natural_cover_path = inputs_directory / "natural_cover.tif"
    buildings_path = inputs_directory / "buildings.gpkg"

    # Искусственная территория состоит ровно из четырёх квадратов 500 × 500 м.
    territory = box(500_000, 5_700_000, 501_000, 5_701_000)
    boundary = gpd.GeoDataFrame(
        {"boundary_id": ["DEMO_NOT_BAIKALSK"]},
        geometry=[territory],
        crs="EPSG:32648",
    )
    boundary.to_file(
        boundary_path,
        layer="working_boundary",
        driver="GPKG",
        engine="pyogrio",
    )

    # Статусы покрывают каждую ячейку полностью: две разрешены, одна условна,
    # одна запрещена. Так проверяются обе ветви схемы алгоритма.
    zone_geometries = [
        box(500_000, 5_700_000, 500_500, 5_700_500),
        box(500_500, 5_700_000, 501_000, 5_700_500),
        box(500_000, 5_700_500, 500_500, 5_701_000),
        box(500_500, 5_700_500, 501_000, 5_701_000),
    ]
    zones = gpd.GeoDataFrame(
        {
            "zone_id": ["DEMO_A", "DEMO_C", "DEMO_A2", "DEMO_P"],
            "status_code": ["allowed", "conditional", "allowed", "prohibited"],
            "source": ["Искусственный демонстрационный источник"] * 4,
        },
        geometry=zone_geometries,
        crs="EPSG:32648",
    )
    zones.to_file(
        zones_path,
        layer="zones",
        driver="GPKG",
        engine="pyogrio",
    )

    # Искусственная DEM — наклонная поверхность с шагом высоты 10 м на 100 м.
    dem_values = np.tile(np.arange(10, dtype="float32") * 10.0, (10, 1))
    raster_transform = from_origin(500_000, 5_701_000, 100, 100)
    with rasterio.open(
        dem_path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="float32",
        crs="EPSG:32648",
        transform=raster_transform,
        nodata=-9999.0,
    ) as destination:
        destination.write(dem_values, 1)

    # Класс 1 обозначает искусственный природный покров, класс 2 — иной.
    cover_values = np.full((10, 10), 2, dtype="int16")
    cover_values[:, :3] = 1
    cover_values[:7, 3:5] = 1
    cover_values[:8, 5:8] = 1
    with rasterio.open(
        natural_cover_path,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="int16",
        crs="EPSG:32648",
        transform=raster_transform,
        nodata=-1,
    ) as destination:
        destination.write(cover_values, 1)

    # Линия гидрографии и два здания позволяют вычислить реальные расстояния.
    hydrography = gpd.GeoDataFrame(
        {"demo_note": ["ИСКУССТВЕННАЯ ГИДРОГРАФИЯ"]},
        geometry=[LineString([(499_900, 5_700_250), (501_100, 5_700_250)])],
        crs="EPSG:32648",
    )
    hydrography.to_file(
        hydrography_path,
        layer="hydrography",
        driver="GPKG",
        engine="pyogrio",
    )
    buildings = gpd.GeoDataFrame(
        {"demo_note": ["ИСКУССТВЕННОЕ ЗДАНИЕ 1", "ИСКУССТВЕННОЕ ЗДАНИЕ 2"]},
        geometry=[
            box(500_050, 5_700_050, 500_150, 5_700_150),
            box(500_800, 5_700_750, 500_900, 5_700_850),
        ],
        crs="EPSG:32648",
    )
    buildings.to_file(
        buildings_path,
        layer="buildings",
        driver="GPKG",
        engine="pyogrio",
    )
    return (
        boundary_path,
        zones_path,
        dem_path,
        hydrography_path,
        natural_cover_path,
        buildings_path,
    )


def _write_baikalsk_readiness(output_directory: Path) -> Path:
    """Проверить наличие слоёв, нужных для настоящего сценария Байкальска.

    Параметры:
        output_directory: папка демонстрационных результатов.
    Возвращает:
        Путь к JSON-отчёту готовности.
    Ошибки:
        ``OSError``, если отчёт невозможно сохранить.
    """

    expected_inputs = {
        "boundary": Path("data/input/baikalsk_osm_boundary.gpkg"),
        "scenario_normative_zones": Path("data/input/normative_zones.gpkg"),
        "digital_elevation_model": Path("data/input/dem.tif"),
        "hydrography": Path("data/input/hydrography.gpkg"),
        "classified_natural_cover": Path("data/input/natural_cover.tif"),
        "existing_buildings": Path("data/input/buildings.gpkg"),
    }
    inputs = {
        name: {"path": str(path), "found": path.is_file()}
        for name, path in expected_inputs.items()
    }
    missing = [name for name, item in inputs.items() if not item["found"]]
    report = {
        "territory": "Байкальское городское поселение",
        "ready_for_full_real_scenario": not missing,
        "inputs": inputs,
        "missing_inputs": missing,
        "next_working_step": (
            "Можно запускать подготовку четырёх показателей."
            if not missing
            else "Добавить перечисленные настоящие слои; искусственными данными они не заменены."
        ),
    }
    report_path = output_directory / "baikalsk_scenario_readiness.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return report_path


def _run_scenario_demo(output_directory: Path) -> None:
    """Выполнить нормативный и ландшафтный путь на искусственных данных.

    Параметры:
        output_directory: корневая папка обычной OSM-демонстрации.
    Возвращает:
        Ничего; функция сохраняет результаты и печатает краткую сводку.
    Ошибки:
        Передаёт ошибки создания данных и готовых модулей верхнему уровню.
    """

    scenario_directory = output_directory / "scenario_demo"
    (
        boundary_path,
        zones_path,
        dem_path,
        hydrography_path,
        natural_cover_path,
        buildings_path,
    ) = _create_scenario_demo_inputs(scenario_directory)
    grid_directory = scenario_directory / "grid_stage"
    normative_directory = scenario_directory / "normative_stage"
    landscape_directory = scenario_directory / "landscape_stage"
    result_directory = scenario_directory / "result"

    grid_report = run_grid_stage(
        boundary_path,
        manual_cell_size_m=500.0,
        output_dir=grid_directory,
    )
    normative_report = run_normative_stage(
        zones_path,
        zones_layer="zones",
        grid_path=grid_report.grid_file,
        boundary_path=boundary_path,
        output_dir=normative_directory,
    )
    landscape_report = run_landscape_indicators_stage(
        normative_report.output_file,
        boundary_path,
        dem_path,
        hydrography_path,
        natural_cover_path,
        buildings_path,
        natural_class_values=[1],
        hydrography_layer="hydrography",
        buildings_layer="buildings",
        output_dir=landscape_directory,
    )
    scenario_report = run_scenario_stage(
        normative_report.output_file,
        landscape_report.csv_file,
        scenario_code="residential",
        output_dir=result_directory,
    )
    readiness_path = _write_baikalsk_readiness(scenario_directory)

    print("Сквозной демонстрационный запуск завершён.")
    print("Важно: геометрии и четыре показателя искусственные; это не Байкальск.")
    print(f"Сценарий: {scenario_report.scenario_name}")
    print(f"Всего ячеек: {scenario_report.total_cell_count}")
    print(f"Рассчитано допустимых ячеек: {scenario_report.calculated_cell_count}")
    print(f"Исключено нормативно: {scenario_report.excluded_cell_count}")
    print(f"Показатели из исходных слоёв: {landscape_report.csv_file}")
    for mode, count in scenario_report.recommended_mode_counts.items():
        print(f"- {mode}: {count}")
    print(f"Карта: {scenario_report.map_file}")
    print(f"Таблица: {scenario_report.csv_file}")
    print(f"Отчёт готовности Байкальска: {readiness_path.resolve()}")


def _print_candidates(candidates) -> None:
    """Показать найденные варианты понятным списком.

    Параметры:
        candidates: кандидаты, полученные от Nominatim.
    Возвращает:
        Ничего; функция печатает название, тип и административный уровень.
    Ошибки:
        Самостоятельно ошибок не создаёт.
    """

    print("Найденные варианты административной границы:")
    for number, candidate in enumerate(candidates, start=1):
        admin_level = candidate.admin_level or "не указан"
        print(f"{number}. {candidate.display_name}")
        print(
            "   Тип OSM: "
            f"{candidate.osm_type}; тип объекта: {candidate.object_type}; "
            f"admin_level: {admin_level}; идентификатор: {candidate.osm_id}"
        )


def main() -> int:
    """Выполнить поиск и, после выбора, сравнить две сетки.

    Параметры: функция читает командную строку.
    Возвращает: 0 при полном успехе, 2 при необходимости выбора, 1 при ошибке.
    Ошибки: сетевые и географические ошибки показываются простым русским текстом.
    """

    arguments = _build_parser().parse_args()
    if arguments.scenario_demo_only:
        try:
            _run_scenario_demo(arguments.output_dir)
        except (
            OSMBoundaryError,
            LandscapeValidationError,
            ScenarioValidationError,
            OSError,
            ValueError,
        ) as exc:
            print(f"Ошибка демонстрационного сценария: {exc}", file=sys.stderr)
            return 1
        return 0

    try:
        candidates = search_osm_boundaries(arguments.name)
        _print_candidates(candidates)
        selected_candidate = choose_osm_candidate(candidates, arguments.choice)
        saved_boundary = save_osm_boundary(
            selected_candidate,
            arguments.boundary_output,
        )
        comparison = compare_osm_grid_sizes(
            saved_boundary,
            output_dir=arguments.output_dir,
        )
    except OSMSelectionRequired as exc:
        print(f"Требуется выбор: {exc}")
        print("Повторите команду и добавьте, например, --choice 1.")
        return 2
    except OSMBoundaryError as exc:
        print(f"Ошибка OSM: {exc}", file=sys.stderr)
        return 1

    print(f"Выбрана граница: {selected_candidate.display_name}")
    print(f"Исходный файл OSM: {saved_boundary}")
    print(f"Площадь после проверки: {comparison.territory_area_sq_km:.6f} км²")
    for variant in comparison.variants:
        print(
            f"Сетка {variant['cell_size_m']:g} м: "
            f"{variant['cell_count']} ячеек; доля территории в граничных "
            f"ячейках — {variant['territory_share_in_boundary_cells']:.2%}"
        )
        print(f"Карта: {variant['map_file']}")
    print(f"Предупреждение: {comparison.warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

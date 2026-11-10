"""Автоматические проверки пробного сценарного пути.

Тесты получают маленькую искусственную территорию, нормативные зоны и четыре
готовых показателя. Они проверяют порядок «нормативный допуск → чувствительность
→ совмещение», демонстрационную нормализацию НИР-2 и сохранение карты с таблицей.
Настоящие данные Байкальска и интернет не используются.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box

from src.grid import build_grid
from src.scenarios import run_scenario_assessment
from src.standards import run_normative_check


def _prepare_scenario_inputs(temporary_directory: Path) -> tuple[Path, Path]:
    """Создать нормативную сетку и таблицу показателей для одного теста.

    Параметры:
        temporary_directory: временная папка Pytest.
    Возвращает:
        Пути к нормативной сетке и CSV четырёх показателей.
    Ошибки:
        Ошибка записи или готового этапа означает сбой подготовки теста.
    """

    boundary_path = temporary_directory / "working_boundary.gpkg"
    boundary = gpd.GeoDataFrame(
        {"boundary_id": [1]},
        geometry=[box(500_000, 5_700_000, 501_000, 5_701_000)],
        crs="EPSG:32648",
    )
    boundary.to_file(
        boundary_path,
        layer="working_boundary",
        driver="GPKG",
        engine="pyogrio",
    )
    grid_directory = temporary_directory / "grid"
    grid_report = build_grid(
        boundary_path,
        manual_cell_size_m=500,
        output_dir=grid_directory,
    )

    zones_path = temporary_directory / "zones.gpkg"
    zones = gpd.GeoDataFrame(
        {
            "zone_id": ["A1", "C1", "A2", "P1"],
            "status_code": ["allowed", "conditional", "allowed", "prohibited"],
            "source": ["Искусственный тест"] * 4,
        },
        geometry=[
            box(500_000, 5_700_000, 500_500, 5_700_500),
            box(500_500, 5_700_000, 501_000, 5_700_500),
            box(500_000, 5_700_500, 500_500, 5_701_000),
            box(500_500, 5_700_500, 501_000, 5_701_000),
        ],
        crs="EPSG:32648",
    )
    zones.to_file(
        zones_path,
        layer="zones",
        driver="GPKG",
        engine="pyogrio",
    )
    normative_directory = temporary_directory / "normative"
    normative_report = run_normative_check(
        zones_path,
        zones_layer="zones",
        grid_path=grid_report.grid_file,
        boundary_path=boundary_path,
        output_dir=normative_directory,
    )

    indicators_path = temporary_directory / "indicators.csv"
    pd.DataFrame(
        {
            "cell_id": [
                "r000001_c000001",
                "r000001_c000002",
                "r000002_c000001",
                "r000002_c000002",
            ],
            "slope_degrees": [2.0, 8.0, 14.0, 18.0],
            "hydro_distance_m": [900.0, 600.0, 300.0, 100.0],
            "natural_cover_share": [0.1, 0.4, 0.7, 0.9],
            "development_distance_m": [100.0, 400.0, 700.0, 900.0],
        }
    ).to_csv(indicators_path, index=False)
    return Path(normative_report.output_file), indicators_path


def test_full_residential_path_calculates_only_permitted_cells(tmp_path: Path) -> None:
    """Проверить нормативное ветвление до расчёта чувствительности.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяются три рассчитанные и одна исключённая ячейка.
    Ошибки: тест падает, если запрещённая ячейка получает сценарный индекс.
    """

    normative_path, indicators_path = _prepare_scenario_inputs(tmp_path)
    report = run_scenario_assessment(
        normative_path,
        indicators_path,
        scenario_code="residential",
        output_dir=tmp_path / "result",
    )
    result = gpd.read_file(report.output_file, layer="scenario_grid", engine="pyogrio")
    prohibited = result.loc[result["norm_status"] == "prohibited"].iloc[0]

    assert report.calculated_cell_count == 3
    assert report.excluded_cell_count == 1
    assert pd.isna(prohibited["sensitivity_index"])
    assert prohibited["recommended_mode"] == "scenario_excluded"


def test_demo_normalization_and_normative_combination(tmp_path: Path) -> None:
    """Проверить четыре критерия и усиление режима статусом conditional.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяются индексы 0,1, 0,4 и 0,7.
    Ошибки: тест падает при неверной нормализации, весах или совмещении.
    """

    normative_path, indicators_path = _prepare_scenario_inputs(tmp_path)
    report = run_scenario_assessment(
        normative_path,
        indicators_path,
        scenario_code="residential",
        output_dir=tmp_path / "result",
    )
    result = gpd.read_file(report.output_file, layer="scenario_grid", engine="pyogrio")
    result = result.set_index("cell_id")

    first = result.loc["r000001_c000001"]
    conditional = result.loc["r000001_c000002"]
    third = result.loc["r000002_c000001"]
    assert first["sensitivity_index"] == pytest.approx(0.1)
    assert first["recommended_mode"] == "intensive_development"
    assert conditional["sensitivity_index"] == pytest.approx(0.4)
    assert conditional["landscape_mode"] == "extensive_development"
    assert conditional["recommended_mode"] == "limited_development"
    assert third["sensitivity_index"] == pytest.approx(0.7)
    assert third["recommended_mode"] == "limited_development"


def test_scenario_outputs_include_map_table_and_report(tmp_path: Path) -> None:
    """Проверить сохранение всех наглядных результатов сценария.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяются GeoPackage, CSV, JSON и PNG.
    Ошибки: тест падает, если хотя бы один результат не создан или пуст.
    """

    normative_path, indicators_path = _prepare_scenario_inputs(tmp_path)
    report = run_scenario_assessment(
        normative_path,
        indicators_path,
        output_dir=tmp_path / "result",
    )

    for output_path in [
        report.output_file,
        report.csv_file,
        report.report_file,
        report.map_file,
    ]:
        path = Path(output_path)
        assert path.is_file()
        assert path.stat().st_size > 0


def test_area_without_known_restrictions_uses_landscape_class(
    tmp_path: Path,
) -> None:
    """Проверить переход свободной от известных ограничений ячейки к сценарию.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяются расчёт индекса и сохранение исходного
        ландшафтного режима без нормативного усиления.
    Ошибки: тест падает, если состояние ``no_known_restrictions`` блокирует
        расчёт или ошибочно превращается в нормативное ``allowed``.
    """

    normative_path, indicators_path = _prepare_scenario_inputs(tmp_path)
    normative = gpd.read_file(
        normative_path,
        layer="normative_grid",
        engine="pyogrio",
    )
    first_index = normative.index[0]
    normative.at[first_index, "norm_status"] = "no_known_restrictions"
    normative.at[first_index, "allowed_share"] = 0.0
    normative.at[first_index, "not_assessed_share"] = 0.0
    normative.to_file(
        normative_path,
        layer="normative_grid",
        driver="GPKG",
        engine="pyogrio",
    )

    report = run_scenario_assessment(
        normative_path,
        indicators_path,
        scenario_code="residential",
        output_dir=tmp_path / "result_no_restrictions",
    )
    result = gpd.read_file(
        report.output_file,
        layer="scenario_grid",
        engine="pyogrio",
    ).set_index("cell_id")
    first = result.loc["r000001_c000001"]

    assert first["scenario_data_status"] == "calculated"
    assert first["landscape_mode"] == "intensive_development"
    assert first["recommended_mode"] == "intensive_development"

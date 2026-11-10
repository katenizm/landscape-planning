"""Автоматические проверки подготовки четырёх ландшафтных показателей.

Тесты создают временные DEM, гидрографию, классифицированный покров и здания.
Проверяются крутизна, два расстояния, доля природного покрова, нормативное
исключение и неполные растровые данные. Настоящие данные не используются.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, box

from src.grid import build_grid
from src.landscape import _permitted, prepare_landscape_indicators
from src.standards import run_normative_check


def _write_raster(
    path: Path,
    values: np.ndarray,
    *,
    nodata: float,
) -> None:
    """Записать временный одноканальный GeoTIFF.

    Параметры:
        path: путь к новому растру.
        values: двумерный массив DEM или классов.
        nodata: значение отсутствующих данных.
    Возвращает: ничего; создаёт тестовый GeoTIFF.
    Ошибки: ошибка Rasterio означает сбой подготовки теста.
    """

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype=str(values.dtype),
        crs="EPSG:32648",
        transform=from_origin(500_000, 5_700_100, 10, 10),
        nodata=nodata,
    ) as destination:
        destination.write(values, 1)


def test_area_without_known_restrictions_is_permitted_for_indicators() -> None:
    """Проверить допуск ячейки без известных нормативных ограничений.

    Параметры: функция не принимает параметры.
    Возвращает: ничего; проверяется нормативная ветка перед показателями.
    Ошибки: тест падает, если отсутствие известных ограничений ошибочно
        блокирует расчёт ландшафтной чувствительности.
    """

    row = {
        "norm_status": "no_known_restrictions",
        "prohibited_share": 0.0,
        "unclassified_share": 0.0,
        "not_assessed_share": 0.0,
    }

    assert _permitted(row)


def _prepare_inputs(
    temporary_directory: Path,
    statuses: tuple[str, str] = ("allowed", "allowed"),
    *,
    nodata_in_first_cover_cell: bool = False,
) -> dict[str, Path]:
    """Создать два квадрата и все тематические слои.

    Параметры:
        temporary_directory: временная папка Pytest.
        statuses: нормативные статусы двух ячеек.
        nodata_in_first_cover_cell: заменить первый класс на NoData.
    Возвращает:
        Пути ко всем подготовленным файлам.
    Ошибки: сбой записи или готового этапа означает ошибку подготовки теста.
    """

    boundary_path = temporary_directory / "working_boundary.gpkg"
    boundary = gpd.GeoDataFrame(
        {"boundary_id": [1]},
        geometry=[box(500_000, 5_700_000, 500_200, 5_700_100)],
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
        manual_cell_size_m=100,
        output_dir=grid_directory,
    )

    zones_path = temporary_directory / "zones.gpkg"
    zones = gpd.GeoDataFrame(
        {
            "zone_id": ["Z1", "Z2"],
            "status_code": list(statuses),
            "source": ["Искусственный тест", "Искусственный тест"],
        },
        geometry=[
            box(500_000, 5_700_000, 500_100, 5_700_100),
            box(500_100, 5_700_000, 500_200, 5_700_100),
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

    dem_path = temporary_directory / "dem.tif"
    horizontal = np.arange(20, dtype="float32")
    dem_values = np.tile(horizontal, (10, 1))
    _write_raster(dem_path, dem_values, nodata=-9999.0)

    cover_path = temporary_directory / "cover.tif"
    cover_values = np.full((10, 20), 2, dtype="int16")
    cover_values[:, :10] = 1
    if nodata_in_first_cover_cell:
        cover_values[:, :10] = -1
    _write_raster(cover_path, cover_values, nodata=-1)

    hydrography_path = temporary_directory / "hydrography.gpkg"
    hydrography = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[LineString([(500_050, 5_699_950), (500_050, 5_700_150)])],
        crs="EPSG:32648",
    )
    hydrography.to_file(
        hydrography_path,
        layer="hydrography",
        driver="GPKG",
        engine="pyogrio",
    )

    buildings_path = temporary_directory / "buildings.gpkg"
    buildings = gpd.GeoDataFrame(
        {"id": [1]},
        geometry=[box(500_150, 5_700_040, 500_160, 5_700_060)],
        crs="EPSG:32648",
    )
    buildings.to_file(
        buildings_path,
        layer="buildings",
        driver="GPKG",
        engine="pyogrio",
    )
    return {
        "boundary": boundary_path,
        "normative": Path(normative_report.output_file),
        "dem": dem_path,
        "hydrography": hydrography_path,
        "cover": cover_path,
        "buildings": buildings_path,
    }


def _run_stage(temporary_directory: Path, inputs: dict[str, Path]):
    """Запустить подготовку четырёх показателей для тестового набора.

    Параметры:
        temporary_directory: папка результатов.
        inputs: пути, созданные ``_prepare_inputs``.
    Возвращает:
        Отчёт этапа.
    Ошибки: передаёт ошибку проверяемого модуля в Pytest.
    """

    return prepare_landscape_indicators(
        inputs["normative"],
        inputs["boundary"],
        inputs["dem"],
        inputs["hydrography"],
        inputs["cover"],
        inputs["buildings"],
        natural_class_values=[1],
        hydrography_layer="hydrography",
        buildings_layer="buildings",
        output_dir=temporary_directory / "landscape",
    )


def test_four_indicators_are_calculated_from_source_layers(tmp_path: Path) -> None:
    """Проверить значения всех четырёх показателей.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; сравнивает уклон, расстояния и доли.
    Ошибки: тест падает, если показатель не рассчитан из исходного слоя.
    """

    inputs = _prepare_inputs(tmp_path)
    source_bytes = {name: path.read_bytes() for name, path in inputs.items() if path.is_file()}
    report = _run_stage(tmp_path, inputs)
    result = gpd.read_file(report.output_file, layer="landscape_indicators", engine="pyogrio")
    result = result.sort_values("cell_id").reset_index(drop=True)

    expected_slope = np.degrees(np.arctan(0.1))
    assert result.loc[0, "slope_degrees"] == pytest.approx(expected_slope)
    assert result.loc[1, "slope_degrees"] == pytest.approx(expected_slope)
    assert result.loc[0, "hydro_distance_m"] == pytest.approx(0.0)
    assert result.loc[1, "hydro_distance_m"] == pytest.approx(50.0)
    assert result.loc[0, "natural_cover_share"] == pytest.approx(1.0)
    assert result.loc[1, "natural_cover_share"] == pytest.approx(0.0)
    assert result.loc[0, "development_distance_m"] == pytest.approx(50.0)
    assert result.loc[1, "development_distance_m"] == pytest.approx(0.0)
    for name, original_bytes in source_bytes.items():
        assert inputs[name].read_bytes() == original_bytes


def test_normatively_prohibited_cell_is_not_calculated(tmp_path: Path) -> None:
    """Проверить исключение запрещённой ячейки до четырёх критериев.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяет пустые показатели запрещённой ячейки.
    Ошибки: тест падает, если нормативный запрет проигнорирован.
    """

    inputs = _prepare_inputs(tmp_path, statuses=("allowed", "prohibited"))
    report = _run_stage(tmp_path, inputs)
    result = gpd.read_file(report.output_file, layer="landscape_indicators", engine="pyogrio")
    prohibited = result.sort_values("cell_id").iloc[1]

    assert report.normatively_permitted_cell_count == 1
    assert prohibited["landscape_input_status"] == "not_normatively_permitted"
    assert np.isnan(prohibited["slope_degrees"])


def test_missing_cover_pixels_are_reported_not_filled(tmp_path: Path) -> None:
    """Проверить неполные классифицированные данные без подстановки значений.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяет статус и пустую долю покрова.
    Ошибки: тест падает, если NoData превращён в нулевую природную долю.
    """

    inputs = _prepare_inputs(tmp_path, nodata_in_first_cover_cell=True)
    report = _run_stage(tmp_path, inputs)
    result = gpd.read_file(report.output_file, layer="landscape_indicators", engine="pyogrio")
    first = result.sort_values("cell_id").iloc[0]

    assert report.cells_with_incomplete_landscape_data == 1
    assert first["landscape_input_status"] == "incomplete_raster_data"
    assert np.isnan(first["natural_cover_share"])
    assert first["natural_cover_valid_share"] == pytest.approx(0.0)


def test_partial_cover_raster_counts_uncovered_cell_as_missing(tmp_path: Path) -> None:
    """Проверить учёт части ячейки за пределами классифицированного растра.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяет нулевое покрытие второй ячейки.
    Ошибки: тест падает, если граница растра ошибочно считается полным покрытием.
    """

    inputs = _prepare_inputs(tmp_path)
    partial_cover = np.ones((10, 10), dtype="int16")
    _write_raster(inputs["cover"], partial_cover, nodata=-1)
    report = _run_stage(tmp_path, inputs)
    result = gpd.read_file(report.output_file, layer="landscape_indicators", engine="pyogrio")
    second = result.sort_values("cell_id").iloc[1]

    assert report.cells_with_incomplete_landscape_data == 1
    assert second["natural_cover_valid_share"] == pytest.approx(0.0)
    assert np.isnan(second["natural_cover_share"])

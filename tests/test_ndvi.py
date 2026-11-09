"""Автоматические тесты обработки подготовленного NDVI.

Тесты создают небольшую квадратную территорию, сетку и искусственные GeoTIFF во
временной папке. Проверяются полное покрытие, NoData, частичный растр, значения
вне диапазона, недостаточное разрешение и преобразование системы координат.
Настоящие спутниковые данные не используются.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
from pyproj import Transformer
import pytest
import rasterio
from rasterio.transform import from_bounds, from_origin
from shapely.geometry import box

from src.grid import build_grid
from src.ndvi import process_ndvi


def _prepare_grid(temporary_directory: Path) -> tuple[Path, Path]:
    """Создать территорию 100 × 100 метров и одну ячейку.

    Параметры:
        temporary_directory: временная папка одного теста.
    Возвращает:
        Пути к рабочей границе и квадратной сетке.
    Ошибки:
        Ошибка записи означает сбой подготовки теста.
    """

    boundary_path = temporary_directory / "working_boundary.gpkg"
    boundary_data = gpd.GeoDataFrame(
        {"boundary_id": [1]},
        geometry=[box(500_000, 5_700_000, 500_100, 5_700_100)],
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
        manual_cell_size_m=100,
        output_dir=temporary_directory,
    )
    return boundary_path, temporary_directory / "grid.gpkg"


def _write_raster(
    path: Path,
    values: np.ndarray,
    transform,
    *,
    crs: str = "EPSG:32648",
    nodata: float = -9999.0,
) -> None:
    """Записать одноканальный временный GeoTIFF.

    Параметры:
        path: путь к временному файлу.
        values: двумерный массив NDVI.
        transform: географическая привязка растра.
        crs: система координат.
        nodata: значение отсутствующих данных.
    Возвращает:
        Ничего; функция создаёт GeoTIFF.
    Ошибки:
        Ошибка записи означает сбой подготовки тестовых данных.
    """

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as destination:
        destination.write(values.astype("float32"), 1)


def _read_ndvi_cell(output_directory: Path):
    """Прочитать единственную ячейку NDVI-результата.

    Параметры:
        output_directory: папка результата одного теста.
    Возвращает:
        Первую строку слоя ``ndvi_grid``.
    Ошибки:
        Ошибка чтения означает, что тестируемый этап не сохранил результат.
    """

    result = gpd.read_file(
        output_directory / "ndvi_grid.gpkg",
        layer="ndvi_grid",
        engine="pyogrio",
    )
    return result.iloc[0]


def test_full_raster_produces_complete_statistics(tmp_path: Path) -> None:
    """Проверить полностью покрывающий растр без пропусков.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяются статистика, количество и две проверки.
    Ошибки: тест падает, если полный растр признан недостаточным.
    """

    boundary_path, grid_path = _prepare_grid(tmp_path)
    raster_path = tmp_path / "full.tif"
    values = np.full((10, 10), 0.4, dtype="float32")
    _write_raster(
        raster_path,
        values,
        from_origin(500_000, 5_700_100, 10, 10),
    )
    source_bytes_before = raster_path.read_bytes()

    report = process_ndvi(
        raster_path,
        grid_path=grid_path,
        boundary_path=boundary_path,
        output_dir=tmp_path / "output",
    )
    cell = _read_ndvi_cell(tmp_path / "output")

    assert cell["ndvi_mean"] == pytest.approx(0.4)
    assert cell["ndvi_min"] == pytest.approx(0.4)
    assert cell["ndvi_max"] == pytest.approx(0.4)
    assert cell["ndvi_total_count"] == 100
    assert cell["ndvi_valid_count"] == 100
    assert cell["ndvi_valid_share"] == pytest.approx(1.0)
    assert not bool(cell["insufficient_ndvi_data"])
    assert bool(cell["ndvi_resolution_ok"])
    assert report.insufficient_data_cell_count == 0
    assert raster_path.read_bytes() == source_bytes_before


def test_nodata_reduces_valid_share(tmp_path: Path) -> None:
    """Проверить исключение NoData и отметку недостаточности.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяется доля 75% при пороге 80%.
    Ошибки: тест падает, если NoData попадает в статистику.
    """

    boundary_path, grid_path = _prepare_grid(tmp_path)
    raster_path = tmp_path / "nodata.tif"
    values = np.full((10, 10), 0.5, dtype="float32")
    values[:5, :5] = -9999.0
    _write_raster(
        raster_path,
        values,
        from_origin(500_000, 5_700_100, 10, 10),
    )

    process_ndvi(
        raster_path,
        grid_path=grid_path,
        boundary_path=boundary_path,
        output_dir=tmp_path / "output",
    )
    cell = _read_ndvi_cell(tmp_path / "output")

    assert cell["ndvi_valid_count"] == 75
    assert cell["ndvi_valid_share"] == pytest.approx(0.75)
    assert bool(cell["insufficient_ndvi_data"])
    assert cell["ndvi_mean"] == pytest.approx(0.5)


def test_partial_raster_counts_uncovered_pixels_as_missing(tmp_path: Path) -> None:
    """Проверить частичное покрытие расчётной части ячейки.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяется 50 действительных центров из 100.
    Ошибки: тест падает, если область за краем растра не считается отсутствующей.
    """

    boundary_path, grid_path = _prepare_grid(tmp_path)
    raster_path = tmp_path / "partial.tif"
    values = np.full((10, 5), 0.3, dtype="float32")
    _write_raster(
        raster_path,
        values,
        from_origin(500_000, 5_700_100, 10, 10),
    )

    process_ndvi(
        raster_path,
        grid_path=grid_path,
        boundary_path=boundary_path,
        output_dir=tmp_path / "output",
    )
    cell = _read_ndvi_cell(tmp_path / "output")

    assert cell["ndvi_total_count"] == 100
    assert cell["ndvi_valid_count"] == 50
    assert cell["ndvi_valid_share"] == pytest.approx(0.5)
    assert bool(cell["insufficient_ndvi_data"])


def test_out_of_range_values_are_excluded_and_reported(tmp_path: Path) -> None:
    """Проверить исключение значений за пределами [-1; 1].

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяются счётчик, доля и среднее допустимых значений.
    Ошибки: тест падает, если значение 1.5 участвует в статистике.
    """

    boundary_path, grid_path = _prepare_grid(tmp_path)
    raster_path = tmp_path / "range.tif"
    values = np.full((10, 10), 0.6, dtype="float32")
    values[0, :] = 1.5
    _write_raster(
        raster_path,
        values,
        from_origin(500_000, 5_700_100, 10, 10),
    )

    report = process_ndvi(
        raster_path,
        grid_path=grid_path,
        boundary_path=boundary_path,
        output_dir=tmp_path / "output",
    )
    cell = _read_ndvi_cell(tmp_path / "output")

    assert cell["ndvi_out_of_range_count"] == 10
    assert cell["ndvi_valid_count"] == 90
    assert cell["ndvi_valid_share"] == pytest.approx(0.9)
    assert cell["ndvi_mean"] == pytest.approx(0.6)
    assert report.out_of_range_value_count == 10
    assert report.observed_raw_max == pytest.approx(1.5)
    assert report.warnings


def test_low_resolution_is_separate_from_coverage(tmp_path: Path) -> None:
    """Проверить отдельную оценку пространственного разрешения.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; полный растр 2 × 2 должен иметь достаточное покрытие,
        но не соответствовать рекомендации трёх пикселей по стороне.
    Ошибки: тест падает, если две проверки смешиваются.
    """

    boundary_path, grid_path = _prepare_grid(tmp_path)
    raster_path = tmp_path / "coarse.tif"
    values = np.full((2, 2), 0.2, dtype="float32")
    _write_raster(
        raster_path,
        values,
        from_origin(500_000, 5_700_100, 50, 50),
    )

    report = process_ndvi(
        raster_path,
        grid_path=grid_path,
        boundary_path=boundary_path,
        output_dir=tmp_path / "output",
    )
    cell = _read_ndvi_cell(tmp_path / "output")

    assert cell["ndvi_valid_share"] == pytest.approx(1.0)
    assert not bool(cell["insufficient_ndvi_data"])
    assert cell["ndvi_pixels_per_side_x"] == pytest.approx(2.0)
    assert not bool(cell["ndvi_resolution_ok"])
    assert report.insufficient_data_cell_count == 0
    assert report.insufficient_resolution_cell_count == 1


def test_raster_is_reprojected_in_working_copy(tmp_path: Path) -> None:
    """Проверить виртуальное преобразование растра в систему сетки.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяется отчёт о методе ближайшего соседа.
    Ошибки: тест падает, если различающиеся системы координат не обработаны.
    """

    boundary_path, grid_path = _prepare_grid(tmp_path)
    transformer = Transformer.from_crs("EPSG:32648", "EPSG:4326", always_xy=True)
    west, south = transformer.transform(500_000, 5_700_000)
    east, north = transformer.transform(500_100, 5_700_100)
    raster_path = tmp_path / "geographic.tif"
    values = np.full((10, 10), 0.7, dtype="float32")
    _write_raster(
        raster_path,
        values,
        from_bounds(west, south, east, north, 10, 10),
        crs="EPSG:4326",
    )

    report = process_ndvi(
        raster_path,
        grid_path=grid_path,
        boundary_path=boundary_path,
        output_dir=tmp_path / "output",
    )

    assert report.reprojected_to_grid_crs is True
    assert report.resampling_method == "nearest"
    assert report.original_crs == "EPSG:4326"
    assert report.working_crs == "EPSG:32648"
    assert Path(report.output_file).exists()

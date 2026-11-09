"""Автоматическая проверка этапа построения квадратной сетки.

Файл создаёт небольшие искусственные территории в метрической системе
координат. Тесты проверяют рекомендацию 500 метров, ручной размер,
воспроизводимость и расчёт граничных ячеек. Настоящие геоданные не используются.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import box

from src.grid import build_grid


def _write_working_boundary(path: Path, geometry) -> None:
    """Создать временную рабочую границу для теста.

    Параметры:
        path: путь к временному GeoPackage.
        geometry: искусственный полигон в метрах.
    Возвращает:
        Ничего; функция записывает один слой ``working_boundary``.
    Ошибки:
        Ошибка записи означает, что тестовая среда не создала временный файл.
    """

    boundary_data = gpd.GeoDataFrame(
        {"boundary_id": [1]},
        geometry=[geometry],
        crs="EPSG:32648",
    )
    boundary_data.to_file(
        path,
        layer="working_boundary",
        driver="GPKG",
        engine="pyogrio",
    )


def test_recommended_cell_size_is_used(tmp_path: Path) -> None:
    """Проверить техническую рекомендацию 500 метров.

    Параметры: ``tmp_path`` — временная папка, которую создаёт Pytest.
    Возвращает: ничего; результат проверяется утверждениями ``assert``.
    Ошибки: тест падает, если без ручного значения используется другой размер
        или отчёт не сохраняет правило округления и начало сетки.
    """

    boundary_path = tmp_path / "working_boundary.gpkg"
    _write_working_boundary(
        boundary_path,
        box(500_000, 5_700_000, 501_000, 5_701_000),
    )

    report = build_grid(boundary_path, output_dir=tmp_path / "output")
    custom_report = build_grid(
        boundary_path,
        recommended_cell_size_m=1000,
        output_dir=tmp_path / "custom_output",
    )
    report_data = json.loads(
        (tmp_path / "output" / "grid_report.json").read_text(encoding="utf-8")
    )

    assert report.recommended_cell_size_m == 500
    assert report.used_cell_size_m == 500
    assert report.cell_size_source == "recommended"
    assert report.saved_cell_count == 4
    assert report.rounding_applied is False
    assert report_data["origin_x_m"] == 500_000
    assert report_data["origin_y_m"] == 5_700_000
    assert custom_report.recommended_cell_size_m == 1000
    assert custom_report.used_cell_size_m == 1000
    assert custom_report.saved_cell_count == 1


def test_manual_cell_size_is_used_without_rounding(tmp_path: Path) -> None:
    """Проверить ручной размер без автоматического округления.

    Параметры: ``tmp_path`` — временная папка, которую создаёт Pytest.
    Возвращает: ничего; тест проверяет отчёт и количество квадратов.
    Ошибки: тест падает, если ручной размер заменён рекомендацией или округлён.
    """

    boundary_path = tmp_path / "working_boundary.gpkg"
    _write_working_boundary(
        boundary_path,
        box(500_000, 5_700_000, 501_000, 5_701_000),
    )

    report = build_grid(
        boundary_path,
        manual_cell_size_m=250.5,
        output_dir=tmp_path / "output",
    )

    assert report.manual_cell_size_m == 250.5
    assert report.used_cell_size_m == 250.5
    assert report.cell_size_source == "manual"
    assert report.saved_cell_count > 0
    assert report.rounding_applied is False


def test_grid_is_reproducible(tmp_path: Path) -> None:
    """Проверить одинаковый результат двух запусков с одними параметрами.

    Параметры: ``tmp_path`` — временная папка, которую создаёт Pytest.
    Возвращает: ничего; сравниваются идентификаторы и геометрии ячеек.
    Ошибки: тест падает, если начало, порядок, идентификаторы или квадраты
        отличаются между запусками.
    """

    boundary_path = tmp_path / "working_boundary.gpkg"
    _write_working_boundary(
        boundary_path,
        box(500_125, 5_700_125, 501_125, 5_701_125),
    )

    first_report = build_grid(
        boundary_path,
        manual_cell_size_m=500,
        output_dir=tmp_path / "first",
    )
    second_report = build_grid(
        boundary_path,
        manual_cell_size_m=500,
        output_dir=tmp_path / "second",
    )
    first_grid = gpd.read_file(
        tmp_path / "first" / "grid.gpkg",
        layer="grid",
        engine="pyogrio",
    ).sort_values("cell_id")
    second_grid = gpd.read_file(
        tmp_path / "second" / "grid.gpkg",
        layer="grid",
        engine="pyogrio",
    ).sort_values("cell_id")

    assert first_report.origin_x_m == second_report.origin_x_m
    assert first_report.origin_y_m == second_report.origin_y_m
    assert first_grid["cell_id"].tolist() == second_grid["cell_id"].tolist()
    assert first_grid.geometry.to_wkb().tolist() == second_grid.geometry.to_wkb().tolist()


def test_boundary_cells_keep_full_square_and_inside_area(tmp_path: Path) -> None:
    """Проверить поля площади и признака граничной ячейки.

    Параметры: ``tmp_path`` — временная папка, которую создаёт Pytest.
    Возвращает: ничего; тест проверяет четыре квадрата искусственной территории.
    Ошибки: тест падает, если полный квадрат обрезан, доля рассчитана неверно
        или граничная ячейка не отмечена.
    """

    boundary_path = tmp_path / "working_boundary.gpkg"
    _write_working_boundary(
        boundary_path,
        box(500_000, 5_700_000, 500_750, 5_700_750),
    )

    report = build_grid(
        boundary_path,
        manual_cell_size_m=500,
        output_dir=tmp_path / "output",
    )
    grid_data = gpd.read_file(
        tmp_path / "output" / "grid.gpkg",
        layer="grid",
        engine="pyogrio",
    ).sort_values(["row_number", "column_number"])

    assert report.saved_cell_count == 4
    assert report.boundary_cell_count == 3
    assert grid_data.geometry.area.tolist() == pytest.approx([250_000] * 4)
    assert grid_data["full_area_m2"].tolist() == pytest.approx([250_000] * 4)
    assert grid_data["inside_share"].tolist() == pytest.approx([1.0, 0.5, 0.5, 0.25])
    assert grid_data["is_boundary"].tolist() == [False, True, True, True]

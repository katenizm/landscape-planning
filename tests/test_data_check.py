"""Тесты общей проверки достаточности данных.

Файл создаёт во временной папке маленькие нормативные и NDVI-
слои. Он проверяет готовые, неполные и неопределённые данные,
а также явное разрешение продолжить. В ``data/input`` тесты ничего не записывают.
"""

import json
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

from src.data_check import check_data_quality


def _write_stage_results(
    directory: Path,
    *,
    not_assessed_share: float = 0.0,
    unclassified_share: float = 0.0,
    insufficient_ndvi_data: bool = False,
    ndvi_resolution_ok: bool = True,
) -> tuple[Path, Path]:
    """Создать два согласованных искусственных слоя на одну ячейку.

    Параметры:
        directory: временная папка теста.
        not_assessed_share: доля без нормативной оценки.
        unclassified_share: доля с неопределённым статусом.
        insufficient_ndvi_data: признак NDVI ниже порога.
        ndvi_resolution_ok: результат отдельной проверки разрешения.
    Возвращает: пути к нормативному и NDVI-GeoPackage.
    Ошибки: передаёт ошибку записи GeoPackage, если временная
        папка недоступна.
    """

    geometry = [box(0, 0, 100, 100)]
    normative = gpd.GeoDataFrame(
        {
            "cell_id": ["r000001_c000001"],
            "norm_status": ["allowed"],
            "prohibited_share": [0.0],
            "conditional_share": [0.0],
            "allowed_share": [max(0.0, 1.0 - not_assessed_share)],
            "unclassified_share": [unclassified_share],
            "not_assessed_share": [not_assessed_share],
            "zone_refs": ["[]"],
        },
        geometry=geometry,
        crs="EPSG:32648",
    )
    ndvi = gpd.GeoDataFrame(
        {
            "cell_id": ["r000001_c000001"],
            "ndvi_mean": [0.5],
            "ndvi_min": [0.2],
            "ndvi_max": [0.8],
            "ndvi_total_count": [100],
            "ndvi_valid_count": [50 if insufficient_ndvi_data else 100],
            "ndvi_valid_share": [0.5 if insufficient_ndvi_data else 1.0],
            "insufficient_ndvi_data": [insufficient_ndvi_data],
            "ndvi_out_of_range_count": [0],
            "ndvi_pixels_per_side_x": [4.0],
            "ndvi_pixels_per_side_y": [4.0],
            "ndvi_resolution_ok": [ndvi_resolution_ok],
        },
        geometry=geometry,
        crs="EPSG:32648",
    )
    normative_path = directory / "normative_grid.gpkg"
    ndvi_path = directory / "ndvi_grid.gpkg"
    normative.to_file(
        normative_path,
        layer="normative_grid",
        driver="GPKG",
        engine="pyogrio",
    )
    ndvi.to_file(
        ndvi_path,
        layer="ndvi_grid",
        driver="GPKG",
        engine="pyogrio",
    )
    return normative_path, ndvi_path


def _run_check(tmp_path: Path, **changes):
    """Запустить проверку на одной настраиваемой ячейке.

    Параметры:
        tmp_path: временная папка Pytest.
        changes: именованные настройки искусственных данных.
    Возвращает: отчёт и прочитанную итоговую ячейку.
    Ошибки: передаёт ошибки подготовки теста и проверки данных.
    """

    allow_incomplete = bool(changes.pop("allow_incomplete_data", False))
    normative_path, ndvi_path = _write_stage_results(tmp_path, **changes)
    report = check_data_quality(
        normative_path,
        ndvi_path,
        allow_incomplete_data=allow_incomplete,
        output_dir=tmp_path / "result",
    )
    result = gpd.read_file(
        report.output_file,
        layer="data_quality_grid",
        engine="pyogrio",
    )
    return report, result.iloc[0]


def test_sufficient_data_allows_future_calculation(tmp_path: Path) -> None:
    """Полные данные дают готовность без оговорок и все четыре файла."""

    report, cell = _run_check(tmp_path)

    assert bool(cell["normative_data_sufficient"])
    assert bool(cell["ndvi_data_sufficient"])
    assert not bool(cell["has_unclassified"])
    assert bool(cell["scenario_ready_without_caveats"])
    assert report.scenario_calculation_allowed
    assert json.loads(cell["data_quality_reasons"]) == []
    for path in [report.output_file, report.csv_file, report.map_file, report.report_file]:
        assert Path(path).exists()


def test_insufficient_ndvi_stops_by_default(tmp_path: Path) -> None:
    """NDVI ниже порога сохраняется как причина и не даёт допуска по умолчанию."""

    report, cell = _run_check(tmp_path, insufficient_ndvi_data=True)

    assert not bool(cell["ndvi_data_sufficient"])
    assert not report.scenario_calculation_allowed
    assert "доля действительных пикселей NDVI ниже порога" in json.loads(
        cell["data_quality_reasons"]
    )


def test_not_assessed_is_not_allowed(tmp_path: Path) -> None:
    """Доля not_assessed означает отсутствие оценки, а не разрешающий статус."""

    report, cell = _run_check(tmp_path, not_assessed_share=0.25)

    assert not bool(cell["normative_data_sufficient"])
    assert not bool(cell["scenario_ready_without_caveats"])
    assert not report.scenario_calculation_allowed


def test_unclassified_is_preserved_as_uncertainty(tmp_path: Path) -> None:
    """Unclassified хранится отдельно и мешает расчёту без оговорок."""

    report, cell = _run_check(tmp_path, unclassified_share=0.1)

    assert bool(cell["normative_data_sufficient"])
    assert bool(cell["has_unclassified"])
    assert not bool(cell["scenario_ready_without_caveats"])
    assert not report.scenario_calculation_allowed


def test_explicit_permission_allows_but_does_not_hide_reasons(tmp_path: Path) -> None:
    """Явное разрешение даёт допуск, но не меняет качество и причины ячейки."""

    report, cell = _run_check(
        tmp_path,
        not_assessed_share=0.5,
        insufficient_ndvi_data=True,
        allow_incomplete_data=True,
    )

    assert report.allow_incomplete_data
    assert report.scenario_calculation_allowed
    assert bool(cell["scenario_calculation_allowed"])
    assert not bool(cell["scenario_ready_without_caveats"])
    assert len(json.loads(cell["data_quality_reasons"])) == 2

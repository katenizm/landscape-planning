"""Автоматическая проверка этапа подготовки границы.

Файл получает временную папку от Pytest и создаёт в ней небольшие искусственные
геоданные. Каждый тест запускает подготовку границы и проверяет ожидаемый
результат или ожидаемую ошибку. Файлы из ``data/input`` не используются.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point, Polygon

from src.boundary import BoundaryValidationError, prepare_boundary


def _write_geojson(path: Path, geometries: list, crs: str = "EPSG:4326") -> None:
    """Создать временный GeoJSON для одного теста.

    Параметры:
        path: путь к временному файлу.
        geometries: список искусственных геометрий.
        crs: система координат тестовых геометрий.
    Возвращает:
        Ничего; функция записывает временный файл.
    Ошибки:
        Ошибка записи означает, что тестовая среда не смогла создать GeoJSON.
    """

    frame = gpd.GeoDataFrame(
        {"object_id": range(1, len(geometries) + 1)},
        geometry=geometries,
        crs=crs,
    )
    frame.to_file(path, driver="GeoJSON", engine="pyogrio")


def test_valid_single_polygon(tmp_path: Path) -> None:
    """Проверить успешную обработку одного корректного полигона.

    Параметры: ``tmp_path`` — временная папка, которую создаёт Pytest.
    Возвращает: ничего; успешный тест завершается без сообщения об ошибке.
    Ошибки: тест падает, если отчёт или выходные файлы не соответствуют
        ожидаемому результату.
    """

    source = tmp_path / "boundary.geojson"
    polygon = Polygon(
        [(104.00, 51.80), (104.02, 51.80), (104.02, 51.82), (104.00, 51.82)]
    )
    _write_geojson(source, [polygon])

    report = prepare_boundary(source, output_dir=tmp_path / "output")

    assert report.source_crs == "EPSG:4326"
    assert report.working_crs == "EPSG:32648"
    assert report.feature_count_before_merge == 1
    assert report.area_sq_km > 0
    assert report.geometries_repaired is False
    assert report.warnings == []
    assert (tmp_path / "output" / "working_boundary.gpkg").exists()
    assert (tmp_path / "output" / "boundary_report.json").exists()


def test_multiple_polygons_are_merged(tmp_path: Path) -> None:
    """Проверить объединение нескольких полигонов в одну рабочую границу.

    Параметры: ``tmp_path`` — временная папка, которую создаёт Pytest.
    Возвращает: ничего; результат проверяется утверждениями ``assert``.
    Ошибки: тест падает, если объекты не объединены или нет предупреждения.
    """

    source = tmp_path / "boundary.gpkg"
    polygons = [
        Polygon(
            [(104.00, 51.80), (104.01, 51.80), (104.01, 51.81), (104.00, 51.81)]
        ),
        Polygon(
            [(104.01, 51.80), (104.02, 51.80), (104.02, 51.81), (104.01, 51.81)]
        ),
    ]
    frame = gpd.GeoDataFrame(
        {"object_id": [1, 2]}, geometry=polygons, crs="EPSG:4326"
    )
    frame.to_file(source, layer="municipality", driver="GPKG", engine="pyogrio")

    report = prepare_boundary(
        source,
        layer="municipality",
        output_dir=tmp_path / "output",
    )
    prepared = gpd.read_file(
        tmp_path / "output" / "working_boundary.gpkg",
        layer="working_boundary",
        engine="pyogrio",
    )

    assert report.feature_count_before_merge == 2
    assert len(prepared) == 1
    assert any("объединены" in warning for warning in report.warnings)


def test_repairable_invalid_geometry_is_fixed_in_copy(tmp_path: Path) -> None:
    """Проверить исправление геометрии без изменения исходного файла.

    Параметры: ``tmp_path`` — временная папка, которую создаёт Pytest.
    Возвращает: ничего; тест сравнивает исходную и рабочую геометрии.
    Ошибки: тест падает, если исправление не отмечено, рабочая копия осталась
        некорректной или исходный файл был изменён.
    """

    source = tmp_path / "invalid.geojson"
    bow_tie = Polygon(
        [(104.00, 51.80), (104.02, 51.82), (104.02, 51.80), (104.00, 51.82)]
    )
    assert bow_tie.is_valid is False
    _write_geojson(source, [bow_tie])

    report = prepare_boundary(source, output_dir=tmp_path / "output")
    original = gpd.read_file(source, engine="pyogrio")
    prepared = gpd.read_file(
        tmp_path / "output" / "working_boundary.gpkg",
        layer="working_boundary",
        engine="pyogrio",
    )

    assert report.geometries_repaired is True
    assert report.repaired_feature_count == 1
    assert not bool(original.geometry.is_valid.iloc[0])
    assert bool(prepared.geometry.is_valid.iloc[0])


def test_missing_crs_stops_processing(tmp_path: Path) -> None:
    """Проверить остановку обработки при отсутствии системы координат.

    Параметры: ``tmp_path`` — временная папка, которую создаёт Pytest.
    Возвращает: ничего; ожидаемая ошибка считается успешным результатом теста.
    Ошибки: тест падает, если программа продолжает обработку без системы
        координат или выдаёт непонятное сообщение.
    """

    source = tmp_path / "without_crs.gpkg"
    polygon = Polygon(
        [(104.00, 51.80), (104.02, 51.80), (104.02, 51.82), (104.00, 51.82)]
    )
    frame = gpd.GeoDataFrame({"object_id": [1]}, geometry=[polygon])
    with pytest.warns(UserWarning, match="crs.*was not provided"):
        frame.to_file(source, layer="boundary", driver="GPKG", engine="pyogrio")

    with pytest.raises(BoundaryValidationError, match="система координат"):
        prepare_boundary(
            source,
            layer="boundary",
            output_dir=tmp_path / "output",
        )


def test_unsupported_geometry_type_stops_processing(tmp_path: Path) -> None:
    """Проверить отказ от точечной геометрии вместо границы-полигона.

    Параметры: ``tmp_path`` — временная папка, которую создаёт Pytest.
    Возвращает: ничего; ожидаемая ошибка считается успешным результатом теста.
    Ошибки: тест падает, если точка принимается как граница или сообщение не
        объясняет неподдерживаемый тип геометрии.
    """

    source = tmp_path / "points.geojson"
    _write_geojson(source, [Point(104.00, 51.80)])

    with pytest.raises(BoundaryValidationError, match="неподдерживаемые типы"):
        prepare_boundary(source, output_dir=tmp_path / "output")

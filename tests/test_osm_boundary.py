"""Тесты поиска и обработки OSM-границы без доступа к интернету.

Ответ Nominatim заменяется небольшим заранее заданным GeoJSON. Тесты проверяют
разбор вариантов, обязательный выбор при неоднозначности, сохранение исходного
GeoPackage и создание двух сеток с картами. Реальные данные OSM не загружаются.
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point, Polygon, mapping

from src.osm_boundary import (
    OSMBoundaryCandidate,
    OSMBoundaryError,
    OSMSelectionRequired,
    choose_osm_candidate,
    compare_osm_grid_sizes,
    parse_nominatim_response,
    save_osm_boundary,
    search_osm_boundaries,
)


def _fake_search_response() -> dict:
    """Создать искусственный ответ Nominatim с двумя границами и точкой.

    Параметры: функция не принимает параметров.
    Возвращает: словарь GeoJSON FeatureCollection.
    Ошибки: самостоятельно ошибок не создаёт.
    """

    polygon_one = Polygon(
        [(104.0, 51.8), (104.01, 51.8), (104.01, 51.81), (104.0, 51.81)]
    )
    polygon_two = Polygon(
        [(104.1, 51.8), (104.11, 51.8), (104.11, 51.81), (104.1, 51.81)]
    )
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {
                    "name": "Вариант 1",
                    "display_name": "Вариант 1, Иркутская область, Россия",
                    "osm_type": "relation",
                    "osm_id": 101,
                    "category": "boundary",
                    "type": "administrative",
                    "importance": 0.8,
                    "extratags": {"admin_level": "8"},
                },
                "geometry": mapping(polygon_one),
            },
            {
                "type": "Feature",
                "properties": {
                    "name": "Вариант 2",
                    "display_name": "Вариант 2, Иркутская область, Россия",
                    "osm_type": "relation",
                    "osm_id": 202,
                    "category": "boundary",
                    "type": "administrative",
                    "importance": 0.5,
                    "extratags": {"admin_level": "6"},
                },
                "geometry": mapping(polygon_two),
            },
            {
                "type": "Feature",
                "properties": {
                    "name": "Точка",
                    "display_name": "Точка без границы",
                    "osm_type": "node",
                    "osm_id": 303,
                    "category": "place",
                    "type": "town",
                },
                "geometry": mapping(Point(104.0, 51.8)),
            },
        ],
    }


class _FakeHTTPResponse:
    """Минимальная замена сетевого ответа для одного теста."""

    def __init__(self, response_data: dict) -> None:
        """Сохранить искусственные данные ответа.

        Параметры:
            response_data: словарь, который будет возвращён как JSON.
        Возвращает: ничего; создаётся объект-заглушка.
        Ошибки: самостоятельно ошибок не создаёт.
        """

        self._content = json.dumps(response_data).encode("utf-8")

    def __enter__(self):
        """Открыть заглушку как контекстный менеджер.

        Параметры: используются данные текущего объекта.
        Возвращает: текущую заглушку.
        Ошибки: самостоятельно ошибок не создаёт.
        """

        return self

    def __exit__(self, exception_type, exception, traceback) -> None:
        """Закрыть заглушку после чтения.

        Параметры: сведения о возможной ошибке контекстного менеджера.
        Возвращает: ничего.
        Ошибки: не подавляет ошибки тестируемого кода.
        """

        return None

    def read(self) -> bytes:
        """Вернуть искусственный ответ в байтах.

        Параметры: функция не принимает параметров.
        Возвращает: JSON, закодированный как UTF-8.
        Ошибки: самостоятельно ошибок не создаёт.
        """

        return self._content


def test_search_parses_candidates_without_internet() -> None:
    """Проверить поиск через сетевую заглушку.

    Параметры: тест не принимает параметров.
    Возвращает: ничего; проверяются запрос и два полигональных результата.
    Ошибки: тест падает при реальном сетевом обращении или неверном разборе.
    """

    requested_urls: list[str] = []

    def fake_open(request, timeout):
        """Записать адрес и вернуть искусственный ответ.

        Параметры: объект запроса и время ожидания.
        Возвращает: ``_FakeHTTPResponse``.
        Ошибки: самостоятельно ошибок не создаёт.
        """

        requested_urls.append(request.full_url)
        assert timeout == 30
        return _FakeHTTPResponse(_fake_search_response())

    candidates = search_osm_boundaries(
        "Байкальское городское поселение",
        open_url=fake_open,
    )

    assert len(candidates) == 2
    assert candidates[0].short_name == "Вариант 1"
    assert candidates[0].admin_level == "8"
    assert "polygon_geojson=1" in requested_urls[0]


def test_multiple_candidates_require_explicit_choice() -> None:
    """Проверить запрет молчаливого выбора похожих объектов.

    Параметры: тест не принимает параметров.
    Возвращает: ничего; ожидаемая ошибка означает успешную проверку.
    Ошибки: тест падает, если первый вариант выбирается автоматически.
    """

    candidates = parse_nominatim_response(_fake_search_response())

    with pytest.raises(OSMSelectionRequired, match="несколько"):
        choose_osm_candidate(candidates, None)
    assert choose_osm_candidate(candidates, 2).osm_id == "202"


def test_selected_boundary_is_saved_without_overwrite(tmp_path: Path) -> None:
    """Проверить сохранение выбранной границы как нового исходного файла.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяются слой, поля и запрет перезаписи.
    Ошибки: тест падает, если GeoPackage не создан или перезаписывается молча.
    """

    candidate = parse_nominatim_response(_fake_search_response())[0]
    output_path = tmp_path / "selected_boundary.gpkg"

    saved_path = save_osm_boundary(candidate, output_path)
    saved_data = gpd.read_file(
        saved_path,
        layer="osm_boundary",
        engine="pyogrio",
    )

    assert saved_data.loc[0, "osm_id"] == "101"
    assert saved_data.loc[0, "admin_lvl"] == "8"
    assert saved_data.crs.to_epsg() == 4326
    with pytest.raises(OSMBoundaryError, match="уже существует"):
        save_osm_boundary(candidate, output_path)


def test_comparison_creates_two_grids_and_maps(tmp_path: Path) -> None:
    """Проверить обработку выбранной границы без интернет-запроса.

    Параметры: ``tmp_path`` — временная папка Pytest.
    Возвращает: ничего; проверяются сетки 500 и 1000 м, карты и доли.
    Ошибки: тест падает, если общий код границы или сетки не используется.
    """

    candidate: OSMBoundaryCandidate = parse_nominatim_response(
        _fake_search_response()
    )[0]
    boundary_path = save_osm_boundary(
        candidate,
        tmp_path / "selected_boundary.gpkg",
    )

    report = compare_osm_grid_sizes(
        boundary_path,
        output_dir=tmp_path / "comparison",
    )

    assert len(report.variants) == 2
    assert [variant["cell_size_m"] for variant in report.variants] == [500.0, 1000.0]
    for variant in report.variants:
        assert variant["cell_count"] > 0
        assert 0 <= variant["territory_share_in_boundary_cells"] <= 1
        assert Path(variant["grid_file"]).exists()
        assert Path(variant["map_file"]).exists()
        assert Path(variant["map_file"]).stat().st_size > 0
    assert Path(report.report_file).exists()

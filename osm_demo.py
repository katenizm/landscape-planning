"""Командный запуск поиска границы в OSM и сравнения двух сеток.

Файл получает название территории и необязательный номер найденного варианта.
Без однозначного выбора он только показывает кандидатов и завершает работу.
После выбора сохраняет новый исходный GeoPackage и строит сетки 500 и 1000 м.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from src.osm_boundary import (
    OSMBoundaryError,
    OSMSelectionRequired,
    choose_osm_candidate,
    compare_osm_grid_sizes,
    save_osm_boundary,
    search_osm_boundaries,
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
    return parser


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

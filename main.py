"""Точка запуска проверки границы и построения квадратной сетки.

Файл получает параметры, которые пользователь вводит в командной строке:
путь к границе, название слоя, размеры ячейки и папку результатов. Он запускает
подготовку границы, строит сетку и показывает два кратких отчёта на экране.

Результат выполнения — код 0 при успехе или код 1 при понятной ошибке. Файлы
сохраняют модули ``src.boundary`` и ``src.grid``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from src.boundary import BoundaryReport, BoundaryValidationError
from src.grid import GridReport, GridValidationError
from src.workflow import run_boundary_stage, run_grid_stage


def _build_parser() -> argparse.ArgumentParser:
    """Описать команды и параметры, доступные пользователю.

    Параметры: функция не принимает параметры.
    Возвращает: настроенный разборщик аргументов командной строки.
    Ошибки: ошибки ввода, например отсутствие пути, автоматически объясняет
        стандартный модуль ``argparse``.
    """

    parser = argparse.ArgumentParser(
        description="Проверить границу и построить квадратную сетку."
    )
    parser.add_argument(
        "boundary",
        type=Path,
        help="путь к границе в формате GeoPackage или GeoJSON",
    )
    parser.add_argument(
        "--layer",
        help="название слоя GeoPackage; обязательно, если в файле несколько слоёв",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/output"),
        help="папка результатов (по умолчанию: data/output)",
    )
    parser.add_argument(
        "--cell-size",
        type=float,
        help="ручной размер стороны ячейки в метрах",
    )
    parser.add_argument(
        "--recommended-cell-size",
        type=float,
        default=500.0,
        help=(
            "технически рекомендуемый размер в метрах, если --cell-size не задан "
            "(по умолчанию: 500)"
        ),
    )
    return parser


def _print_report(report: BoundaryReport) -> None:
    """Показать основные результаты проверки на экране.

    Параметры:
        report: готовый отчёт, полученный после подготовки границы.
    Возвращает:
        Ничего; функция только выводит текст в терминал.
    Ошибки:
        Самостоятельно ошибок проверки не создаёт.
    """

    print("Проверка границы завершена.")
    print(f"Исходная система координат: {report.source_crs} — {report.source_crs_name}")
    print(f"Рабочая система координат: {report.working_crs} — {report.working_crs_name}")
    print(f"Объектов до объединения: {report.feature_count_before_merge}")
    print(f"Площадь территории: {report.area_sq_km:.6f} км²")
    print(
        "Геометрии исправлялись: "
        + (f"да ({report.repaired_feature_count})" if report.geometries_repaired else "нет")
    )
    if report.warnings:
        print("Предупреждения:")
        for warning in report.warnings:
            print(f"- {warning}")
    else:
        print("Предупреждения: отсутствуют")
    print(f"Рабочая граница: {report.output_file}")


def _print_grid_report(report: GridReport) -> None:
    """Показать основные результаты построения сетки.

    Параметры:
        report: готовый отчёт этапа сетки.
    Возвращает:
        Ничего; функция выводит понятный текст в терминал.
    Ошибки:
        Самостоятельно ошибок проверки не создаёт.
    """

    print("Квадратная сетка построена.")
    print(f"Техническая рекомендация: {report.recommended_cell_size_m:g} м")
    if report.manual_cell_size_m is not None:
        print(f"Ручной размер пользователя: {report.manual_cell_size_m:g} м")
    print(f"Использованный размер: {report.used_cell_size_m:g} м")
    print(
        "Начало сетки: "
        f"X = {report.origin_x_m:g} м, Y = {report.origin_y_m:g} м"
    )
    print(f"Сохранено ячеек: {report.saved_cell_count}")
    print(f"Из них граничных: {report.boundary_cell_count}")
    print(f"Сетка: {report.grid_file}")


def main() -> int:
    """Принять команду и запустить проверку границы вместе с сеткой.

    Параметры: функция читает параметры из командной строки.
    Возвращает: 0, если оба этапа завершились успешно, или 1 при ошибке.
    Ошибки: ошибки границы и сетки перехватываются и показываются понятным
        сообщением; программа не выводит техническую трассировку.
    """

    # Читаем путь, название слоя и папку результатов из команды пользователя.
    args = _build_parser().parse_args()
    try:
        # Сначала создаём проверенную рабочую границу.
        boundary_report = run_boundary_stage(
            args.boundary,
            layer=args.layer,
            output_dir=args.output_dir,
        )
        # Сетка использует только результат предыдущего этапа, а не исходный файл.
        grid_report = run_grid_stage(
            Path(boundary_report.output_file),
            manual_cell_size_m=args.cell_size,
            recommended_cell_size_m=args.recommended_cell_size,
            output_dir=args.output_dir,
        )
    except (BoundaryValidationError, GridValidationError) as exc:
        print(f"Ошибка обработки: {exc}", file=sys.stderr)
        return 1

    _print_report(boundary_report)
    _print_grid_report(grid_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

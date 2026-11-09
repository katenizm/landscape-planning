"""Точка запуска этапа проверки границы территории.

Файл получает параметры, которые пользователь вводит в командной строке:
путь к границе, необязательное название слоя GeoPackage и папку результатов.
Он запускает подготовку границы и показывает краткий отчёт на экране.

Результат выполнения — код 0 при успехе или код 1 при понятной ошибке. Сами
геоданные и JSON-отчёт сохраняет модуль ``src.boundary``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from src.boundary import BoundaryReport, BoundaryValidationError
from src.workflow import run_boundary_stage


def _build_parser() -> argparse.ArgumentParser:
    """Описать команды и параметры, доступные пользователю.

    Параметры: функция не принимает параметры.
    Возвращает: настроенный разборщик аргументов командной строки.
    Ошибки: ошибки ввода, например отсутствие пути, автоматически объясняет
        стандартный модуль ``argparse``.
    """

    parser = argparse.ArgumentParser(
        description="Проверить и подготовить границу исследуемой территории."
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


def main() -> int:
    """Принять команду пользователя и запустить проверку границы.

    Параметры: функция читает параметры из командной строки.
    Возвращает: 0, если обработка завершилась успешно, или 1, если граница не
        прошла проверку.
    Ошибки: ``BoundaryValidationError`` перехватывается и показывается как
        понятное сообщение; программа не выводит техническую трассировку.
    """

    # Читаем путь, название слоя и папку результатов из команды пользователя.
    args = _build_parser().parse_args()
    try:
        # Передаём параметры в единственный реализованный этап рабочего процесса.
        report = run_boundary_stage(
            args.boundary,
            layer=args.layer,
            output_dir=args.output_dir,
        )
    except BoundaryValidationError as exc:
        print(f"Ошибка проверки границы: {exc}", file=sys.stderr)
        return 1

    _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

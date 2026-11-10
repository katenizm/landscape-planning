"""Точка запуска границы, сетки и проверок исходных данных.

Файл получает параметры, которые пользователь вводит в командной строке:
путь к границе, нормативным зонам, подготовленному NDVI, названия слоёв, размер
ячейки и папку результатов. Тематические этапы запускаются только по параметрам.

Результат выполнения — код 0 при успехе или код 1 при понятной ошибке. Файлы
сохраняют модули из ``src``. Если заданы все тематические слои и сценарий,
дополнительно рассчитываются четыре показателя, индекс и рекомендуемые режимы.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from src.boundary import BoundaryReport, BoundaryValidationError
from src.data_check import DataQualityReport, DataQualityValidationError
from src.grid import GridReport, GridValidationError
from src.landscape import LandscapeReport, LandscapeValidationError
from src.ndvi import NDVIReport, NDVIValidationError
from src.scenarios import ScenarioReport, ScenarioValidationError, SUPPORTED_SCENARIOS
from src.standards import NormativeReport, NormativeValidationError
from src.workflow import (
    run_boundary_stage,
    run_data_quality_stage,
    run_grid_stage,
    run_landscape_indicators_stage,
    run_ndvi_stage,
    run_normative_stage,
    run_scenario_stage,
)


def _build_parser() -> argparse.ArgumentParser:
    """Описать команды и параметры, доступные пользователю.

    Параметры: функция не принимает параметры.
    Возвращает: настроенный разборщик аргументов командной строки.
    Ошибки: ошибки ввода, например отсутствие пути, автоматически объясняет
        стандартный модуль ``argparse``.
    """

    parser = argparse.ArgumentParser(
        description="Проверить границу, построить сетку и обработать тематические данные."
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
    parser.add_argument(
        "--normative-zones",
        type=Path,
        help="путь к нормативным зонам GeoPackage или GeoJSON",
    )
    parser.add_argument(
        "--normative-layer",
        help="название слоя нормативных зон внутри GeoPackage",
    )
    parser.add_argument(
        "--normative-coverage-mode",
        choices=["complete_zoning", "restrictions_only"],
        default="complete_zoning",
        help=(
            "тип нормативного слоя: сплошное зонирование или полный реестр "
            "ограничений (по умолчанию: complete_zoning)"
        ),
    )
    parser.add_argument(
        "--ndvi",
        type=Path,
        help="путь к одному подготовленному одноканальному GeoTIFF NDVI",
    )
    parser.add_argument(
        "--ndvi-valid-threshold",
        type=float,
        default=0.8,
        help="порог доли действительных пикселей (по умолчанию: 0.8)",
    )
    parser.add_argument(
        "--ndvi-min-pixels-side",
        type=float,
        default=3.0,
        help="рекомендуемое число пикселей по стороне ячейки (по умолчанию: 3)",
    )
    parser.add_argument(
        "--allow-incomplete-data",
        action="store_true",
        help=(
            "явно разрешить будущий сценарный расчёт с неполными "
            "данными; все причины будут сохранены"
        ),
    )
    parser.add_argument(
        "--scenario",
        choices=sorted(SUPPORTED_SCENARIOS),
        help="сценарий освоения для пробного расчёта",
    )
    parser.add_argument("--dem", type=Path, help="одноканальная цифровая модель рельефа GeoTIFF")
    parser.add_argument("--hydrography", type=Path, help="гидрография GeoPackage или GeoJSON")
    parser.add_argument("--hydrography-layer", help="слой гидрографии внутри GeoPackage")
    parser.add_argument(
        "--natural-cover",
        type=Path,
        help="классифицированный одноканальный GeoTIFF покрова",
    )
    parser.add_argument(
        "--natural-class",
        type=int,
        action="append",
        help="код природного класса; параметр можно повторить",
    )
    parser.add_argument("--buildings", type=Path, help="полигоны зданий GeoPackage или GeoJSON")
    parser.add_argument("--buildings-layer", help="слой зданий внутри GeoPackage")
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


def _print_normative_report(report: NormativeReport) -> None:
    """Показать основные результаты нормативной проверки.

    Параметры:
        report: готовый нормативный отчёт.
    Возвращает:
        Ничего; функция выводит краткий понятный текст.
    Ошибки:
        Самостоятельно ошибок проверки не создаёт.
    """

    print("Нормативная проверка завершена.")
    print(f"Исходных зон: {report.input_zone_count}")
    print(f"Полигональных контуров: {report.contour_count}")
    print(
        "Оценено ячеек: "
        f"{report.assessed_cell_count} из {report.total_cell_count}"
    )
    print("Количество ячеек по итоговому статусу:")
    for status, count in sorted(report.status_cell_counts.items()):
        print(f"- {status}: {count}")
    if report.warnings:
        print("Предупреждения нормативной проверки:")
        for warning in report.warnings:
            print(f"- {warning}")
    print(f"Нормативная сетка: {report.output_file}")


def _print_ndvi_report(report: NDVIReport) -> None:
    """Показать основные результаты проверки NDVI.

    Параметры:
        report: готовый отчёт качества NDVI.
    Возвращает:
        Ничего; функция выводит понятную сводку.
    Ошибки:
        Самостоятельно ошибок не создаёт.
    """

    print("Обработка NDVI завершена.")
    print(f"Исходная система растра: {report.original_crs}")
    print(f"Рабочая система: {report.working_crs}")
    print(
        "Ячеек с недостаточными данными: "
        f"{report.insufficient_data_cell_count} из {report.total_cell_count}"
    )
    print(
        "Ячеек с недостаточным разрешением: "
        f"{report.insufficient_resolution_cell_count}"
    )
    print(
        "Значений вне диапазона [-1; 1]: "
        f"{report.out_of_range_value_count}"
    )
    if report.warnings:
        print("Предупреждения NDVI:")
        for warning in report.warnings:
            print(f"- {warning}")
    print(f"Сетка с NDVI: {report.output_file}")


def _print_data_quality_report(report: DataQualityReport) -> None:
    """Показать отчёт и путь к карте до любого сценарного расчёта.

    Параметры:
        report: готовый отчёт общей проверки данных.
    Возвращает: ничего; функция выводит текст в терминал.
    Ошибки: самостоятельно ошибок не создаёт.
    """

    print("Общая проверка достаточности данных завершена.")
    print(
        "Готовы без оговорок: "
        f"{report.ready_without_caveats_cell_count} из {report.total_cell_count} ячеек."
    )
    print(f"Без полной нормативной оценки: {report.normative_incomplete_cell_count}")
    print(f"С недостаточным NDVI: {report.ndvi_incomplete_cell_count}")
    print(f"Со статусом unclassified: {report.unclassified_cell_count}")
    print(f"Отчёт: {report.report_file}")
    print(f"Карта недостаточности: {report.map_file}")
    print(f"Слой: {report.output_file}")
    print(f"Таблица: {report.csv_file}")
    for warning in report.warnings:
        print(f"- {warning}")


def _print_landscape_report(report: LandscapeReport) -> None:
    """Показать результат подготовки четырёх показателей.

    Параметры:
        report: отчёт по рельефу, гидрографии, покрову и застройке.
    Возвращает: ничего; функция печатает понятную сводку.
    Ошибки: самостоятельно ошибок не создаёт.
    """

    print("Четыре показателя ландшафтной чувствительности подготовлены.")
    print(
        "Полные показатели: "
        f"{report.calculated_cell_count} из "
        f"{report.normatively_permitted_cell_count} допустимых ячеек."
    )
    print(f"Таблица показателей: {report.csv_file}")
    print(f"Геослой показателей: {report.output_file}")
    for warning in report.warnings:
        print(f"- {warning}")


def _print_scenario_report(report: ScenarioReport) -> None:
    """Показать итог пробного сценарного расчёта.

    Параметры:
        report: отчёт с индексом и рекомендуемыми режимами.
    Возвращает: ничего; функция печатает сводку и пути результатов.
    Ошибки: самостоятельно ошибок не создаёт.
    """

    print(f"Пробный сценарный расчёт завершён: {report.scenario_name}.")
    print(f"Рассчитано ячеек: {report.calculated_cell_count}")
    print(f"Нормативно исключено: {report.excluded_cell_count}")
    print(f"Карта: {report.map_file}")
    print(f"Таблица: {report.csv_file}")
    for warning in report.warnings:
        print(f"- {warning}")


def main() -> int:
    """Принять команду и запустить утверждённые этапы по порядку.

    Параметры: функция читает параметры из командной строки.
    Возвращает: 0, если запрошенные этапы завершились успешно, или 1 при ошибке.
    Ошибки: ошибки этапов показываются понятным сообщением без технической
        трассировки.
    """

    # Читаем путь, название слоя и папку результатов из команды пользователя.
    args = _build_parser().parse_args()
    if args.normative_layer is not None and args.normative_zones is None:
        print(
            "Ошибка обработки: --normative-layer можно использовать только "
            "вместе с --normative-zones.",
            file=sys.stderr,
        )
        return 1
    if args.allow_incomplete_data and (
        args.normative_zones is None or args.ndvi is None
    ):
        print(
            "Ошибка обработки: --allow-incomplete-data имеет смысл только "
            "при одновременном запуске нормативной проверки и NDVI.",
            file=sys.stderr,
        )
        return 1

    scenario_arguments = {
        "--scenario": args.scenario,
        "--normative-zones": args.normative_zones,
        "--dem": args.dem,
        "--hydrography": args.hydrography,
        "--natural-cover": args.natural_cover,
        "--natural-class": args.natural_class,
        "--buildings": args.buildings,
    }
    scenario_requested = any(
        value is not None
        for value in [
            args.scenario,
            args.dem,
            args.hydrography,
            args.natural_cover,
            args.natural_class,
            args.buildings,
            args.hydrography_layer,
            args.buildings_layer,
        ]
    )
    if scenario_requested:
        missing_scenario_arguments = [
            name
            for name, value in scenario_arguments.items()
            if value is None or value == []
        ]
        if missing_scenario_arguments:
            print(
                "Ошибка обработки: для полного сценарного запуска не хватает: "
                + ", ".join(missing_scenario_arguments)
                + ".",
                file=sys.stderr,
            )
            return 1
    if args.hydrography_layer is not None and args.hydrography is None:
        print("Ошибка обработки: --hydrography-layer требует --hydrography.", file=sys.stderr)
        return 1
    if args.buildings_layer is not None and args.buildings is None:
        print("Ошибка обработки: --buildings-layer требует --buildings.", file=sys.stderr)
        return 1

    normative_report: NormativeReport | None = None
    ndvi_report: NDVIReport | None = None
    data_quality_report: DataQualityReport | None = None
    landscape_report: LandscapeReport | None = None
    scenario_report: ScenarioReport | None = None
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
        if args.ndvi is not None:
            # NDVI использует базовую сетку независимо от нормативного этапа.
            ndvi_report = run_ndvi_stage(
                args.ndvi,
                grid_path=Path(grid_report.grid_file),
                boundary_path=Path(boundary_report.output_file),
                valid_share_threshold=args.ndvi_valid_threshold,
                minimum_pixels_per_side=args.ndvi_min_pixels_side,
                output_dir=args.output_dir,
            )
        if args.normative_zones is not None:
            # Нормативный этап использует готовые сетку и рабочую границу.
            normative_report = run_normative_stage(
                args.normative_zones,
                zones_layer=args.normative_layer,
                grid_path=Path(grid_report.grid_file),
                boundary_path=Path(boundary_report.output_file),
                coverage_mode=args.normative_coverage_mode,
                output_dir=args.output_dir,
            )
        if normative_report is not None and ndvi_report is not None:
            # Общая проверка создаёт отчёт и карту до сценарного этапа.
            data_quality_report = run_data_quality_stage(
                normative_report.output_file,
                ndvi_report.output_file,
                allow_incomplete_data=args.allow_incomplete_data,
                output_dir=args.output_dir,
            )
        if args.scenario is not None and normative_report is not None:
            # Сначала получаем четыре показателя только для допустимых ячеек.
            landscape_report = run_landscape_indicators_stage(
                normative_report.output_file,
                boundary_report.output_file,
                args.dem,
                args.hydrography,
                args.natural_cover,
                args.buildings,
                natural_class_values=args.natural_class,
                hydrography_layer=args.hydrography_layer,
                buildings_layer=args.buildings_layer,
                output_dir=args.output_dir,
            )
            # Затем готовая таблица передаётся в существующий сценарный расчёт.
            scenario_report = run_scenario_stage(
                normative_report.output_file,
                landscape_report.csv_file,
                scenario_code=args.scenario,
                output_dir=args.output_dir,
            )
    except (
        BoundaryValidationError,
        GridValidationError,
        NDVIValidationError,
        NormativeValidationError,
        DataQualityValidationError,
        LandscapeValidationError,
        ScenarioValidationError,
    ) as exc:
        print(f"Ошибка обработки: {exc}", file=sys.stderr)
        return 1

    _print_report(boundary_report)
    _print_grid_report(grid_report)
    if ndvi_report is not None:
        _print_ndvi_report(ndvi_report)
    if normative_report is not None:
        _print_normative_report(normative_report)
    if data_quality_report is not None:
        _print_data_quality_report(data_quality_report)
    if landscape_report is not None:
        _print_landscape_report(landscape_report)
    if scenario_report is not None:
        _print_scenario_report(scenario_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

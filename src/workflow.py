"""Связь между точкой запуска и этапами обработки.

Файл получает пути к границе, нормативным зонам и NDVI, а также
параметры этапов. Нормативная проверка и NDVI запускаются независимо,
после чего их результаты может объединить общая проверка достаточности.

Результаты — отчёты каждого запущенного этапа. Пробный сценарный расчёт
принимает готовую нормативную сетку и таблицу четырёх показателей; он не
извлекает показатели из исходных тематических слоёв.
"""

from pathlib import Path

from .boundary import BoundaryReport, prepare_boundary
from .data_check import DataQualityReport, check_data_quality
from .grid import GridReport, build_grid
from .landscape import LandscapeReport, prepare_landscape_indicators
from .ndvi import NDVIReport, process_ndvi
from .scenarios import ScenarioReport, run_scenario_assessment
from .standards import NormativeReport, run_normative_check


def run_boundary_stage(
    input_path: str | Path,
    *,
    layer: str | None = None,
    output_dir: str | Path = Path("data/output"),
) -> BoundaryReport:
    """Запустить реализованный этап проверки границы.

    Параметры:
        input_path: путь к исходному GeoPackage или GeoJSON.
        layer: название слоя GeoPackage или ``None``.
        output_dir: папка для рабочей границы и отчёта.
    Возвращает:
        ``BoundaryReport`` с результатами проверки.
    Ошибки:
        Передаёт выше ``BoundaryValidationError`` из модуля ``src.boundary``;
        точка запуска затем показывает эту ошибку пользователю.
    """

    return prepare_boundary(input_path, layer=layer, output_dir=output_dir)


def run_grid_stage(
    boundary_path: str | Path,
    *,
    manual_cell_size_m: float | None = None,
    recommended_cell_size_m: float = 500.0,
    output_dir: str | Path = Path("data/output"),
) -> GridReport:
    """Запустить этап построения квадратной сетки.

    Параметры:
        boundary_path: путь к проверенной рабочей границе.
        manual_cell_size_m: ручной размер ячейки или ``None``.
        recommended_cell_size_m: техническая рекомендация в метрах.
        output_dir: папка для сетки и отчёта.
    Возвращает:
        ``GridReport`` с настройками и результатами построения.
    Ошибки:
        Передаёт выше ``GridValidationError`` из модуля ``src.grid``.
    """

    return build_grid(
        boundary_path,
        manual_cell_size_m=manual_cell_size_m,
        recommended_cell_size_m=recommended_cell_size_m,
        output_dir=output_dir,
    )


def run_normative_stage(
    zones_path: str | Path,
    *,
    zones_layer: str | None = None,
    grid_path: str | Path,
    boundary_path: str | Path,
    coverage_mode: str = "complete_zoning",
    output_dir: str | Path = Path("data/output"),
) -> NormativeReport:
    """Запустить нормативную проверку готовой сетки.

    Параметры:
        zones_path: путь к нормативным зонам.
        zones_layer: название слоя GeoPackage или ``None``.
        grid_path: путь к квадратной сетке.
        boundary_path: путь к рабочей границе.
        coverage_mode: способ трактовки площади вне нормативных зон.
        output_dir: папка для нормативной сетки и отчёта.
    Возвращает:
        ``NormativeReport`` со сводными результатами проверки.
    Ошибки:
        Передаёт выше ``NormativeValidationError`` из ``src.standards``.
    """

    return run_normative_check(
        zones_path,
        zones_layer=zones_layer,
        grid_path=grid_path,
        boundary_path=boundary_path,
        coverage_mode=coverage_mode,
        output_dir=output_dir,
    )


def run_ndvi_stage(
    ndvi_path: str | Path,
    *,
    grid_path: str | Path,
    boundary_path: str | Path,
    valid_share_threshold: float = 0.8,
    minimum_pixels_per_side: float = 3.0,
    output_dir: str | Path = Path("data/output"),
) -> NDVIReport:
    """Запустить обработку одного подготовленного GeoTIFF NDVI.

    Параметры:
        ndvi_path: путь к одноканальному GeoTIFF.
        grid_path: путь к независимой квадратной сетке.
        boundary_path: путь к рабочей границе.
        valid_share_threshold: порог действительных пикселей.
        minimum_pixels_per_side: рекомендация разрешения.
        output_dir: папка результата NDVI.
    Возвращает:
        ``NDVIReport`` с проверками растра и сводкой ячеек.
    Ошибки:
        Передаёт выше ``NDVIValidationError`` из ``src.ndvi``.
    """

    return process_ndvi(
        ndvi_path,
        grid_path=grid_path,
        boundary_path=boundary_path,
        valid_share_threshold=valid_share_threshold,
        minimum_pixels_per_side=minimum_pixels_per_side,
        output_dir=output_dir,
    )


def run_data_quality_stage(
    normative_grid_path: str | Path,
    ndvi_grid_path: str | Path,
    *,
    allow_incomplete_data: bool = False,
    output_dir: str | Path = Path("data/output"),
) -> DataQualityReport:
    """Запустить общую проверку достаточности данных.

    Параметры:
        normative_grid_path: путь к нормативной сетке.
        ndvi_grid_path: путь к сетке с показателями NDVI.
        allow_incomplete_data: явное разрешение работать с неполными данными.
        output_dir: папка для слоя, таблицы, карты и отчёта.
    Возвращает: ``DataQualityReport`` с итогом допуска.
    Ошибки: передаёт выше ``DataQualityValidationError`` из
        ``src.data_check``.
    """

    return check_data_quality(
        normative_grid_path,
        ndvi_grid_path,
        allow_incomplete_data=allow_incomplete_data,
        output_dir=output_dir,
    )


def run_scenario_stage(
    normative_grid_path: str | Path,
    indicators_path: str | Path,
    *,
    scenario_code: str = "residential",
    output_dir: str | Path = Path("data/output/scenario_demo"),
) -> ScenarioReport:
    """Запустить пробный сценарный расчёт по четырём готовым показателям.

    Параметры:
        normative_grid_path: готовая нормативная сетка.
        indicators_path: CSV с четырьмя показателями каждой ячейки.
        scenario_code: код выбранного сценария.
        output_dir: папка геоданных, таблицы, отчёта и карты.
    Возвращает:
        ``ScenarioReport`` со сводкой пробного расчёта.
    Ошибки:
        Передаёт выше ``ScenarioValidationError`` из ``src.scenarios``.
    """

    return run_scenario_assessment(
        normative_grid_path,
        indicators_path,
        scenario_code=scenario_code,
        output_dir=output_dir,
    )


def run_landscape_indicators_stage(
    normative_grid_path: str | Path,
    boundary_path: str | Path,
    dem_path: str | Path,
    hydrography_path: str | Path,
    natural_cover_path: str | Path,
    buildings_path: str | Path,
    *,
    natural_class_values: set[int] | list[int] | tuple[int, ...],
    hydrography_layer: str | None = None,
    buildings_layer: str | None = None,
    output_dir: str | Path = Path("data/output"),
) -> LandscapeReport:
    """Подготовить четыре показателя из исходных тематических слоёв.

    Параметры:
        normative_grid_path: готовая нормативная сетка.
        boundary_path: проверенная рабочая граница.
        dem_path: цифровая модель рельефа.
        hydrography_path: векторная гидрография.
        natural_cover_path: классифицированный растр покрова.
        buildings_path: полигоны существующих зданий.
        natural_class_values: коды природных и полуприродных классов.
        hydrography_layer: слой гидрографии GeoPackage или ``None``.
        buildings_layer: слой зданий GeoPackage или ``None``.
        output_dir: папка результатов этапа.
    Возвращает:
        ``LandscapeReport`` с путями к таблице показателей и отчёту.
    Ошибки:
        Передаёт выше ``LandscapeValidationError`` из ``src.landscape``.
    """

    return prepare_landscape_indicators(
        normative_grid_path,
        boundary_path,
        dem_path,
        hydrography_path,
        natural_cover_path,
        buildings_path,
        natural_class_values=natural_class_values,
        hydrography_layer=hydrography_layer,
        buildings_layer=buildings_layer,
        output_dir=output_dir,
    )

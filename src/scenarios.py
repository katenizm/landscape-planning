"""Пробный расчёт одного сценария по четырём готовым показателям.

Модуль получает нормативную сетку и таблицу показателей каждой ячейки:
крутизну, расстояние до гидрографии, долю природного покрова и расстояние до
застройки. Нормативная сетка должна быть заранее создана модулем
``src.standards``; исходные геоданные модуль не изменяет.

Результат — новая сетка с нормализованными критериями, индексом
чувствительности и рекомендуемым режимом, CSV-таблица, JSON-отчёт и PNG-карта.
В этом первом запуске доступны только демонстрационные численные параметры
НИР-2. Они нужны для проверки технического пути и не являются утверждёнными
параметрами реальной оценки Байкальского городского поселения.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import tempfile

import geopandas as gpd
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "ver1_matplotlib_cache"),
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd


NORMATIVE_LAYER = "normative_grid"
OUTPUT_LAYER = "scenario_grid"
SUPPORTED_SCENARIOS = {
    "residential": "Жилищный",
    "industrial": "Промышленный",
    "recreation_tourism": "Рекреационно-туристический",
    "transport_infrastructure": "Транспортно-инфраструктурный",
}
INDICATOR_FIELDS = {
    "slope_degrees",
    "hydro_distance_m",
    "natural_cover_share",
    "development_distance_m",
}


class ScenarioValidationError(ValueError):
    """Ошибка, после которой сценарный расчёт продолжать небезопасно."""


@dataclass(frozen=True)
class CriterionParameter:
    """Демонстрационные настройки нормализации и веса одного критерия."""

    source_field: str
    normalized_field: str
    lower_bound: float
    upper_bound: float
    direction: str
    weight: float


@dataclass(frozen=True)
class ScenarioReport:
    """Краткий отчёт о пробном сценарном расчёте."""

    scenario_code: str
    scenario_name: str
    parameter_status: str
    normative_grid_file: str
    indicators_file: str
    total_cell_count: int
    normatively_permitted_cell_count: int
    calculated_cell_count: int
    excluded_cell_count: int
    insufficient_data_cell_count: int
    recommended_mode_counts: dict[str, int]
    warnings: list[str]
    output_file: str
    csv_file: str
    report_file: str
    map_file: str

    def to_dict(self) -> dict[str, object]:
        """Преобразовать отчёт в словарь для записи JSON.

        Параметры: используются поля текущего объекта ``ScenarioReport``.
        Возвращает: словарь со сводными результатами расчёта.
        Ошибки: самостоятельно ошибок не создаёт.
        """

        return asdict(self)


def _demonstration_parameters(scenario_code: str) -> dict[str, CriterionParameter]:
    """Вернуть демонстрационные параметры НИР-2 для выбранного сценария.

    Параметры:
        scenario_code: код одного из четырёх сценариев.
    Возвращает:
        Настройки четырёх критериев: границы, направление и вес.
    Ошибки:
        ``ScenarioValidationError``, если код сценария неизвестен.

    Числа из синтетического примера НИР-2 используются только для технической
    проверки. Они не становятся настройками реальной апробации.
    """

    weights = {
        "residential": (0.164, 0.108, 0.256, 0.472),
        "industrial": (0.277, 0.160, 0.467, 0.095),
        "recreation_tourism": (0.182, 0.364, 0.364, 0.091),
        "transport_infrastructure": (0.351, 0.189, 0.351, 0.109),
    }
    if scenario_code not in weights:
        available = ", ".join(SUPPORTED_SCENARIOS)
        raise ScenarioValidationError(
            f"Неизвестный сценарий '{scenario_code}'. Доступны: {available}."
        )

    slope_weight, hydro_weight, cover_weight, development_weight = weights[
        scenario_code
    ]
    development_direction = "inverse" if scenario_code == "industrial" else "direct"
    return {
        "slope": CriterionParameter(
            "slope_degrees", "slope_normalized", 0.0, 20.0, "direct", slope_weight
        ),
        "hydrography": CriterionParameter(
            "hydro_distance_m",
            "hydro_normalized",
            0.0,
            1000.0,
            "inverse",
            hydro_weight,
        ),
        "natural_cover": CriterionParameter(
            "natural_cover_share",
            "natural_cover_normalized",
            0.0,
            1.0,
            "direct",
            cover_weight,
        ),
        "development": CriterionParameter(
            "development_distance_m",
            "development_normalized",
            0.0,
            1000.0,
            development_direction,
            development_weight,
        ),
    }


def _read_inputs(
    normative_grid_path: Path,
    indicators_path: Path,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Прочитать нормативную сетку и таблицу четырёх показателей.

    Параметры:
        normative_grid_path: путь к ``normative_grid.gpkg``.
        indicators_path: путь к CSV с одной строкой на ``cell_id``.
    Возвращает:
        Рабочие копии нормативной сетки и таблицы показателей.
    Ошибки:
        ``ScenarioValidationError`` при отсутствии файла, ошибке чтения,
        пустых данных, повторяющихся ячейках или отсутствии обязательных полей.
    """

    if not normative_grid_path.is_file():
        raise ScenarioValidationError(
            f"Нормативная сетка не найдена: '{normative_grid_path}'."
        )
    if not indicators_path.is_file():
        raise ScenarioValidationError(
            f"Таблица четырёх показателей не найдена: '{indicators_path}'."
        )

    # Читаем только готовые результаты предыдущих этапов и создаём рабочие копии.
    try:
        normative_grid = gpd.read_file(
            normative_grid_path,
            layer=NORMATIVE_LAYER,
            engine="pyogrio",
        )
        indicators = pd.read_csv(indicators_path)
    except Exception as exc:
        raise ScenarioValidationError(
            f"Не удалось прочитать входные данные сценария: {exc}"
        ) from exc

    normative_fields = {
        "cell_id",
        "norm_status",
        "prohibited_share",
        "unclassified_share",
        "not_assessed_share",
    }
    missing_normative = sorted(normative_fields - set(normative_grid.columns))
    missing_indicators = sorted(
        ({"cell_id"} | INDICATOR_FIELDS) - set(indicators.columns)
    )
    if normative_grid.empty or missing_normative:
        details = ", ".join(missing_normative) or "слой пуст"
        raise ScenarioValidationError(
            f"Нормативная сетка не прошла проверку структуры: {details}."
        )
    if indicators.empty or missing_indicators:
        details = ", ".join(missing_indicators) or "таблица пуста"
        raise ScenarioValidationError(
            f"Таблица показателей не прошла проверку структуры: {details}."
        )
    if normative_grid.crs is None:
        raise ScenarioValidationError("У нормативной сетки нет системы координат.")
    if normative_grid["cell_id"].duplicated().any():
        raise ScenarioValidationError("В нормативной сетке повторяются cell_id.")
    if indicators["cell_id"].duplicated().any():
        raise ScenarioValidationError("В таблице показателей повторяются cell_id.")

    return normative_grid.copy(deep=True), indicators.copy(deep=True)


def _validate_indicator_values(indicators: pd.DataFrame) -> pd.DataFrame:
    """Проверить числовые значения четырёх показателей.

    Параметры:
        indicators: прочитанная таблица показателей.
    Возвращает:
        Копию таблицы с числовыми столбцами.
    Ошибки:
        ``ScenarioValidationError``, если значение нельзя прочитать как число,
        расстояние или крутизна отрицательны либо доля выходит за `[0; 1]`.
        Пустые значения разрешены и позднее отмечаются как недостаток данных.
    """

    checked = indicators.copy(deep=True)
    for field_name in sorted(INDICATOR_FIELDS):
        original = checked[field_name]
        checked[field_name] = pd.to_numeric(original, errors="coerce")
        invalid_text = original.notna() & checked[field_name].isna()
        if invalid_text.any():
            raise ScenarioValidationError(
                f"Поле '{field_name}' содержит значение, которое не является числом."
            )

    nonnegative_fields = [
        "slope_degrees",
        "hydro_distance_m",
        "development_distance_m",
    ]
    for field_name in nonnegative_fields:
        if (checked[field_name].dropna() < 0).any():
            raise ScenarioValidationError(
                f"Поле '{field_name}' содержит отрицательное значение."
            )
    cover = checked["natural_cover_share"].dropna()
    if ((cover < 0) | (cover > 1)).any():
        raise ScenarioValidationError(
            "Поле 'natural_cover_share' должно содержать долю от 0 до 1."
        )
    return checked


def _normalize_value(value: float, parameter: CriterionParameter) -> float:
    """Нормализовать одно значение по правилу НИР-2.

    Параметры:
        value: исходное значение критерия.
        parameter: границы и направление нормализации.
    Возвращает:
        Значение от 0 до 1 с ограничением за пределами границ.
    Ошибки:
        ``ScenarioValidationError`` при неверных границах или направлении.
    """

    span = parameter.upper_bound - parameter.lower_bound
    if span <= 0:
        raise ScenarioValidationError("Верхняя граница должна быть больше нижней.")
    if parameter.direction == "direct":
        normalized = (value - parameter.lower_bound) / span
    elif parameter.direction == "inverse":
        normalized = (parameter.upper_bound - value) / span
    else:
        raise ScenarioValidationError(
            f"Неизвестное направление нормализации: {parameter.direction}."
        )
    return min(1.0, max(0.0, float(normalized)))


def _landscape_mode(index_value: float) -> str:
    """Назначить один из четырёх демонстрационных классов чувствительности.

    Параметры:
        index_value: интегральный индекс от 0 до 1.
    Возвращает:
        Код режима по порогам 0,25, 0,50 и 0,75 из примера НИР-2.
    Ошибки:
        Самостоятельно ошибок не создаёт; индекс проверяется расчётом.
    """

    if index_value <= 0.25:
        return "intensive_development"
    if index_value <= 0.50:
        return "extensive_development"
    if index_value <= 0.75:
        return "limited_development"
    return "preservation"


def _combine_results(norm_status: str, landscape_mode: str) -> str:
    """Совместить нормативный статус и ландшафтный класс по НИР-2.

    Параметры:
        norm_status: итоговый нормативный статус ячейки.
        landscape_mode: рассчитанный класс ландшафтной чувствительности.
    Возвращает:
        Рекомендуемый режим освоения.
    Ошибки:
        ``ScenarioValidationError`` при неожиданном допустимом статусе.
    """

    if norm_status in {"allowed", "no_known_restrictions"}:
        return landscape_mode
    if norm_status == "conditional":
        if landscape_mode == "preservation":
            return "preservation"
        return "limited_development"
    raise ScenarioValidationError(
        f"Нельзя совмещать чувствительность с нормативным статусом '{norm_status}'."
    )


def _calculate_cells(
    normative_grid: gpd.GeoDataFrame,
    indicators: pd.DataFrame,
    parameters: dict[str, CriterionParameter],
) -> gpd.GeoDataFrame:
    """Рассчитать четыре критерия, индекс и рекомендуемый режим ячеек.

    Параметры:
        normative_grid: готовая нормативная сетка.
        indicators: проверенная таблица исходных показателей.
        parameters: демонстрационные параметры выбранного сценария.
    Возвращает:
        Новую геотаблицу со всеми промежуточными и итоговыми полями.
    Ошибки:
        Передаёт ``ScenarioValidationError`` из нормализации и совмещения.
    """

    result = normative_grid.merge(indicators, on="cell_id", how="left", validate="one_to_one")
    for parameter in parameters.values():
        result[parameter.normalized_field] = float("nan")
    result["sensitivity_index"] = float("nan")
    result["landscape_mode"] = "not_calculated"
    result["recommended_mode"] = "not_calculated"
    result["scenario_data_status"] = "not_checked"

    tolerance = 1e-9
    for row_index, row in result.iterrows():
        norm_status = str(row["norm_status"])

        # Нормативное ветвление выполняется до ландшафтного расчёта.
        if float(row["prohibited_share"]) > tolerance or norm_status == "prohibited":
            result.at[row_index, "scenario_data_status"] = "normatively_prohibited"
            result.at[row_index, "recommended_mode"] = "scenario_excluded"
            continue
        if float(row["unclassified_share"]) > tolerance or norm_status == "unclassified":
            result.at[row_index, "scenario_data_status"] = "normative_review_required"
            result.at[row_index, "recommended_mode"] = "normative_review_required"
            continue
        if float(row["not_assessed_share"]) > tolerance or norm_status == "not_assessed":
            result.at[row_index, "scenario_data_status"] = "normative_data_missing"
            result.at[row_index, "recommended_mode"] = "normative_data_missing"
            continue
        if norm_status not in {
            "allowed",
            "conditional",
            "no_known_restrictions",
        }:
            result.at[row_index, "scenario_data_status"] = "normative_review_required"
            result.at[row_index, "recommended_mode"] = "normative_review_required"
            continue

        missing_fields = [
            parameter.source_field
            for parameter in parameters.values()
            if pd.isna(row[parameter.source_field])
        ]
        if missing_fields:
            result.at[row_index, "scenario_data_status"] = "landscape_data_missing"
            result.at[row_index, "recommended_mode"] = "landscape_data_missing"
            continue

        # Каждый критерий нормализуется отдельно, затем умножается на свой вес.
        index_value = 0.0
        for parameter in parameters.values():
            normalized = _normalize_value(float(row[parameter.source_field]), parameter)
            result.at[row_index, parameter.normalized_field] = normalized
            index_value += parameter.weight * normalized

        landscape_mode = _landscape_mode(index_value)
        result.at[row_index, "sensitivity_index"] = index_value
        result.at[row_index, "landscape_mode"] = landscape_mode
        result.at[row_index, "recommended_mode"] = _combine_results(
            norm_status,
            landscape_mode,
        )
        result.at[row_index, "scenario_data_status"] = "calculated"

    return gpd.GeoDataFrame(result, geometry="geometry", crs=normative_grid.crs)


def _save_map(result: gpd.GeoDataFrame, map_path: Path, scenario_name: str) -> None:
    """Сохранить простую карту рекомендуемых режимов.

    Параметры:
        result: рассчитанная сценарная сетка.
        map_path: путь итогового PNG.
        scenario_name: русское название сценария для заголовка.
    Возвращает:
        Ничего; функция записывает карту.
    Ошибки:
        ``ScenarioValidationError``, если изображение сохранить не удалось.
    """

    colors = {
        "intensive_development": "#d9ef8b",
        "extensive_development": "#91cf60",
        "limited_development": "#fee08b",
        "preservation": "#1a9850",
        "scenario_excluded": "#d73027",
        "normative_review_required": "#8073ac",
        "normative_data_missing": "#bdbdbd",
        "landscape_data_missing": "#fdae61",
        "not_calculated": "#ffffff",
    }
    labels = {
        "intensive_development": "Интенсивное освоение",
        "extensive_development": "Экстенсивное освоение",
        "limited_development": "Ограниченное освоение",
        "preservation": "Сохранение",
        "scenario_excluded": "Сценарий исключён",
        "normative_review_required": "Нужна нормативная проверка",
        "normative_data_missing": "Нет нормативной оценки",
        "landscape_data_missing": "Не хватает ландшафтных данных",
        "not_calculated": "Не рассчитано",
    }
    try:
        figure, axis = plt.subplots(figsize=(9, 7))
        cell_colors = result["recommended_mode"].map(colors).fillna("#ffffff")
        result.plot(ax=axis, color=cell_colors, edgecolor="#404040", linewidth=0.5)
        present_modes = list(dict.fromkeys(result["recommended_mode"].astype(str)))
        legend = [
            Patch(facecolor=colors[mode], edgecolor="#404040", label=labels[mode])
            for mode in present_modes
            if mode in colors
        ]
        if legend:
            axis.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.02, 1.0))
        axis.set_title(f"Пробный результат: {scenario_name.lower()} сценарий")
        axis.set_axis_off()
        figure.tight_layout()
        figure.savefig(map_path, dpi=180, bbox_inches="tight")
        plt.close(figure)
    except Exception as exc:
        raise ScenarioValidationError(f"Не удалось сохранить карту: {exc}") from exc


def run_scenario_assessment(
    normative_grid_path: str | Path,
    indicators_path: str | Path,
    *,
    scenario_code: str = "residential",
    output_dir: str | Path = Path("data/output/scenario_demo"),
) -> ScenarioReport:
    """Выполнить пробный сценарный расчёт по демонстрационным параметрам НИР-2.

    Параметры:
        normative_grid_path: готовая нормативная сетка.
        indicators_path: CSV с четырьмя исходными показателями каждой ячейки.
        scenario_code: код выбранного сценария.
        output_dir: отдельная папка результатов сценария.
    Возвращает:
        ``ScenarioReport`` с путями и сводными показателями.
    Ошибки:
        ``ScenarioValidationError`` при неверных входных данных, параметрах,
        расчёте или сохранении результатов.
    """

    if scenario_code not in SUPPORTED_SCENARIOS:
        _demonstration_parameters(scenario_code)
    normative_path = Path(normative_grid_path).expanduser()
    indicator_table_path = Path(indicators_path).expanduser()
    normative_grid, raw_indicators = _read_inputs(normative_path, indicator_table_path)
    indicators = _validate_indicator_values(raw_indicators)
    parameters = _demonstration_parameters(scenario_code)

    # Рассчитываем только нормативно допустимые ячейки с полными показателями.
    result = _calculate_cells(normative_grid, indicators, parameters)

    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    grid_output = output_directory / "scenario_grid.gpkg"
    csv_output = output_directory / "scenario_result.csv"
    report_output = output_directory / "scenario_report.json"
    map_output = output_directory / "scenario_map.png"

    # Сохраняем новую рабочую сетку; предыдущие результаты не перезаписываются.
    try:
        result.to_file(
            grid_output,
            layer=OUTPUT_LAYER,
            driver="GPKG",
            engine="pyogrio",
        )
        result.drop(columns="geometry").to_csv(csv_output, index=False)
    except Exception as exc:
        raise ScenarioValidationError(
            f"Не удалось сохранить таблицу или геоданные сценария: {exc}"
        ) from exc

    _save_map(result, map_output, SUPPORTED_SCENARIOS[scenario_code])

    status = result["scenario_data_status"].astype(str)
    mode_counts = {
        str(mode): int(count)
        for mode, count in result["recommended_mode"].value_counts().items()
    }
    report = ScenarioReport(
        scenario_code=scenario_code,
        scenario_name=SUPPORTED_SCENARIOS[scenario_code],
        parameter_status="synthetic_demonstration_from_nir2_not_for_real_decisions",
        normative_grid_file=str(normative_path.resolve()),
        indicators_file=str(indicator_table_path.resolve()),
        total_cell_count=len(result),
        normatively_permitted_cell_count=int(
            result["norm_status"].isin(
                ["allowed", "conditional", "no_known_restrictions"]
            ).sum()
        ),
        calculated_cell_count=int((status == "calculated").sum()),
        excluded_cell_count=int((status == "normatively_prohibited").sum()),
        insufficient_data_cell_count=int(
            status.isin(
                [
                    "normative_review_required",
                    "normative_data_missing",
                    "landscape_data_missing",
                ]
            ).sum()
        ),
        recommended_mode_counts=mode_counts,
        warnings=[
            "Использованы только синтетические демонстрационные параметры НИР-2.",
            "Результат проверяет техническую последовательность и не является научной оценкой Байкальска.",
        ],
        output_file=str(grid_output.resolve()),
        csv_file=str(csv_output.resolve()),
        report_file=str(report_output.resolve()),
        map_file=str(map_output.resolve()),
    )

    # Отчёт явно фиксирует демонстрационный статус численных параметров.
    try:
        report_output.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise ScenarioValidationError(f"Не удалось сохранить отчёт: {exc}") from exc

    return report

"""Общая проверка достаточности данных перед сценарным расчётом.

Модуль получает готовые слои ``normative_grid.gpkg`` и
``ndvi_grid.gpkg``. Он сопоставляет ячейки по ``cell_id`` и не
пересчитывает нормативные зоны или NDVI.

Результат — слой ``data_quality_grid.gpkg``, таблица CSV, отчёт
JSON и карта PNG. Настройка ``allow_incomplete_data`` не делает
неполные данные полными: она только явно разрешает будущему
сценарному этапу продолжить с сохранением причин.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import geopandas as gpd
from pyproj import CRS


NORMATIVE_LAYER = "normative_grid"
NDVI_LAYER = "ndvi_grid"
OUTPUT_LAYER = "data_quality_grid"
AREA_TOLERANCE = 1e-9

NORMATIVE_FIELDS = {
    "cell_id",
    "norm_status",
    "unclassified_share",
    "not_assessed_share",
}
NDVI_FIELDS = {
    "cell_id",
    "ndvi_mean",
    "ndvi_min",
    "ndvi_max",
    "ndvi_total_count",
    "ndvi_valid_count",
    "ndvi_valid_share",
    "insufficient_ndvi_data",
    "ndvi_out_of_range_count",
    "ndvi_pixels_per_side_x",
    "ndvi_pixels_per_side_y",
    "ndvi_resolution_ok",
}


class DataQualityValidationError(ValueError):
    """Ошибка, при которой нельзя надёжно сопоставить ячейки."""


@dataclass(frozen=True)
class DataQualityReport:
    """Сводный отчёт о готовности данных к сценарному этапу."""

    normative_grid_file: str
    ndvi_grid_file: str
    total_cell_count: int
    normative_incomplete_cell_count: int
    ndvi_incomplete_cell_count: int
    unclassified_cell_count: int
    insufficient_resolution_cell_count: int
    ready_without_caveats_cell_count: int
    incomplete_cell_count: int
    allow_incomplete_data: bool
    all_cells_ready_without_caveats: bool
    scenario_calculation_allowed: bool
    warnings: list[str]
    output_file: str
    output_layer: str
    csv_file: str
    map_file: str
    report_file: str

    def to_dict(self) -> dict[str, object]:
        """Подготовить отчёт к записи в JSON.

        Параметры: используются поля текущего объекта.
        Возвращает: словарь со сводными показателями и путями.
        Ошибки: самостоятельно ошибок не создаёт.
        """

        return asdict(self)


def _read_result_layer(
    path: Path,
    layer: str,
    required_fields: set[str],
    result_name: str,
) -> gpd.GeoDataFrame:
    """Прочитать и проверить один готовый тематический слой.

    Параметры:
        path: путь к GeoPackage.
        layer: ожидаемое название слоя.
        required_fields: поля, нужные для общей проверки.
        result_name: понятное название для сообщения об ошибке.
    Возвращает: копию прочитанного слоя.
    Ошибки: ``DataQualityValidationError``, если файл нет,
        слой не читается, пуст, не имеет системы координат или полей.
    """

    if not path.exists() or not path.is_file():
        raise DataQualityValidationError(f"Не найден {result_name}: '{path}'.")

    # Читаем уже рассчитанные результаты, не изменяя файлы.
    try:
        data = gpd.read_file(path, layer=layer, engine="pyogrio")
    except Exception as exc:
        raise DataQualityValidationError(
            f"Не удалось прочитать {result_name} '{path}': {exc}"
        ) from exc

    missing_fields = sorted(required_fields - set(data.columns))
    if data.empty or data.crs is None or missing_fields:
        details: list[str] = []
        if data.empty:
            details.append("слой пуст")
        if data.crs is None:
            details.append("нет системы координат")
        if missing_fields:
            details.append("нет полей: " + ", ".join(missing_fields))
        raise DataQualityValidationError(
            f"Неверная структура {result_name}: " + "; ".join(details) + "."
        )
    if data["cell_id"].isna().any() or data["cell_id"].duplicated().any():
        raise DataQualityValidationError(
            f"В {result_name} поле 'cell_id' должно быть заполнено и уникально."
        )
    return data.copy(deep=True)


def _combine_results(
    normative_data: gpd.GeoDataFrame,
    ndvi_data: gpd.GeoDataFrame,
    allow_incomplete_data: bool,
) -> gpd.GeoDataFrame:
    """Сопоставить ячейки и добавить признаки достаточности.

    Параметры:
        normative_data: ячейки с нормативными показателями.
        ndvi_data: ячейки с показателями NDVI.
        allow_incomplete_data: явное разрешение продолжать с оговорками.
    Возвращает: объединённую геотаблицу с причинами по ячейкам.
    Ошибки: ``DataQualityValidationError``, если наборы ячеек,
        их системы координат или геометрии не совпадают.
    """

    normative_ids = set(normative_data["cell_id"].astype(str))
    ndvi_ids = set(ndvi_data["cell_id"].astype(str))
    if normative_ids != ndvi_ids:
        raise DataQualityValidationError(
            "Нормативный слой и слой NDVI содержат разные наборы ячеек."
        )
    if CRS.from_user_input(normative_data.crs) != CRS.from_user_input(ndvi_data.crs):
        raise DataQualityValidationError(
            "Нормативный слой и слой NDVI имеют разные системы координат."
        )

    normative = normative_data.assign(cell_id=normative_data["cell_id"].astype(str))
    ndvi = ndvi_data.assign(cell_id=ndvi_data["cell_id"].astype(str)).set_index("cell_id")
    ndvi_ordered = ndvi.loc[normative["cell_id"]]
    matching_geometry = [
        left.equals(right)
        for left, right in zip(normative.geometry, ndvi_ordered.geometry, strict=True)
    ]
    if not all(matching_geometry):
        raise DataQualityValidationError(
            "Геометрии ячеек в нормативном слое и слое NDVI не совпадают."
        )

    result = normative.copy(deep=True)
    for field_name in sorted(NDVI_FIELDS - {"cell_id"}):
        result[field_name] = ndvi_ordered[field_name].to_numpy()

    normative_sufficient: list[bool] = []
    ndvi_sufficient: list[bool] = []
    has_unclassified: list[bool] = []
    ready_without_caveats: list[bool] = []
    reasons_json: list[str] = []

    for _, cell in result.iterrows():
        norm_ok = float(cell["not_assessed_share"]) <= AREA_TOLERANCE
        ndvi_ok = not bool(cell["insufficient_ndvi_data"])
        unclassified = float(cell["unclassified_share"]) > AREA_TOLERANCE
        resolution_ok = bool(cell["ndvi_resolution_ok"])

        reasons: list[str] = []
        if not norm_ok:
            reasons.append("часть ячейки не имеет нормативной оценки")
        if not ndvi_ok:
            reasons.append("доля действительных пикселей NDVI ниже порога")
        if unclassified:
            reasons.append("присутствует нормативный статус unclassified")
        if not resolution_ok:
            reasons.append("разрешение NDVI ниже технической рекомендации")

        cell_ready = not reasons
        normative_sufficient.append(norm_ok)
        ndvi_sufficient.append(ndvi_ok)
        has_unclassified.append(unclassified)
        ready_without_caveats.append(cell_ready)
        reasons_json.append(json.dumps(reasons, ensure_ascii=False))

    result["normative_data_sufficient"] = normative_sufficient
    result["ndvi_data_sufficient"] = ndvi_sufficient
    result["has_unclassified"] = has_unclassified
    result["scenario_ready_without_caveats"] = ready_without_caveats
    result["scenario_calculation_allowed"] = [
        ready or allow_incomplete_data for ready in ready_without_caveats
    ]
    result["data_quality_reasons"] = reasons_json
    result["data_quality_status"] = [
        "sufficient" if ready else "incomplete" for ready in ready_without_caveats
    ]
    return result


def _save_quality_map(result: gpd.GeoDataFrame, map_path: Path) -> None:
    """Сохранить наглядную карту недостаточности данных.

    Параметры:
        result: сетка с итоговыми признаками качества.
        map_path: путь к будущему PNG.
    Возвращает: ничего; функция сохраняет карту.
    Ошибки: передаёт выше ошибку Matplotlib при невозможности
        создать или сохранить изображение.
    """

    # Импорт здесь нужен только при создании карты, а не при вызове справки.
    import matplotlib

    # Безоконный режим сохраняет PNG без открытия графического окна.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = result["scenario_ready_without_caveats"].map(
        {True: "#4daf4a", False: "#e41a1c"}
    )
    figure, axis = plt.subplots(figsize=(9, 9))
    result.plot(ax=axis, color=colors, edgecolor="#666666", linewidth=0.25)
    axis.set_title("Достаточность данных перед сценарным расчётом")
    axis.set_axis_off()
    axis.legend(
        handles=[
            Patch(facecolor="#4daf4a", label="Достаточно без оговорок"),
            Patch(facecolor="#e41a1c", label="Есть причины недостаточности"),
        ],
        loc="lower left",
    )
    figure.tight_layout()
    figure.savefig(map_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def check_data_quality(
    normative_grid_path: str | Path = Path("data/output/normative_grid.gpkg"),
    ndvi_grid_path: str | Path = Path("data/output/ndvi_grid.gpkg"),
    *,
    allow_incomplete_data: bool = False,
    output_dir: str | Path = Path("data/output"),
) -> DataQualityReport:
    """Выполнить общую проверку достаточности по всем ячейкам.

    Параметры:
        normative_grid_path: путь к результату нормативной проверки.
        ndvi_grid_path: путь к слою с показателями NDVI.
        allow_incomplete_data: разрешить ли будущий расчёт с неполными данными.
        output_dir: папка для геоданных, таблицы, карты и отчёта.
    Возвращает: ``DataQualityReport`` с итогом допуска.
    Ошибки: ``DataQualityValidationError`` при неверных входных
        слоях, несовпадении ячеек или ошибке сохранения.
    """

    normative_path = Path(normative_grid_path).expanduser()
    ndvi_path = Path(ndvi_grid_path).expanduser()
    normative_data = _read_result_layer(
        normative_path, NORMATIVE_LAYER, NORMATIVE_FIELDS, "нормативный слой"
    )
    ndvi_data = _read_result_layer(
        ndvi_path, NDVI_LAYER, NDVI_FIELDS, "слой NDVI"
    )
    result = _combine_results(normative_data, ndvi_data, allow_incomplete_data)

    output_directory = Path(output_dir)
    output_directory.mkdir(parents=True, exist_ok=True)
    grid_output = output_directory / "data_quality_grid.gpkg"
    csv_output = output_directory / "data_quality_grid.csv"
    map_output = output_directory / "data_quality_map.png"
    report_output = output_directory / "data_quality_report.json"

    # Сохраняем слой, таблицу без геометрии и наглядную карту.
    try:
        result.to_file(
            grid_output,
            layer=OUTPUT_LAYER,
            driver="GPKG",
            engine="pyogrio",
        )
        result.drop(columns="geometry").to_csv(csv_output, index=False, encoding="utf-8-sig")
        _save_quality_map(result, map_output)
    except Exception as exc:
        raise DataQualityValidationError(
            f"Не удалось сохранить результаты проверки данных: {exc}"
        ) from exc

    normative_incomplete = int((~result["normative_data_sufficient"]).sum())
    ndvi_incomplete = int((~result["ndvi_data_sufficient"]).sum())
    unclassified_count = int(result["has_unclassified"].sum())
    resolution_incomplete = int((~result["ndvi_resolution_ok"].astype(bool)).sum())
    ready_count = int(result["scenario_ready_without_caveats"].sum())
    incomplete_count = len(result) - ready_count
    all_ready = incomplete_count == 0
    scenario_allowed = all_ready or bool(allow_incomplete_data)

    warnings: list[str] = []
    if incomplete_count:
        warnings.append(
            f"Ячейки с оговорками по данным: {incomplete_count} из {len(result)}."
        )
        if allow_incomplete_data:
            warnings.append(
                "Пользователь явно разрешил продолжение с неполными данными."
            )
        else:
            warnings.append(
                "Сценарный расчёт по умолчанию остановлен до явного разрешения."
            )

    report = DataQualityReport(
        normative_grid_file=str(normative_path.resolve()),
        ndvi_grid_file=str(ndvi_path.resolve()),
        total_cell_count=len(result),
        normative_incomplete_cell_count=normative_incomplete,
        ndvi_incomplete_cell_count=ndvi_incomplete,
        unclassified_cell_count=unclassified_count,
        insufficient_resolution_cell_count=resolution_incomplete,
        ready_without_caveats_cell_count=ready_count,
        incomplete_cell_count=incomplete_count,
        allow_incomplete_data=bool(allow_incomplete_data),
        all_cells_ready_without_caveats=all_ready,
        scenario_calculation_allowed=scenario_allowed,
        warnings=warnings,
        output_file=str(grid_output.resolve()),
        output_layer=OUTPUT_LAYER,
        csv_file=str(csv_output.resolve()),
        map_file=str(map_output.resolve()),
        report_file=str(report_output.resolve()),
    )

    # Отчёт сохраняем после карты, чтобы в нём были точные пути всех файлов.
    try:
        report_output.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise DataQualityValidationError(
            f"Не удалось сохранить отчёт '{report_output}': {exc}"
        ) from exc

    return report

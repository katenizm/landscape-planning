"""Связь между точкой запуска и этапами обработки.

Сейчас файл получает путь к границе, необязательное название слоя и папку
результатов. Он передаёт их модулю проверки границы.

Результат — объект ``BoundaryReport``. Позднее здесь будут последовательно
подключаться сетка и другие утверждённые этапы, но сейчас они не реализованы.
"""

from pathlib import Path

from .boundary import BoundaryReport, prepare_boundary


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

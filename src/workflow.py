"""Последовательность реализованных этапов сценарной оценки территории."""

from pathlib import Path

from .boundary import BoundaryReport, prepare_boundary


def run_boundary_stage(
    input_path: str | Path,
    *,
    layer: str | None = None,
    output_dir: str | Path = Path("data/output"),
) -> BoundaryReport:
    """Запустить реализованный этап проверки границы."""

    return prepare_boundary(input_path, layer=layer, output_dir=output_dir)

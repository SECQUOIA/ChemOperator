"""Export a plain-text LaTeX fragment summarizing the manuscript datasets.

Counts and file sizes are read from ``datasets/`` so the table stays in sync
when a dataset is regenerated.  File size is the sum of the train, validation,
and test HDF5 files for a system.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path

import h5py


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASETS = ROOT / "datasets"
DEFAULT_OUTPUT = ROOT / "paper" / "Tables"
OUTPUT_NAME = "dataset_summary_table.txt"
PROBLEM_SPEC_OUTPUT_NAME = "problem_spec.txt"
SPLITS = ("train", "valid", "test")
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Dataset:
    directory: str
    stem: str
    system: str
    samples_run: int


DATASETS = (
    Dataset("cstr", "cstr_non_isothermal", "Non-isothermal stirred-tank reactor", 100),
    Dataset("pfr", "pfr_chain", "Plug-flow reactor chain", 300),
    Dataset("packed_bed_1D", "packed_bed_1d", "Heterogeneous packed-bed reactor", 1000),
    Dataset("pipe_flow", "pipe_flow", "Steady pipe flow", 2000),
    Dataset(
        "pipe_flow_transient",
        "pipe_flow_transient",
        "Transient pipe flow",
        500,
    ),
    Dataset("pfr_heat", "pfr_heat", "Plug-flow reactor with conducting wall", 1000),
    Dataset("q2d_cmr", "q2d_cmr", "Catalytic membrane reactor", 100),
)

PROBLEM_SPECS = (
    (("t",), r"\(T\), \(P\), and 1,268 species mole fractions"),
    (("z",), r"\(T\), \(P\), velocity, and 10 species mole fractions"),
    (("z",), "Pressure, temperature, velocity, gas composition, and surface coverage"),
    (("r",), "Axial velocity"),
    (("t", "r"), "Axial velocity"),
    (("z", "r"), "Three molar flows and gas and solid temperatures"),
    (("z", "r"), "Selected gas mole fractions and surface coverage"),
)


def format_size(size: int) -> str:
    """Format a byte count using the precision used in the manuscript table."""
    gb = size / 10**9
    if gb >= 1:
        return f"{gb:.2f} GB"
    return f"{size / 10**6:.1f} MB"


def format_duration(seconds: float) -> str:
    """Format a duration compactly without hiding sub-second measurements."""
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} h"
    if seconds >= 60:
        return f"{seconds / 60:.1f} min"
    if seconds >= 1:
        return f"{seconds:.1f} s"
    return f"{seconds:.2f} s"


def build_table(datasets_dir: Path = DEFAULT_DATASETS, report_failures: bool = False) -> str:
    """Build the LaTeX table-body fragment without writing it."""
    rows = [
        "No. & System & Training & Validation & Test & File size & "
        "Generation time " + r"\\",
        r"\midrule",
    ]
    datasets_dir = Path(datasets_dir)

    for number, dataset in enumerate(DATASETS, start=1):
        counts = []
        total_size = 0
        generation_seconds = 0.0
        for split in SPLITS:
            path = datasets_dir / dataset.directory / f"{dataset.stem}_{split}.h5"
            if not path.is_file():
                raise FileNotFoundError(f"Dataset split not found: {path}")
            with h5py.File(path, "r") as handle:
                if "cases" not in handle:
                    raise KeyError(f"{path}: missing 'cases' group")
                cases = handle["cases"]
                counts.append(len(cases))
                for case in cases.values():
                    try:
                        wall_time = float(json.loads(case.attrs["metadata"])["wall_time"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(f"{path}: invalid or missing case wall_time") from exc
                    if not math.isfinite(wall_time) or wall_time < 0:
                        raise ValueError(f"{path}: invalid case wall_time {wall_time!r}")
                    generation_seconds += wall_time
            total_size += path.stat().st_size

        count_text = [f"{count:,}" for count in counts]
        rows.append(
            f"{number} & {dataset.system} & {' & '.join(count_text)} & "
            f"{format_size(total_size)} & {format_duration(generation_seconds)} " + r"\\"
        )
        if report_failures:
            failures = dataset.samples_run - sum(counts)
            if failures < 0:
                raise ValueError(f"{dataset.system}: more saved cases than samples run")
            print(
                f"{number}. {dataset.system}: {failures:,}/{dataset.samples_run:,} "
                f"failed ({failures / dataset.samples_run:.2%})"
            )

    return "\n".join(rows) + "\n"


def _coordinate_sizes(dataset: Dataset, datasets_dir: Path) -> dict[str, set[int]]:
    """Collect observed coordinate lengths across every case and split."""
    sizes: dict[str, set[int]] = {}
    for split in SPLITS:
        path = datasets_dir / dataset.directory / f"{dataset.stem}_{split}.h5"
        if not path.is_file():
            raise FileNotFoundError(f"Dataset split not found: {path}")
        with h5py.File(path, "r") as handle:
            if "cases" not in handle:
                raise KeyError(f"{path}: missing 'cases' group")
            for case in handle["cases"].values():
                if "coordinates" not in case:
                    raise KeyError(f"{path}: case missing 'coordinates' group")
                for coordinate, values in case["coordinates"].items():
                    sizes.setdefault(coordinate, set()).add(len(values))
    return sizes


def _format_coordinate_spec(axes: tuple[str, ...], sizes: dict[str, set[int]]) -> str:
    """Format coordinate names and fixed sizes or observed adaptive ranges."""
    dimensions = []
    for axis in axes:
        if axis not in sizes or not sizes[axis]:
            raise ValueError(f"No coordinate values found for {axis!r}")
        observed = sizes[axis]
        if len(observed) == 1:
            dimensions.append(f"{next(iter(observed)):,}")
        else:
            dimensions.append(f"{min(observed):,}--{max(observed):,}")
    coordinates = axes[0] if len(axes) == 1 else f"({','.join(axes)})"
    if len(dimensions) == 1:
        point_count = dimensions[0]
    else:
        point_count = r"\(" + r"\times".join(dimensions) + r"\)"
    return rf"\({coordinates}\) ({point_count} points)"


def build_problem_spec(datasets_dir: Path = DEFAULT_DATASETS) -> str:
    """Build the problem-specification fragment in the dataset table's row order."""
    if len(DATASETS) != len(PROBLEM_SPECS):
        raise ValueError("Every dataset must have exactly one problem specification")
    datasets_dir = Path(datasets_dir)
    rows = [r"No. & System & Coordinates & Outputs \\", r"\midrule"]
    for number, (dataset, (axes, outputs)) in enumerate(
        zip(DATASETS, PROBLEM_SPECS, strict=True), start=1
    ):
        coordinates = _format_coordinate_spec(
            axes, _coordinate_sizes(dataset, datasets_dir)
        )
        rows.append(
            f"{number} & {dataset.system} & {coordinates} & {outputs} " + r"\\"
        )
    return "\n".join(rows) + "\n"


def export_table(table: str, output_dir: Path = DEFAULT_OUTPUT) -> Path:
    """Write the summary as a plain UTF-8 text file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / OUTPUT_NAME
    path.write_text(table, encoding="utf-8")
    return path


def export_problem_spec(table: str, output_dir: Path = DEFAULT_OUTPUT) -> Path:
    """Write the problem specification as a plain UTF-8 text file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / PROBLEM_SPEC_OUTPUT_NAME
    path.write_text(table, encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    paths = (
        export_table(build_table(args.datasets_dir, report_failures=True), args.output_dir),
        export_problem_spec(build_problem_spec(args.datasets_dir), args.output_dir),
    )
    for path in paths:
        LOG.info("Exported %s", path)


if __name__ == "__main__":
    main()

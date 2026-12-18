"""Export configured dataset-generation parameters as manuscript LaTeX tables.

Writes one table per simulator to ``Tables/data_generation/sampled`` (sampled
parameters only, LaTeX symbol as Variable) and ``Tables/data_generation/full``
(every parameter, with raw variable names). The editable variable_latex_map.tsv
supplies notation and units. Saved HDF5 parameters are checked against the
current configuration; warnings do not replace configured bounds. No
simulations or solution-array reads occur.
"""
from __future__ import annotations

import importlib
import json
import logging
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from chem_operator.sampling import Constant, Uniform

ROOT = Path(__file__).resolve().parents[1]
# Each problem's ``generate_dataset.py`` sits in the ``experiments`` package.
GENERATORS = ROOT / "experiments" / "src" / "experiments"

DEFAULT_MAPPING = Path(__file__).with_name("variable_latex_map.tsv")
OUTPUT_DIR = ROOT / "paper" / "Tables" / "data_generation"
SAMPLED_OUTPUT_DIR = OUTPUT_DIR / "sampled"
FULL_OUTPUT_DIR = OUTPUT_DIR / "full"
COLUMNS = ["Variable", "Symbol", "Sampling type", "Sampling range", "Unit"]
LOG = logging.getLogger(__name__)


def discover_simulators() -> dict:
    """Import every generator, collecting instances in stable declaration order.

    Importing builds the simulator objects only; datasets are generated under
    each script's ``__main__`` guard, which an import does not run.
    """
    simulators = {}
    for path in sorted(GENERATORS.glob("*/generate_dataset.py")):
        module = importlib.import_module(f"experiments.{path.parent.name}.generate_dataset")
        for obj in vars(module).values():
            if isinstance(obj, type) or not hasattr(obj, "parameter_space") or not hasattr(obj, "name"):
                continue
            if obj.name in simulators and simulators[obj.name] is not obj:
                raise ValueError(f"Duplicate simulator name: {obj.name}")
            simulators[obj.name] = obj
    if not simulators:
        raise ValueError(f"No simulator instances found in {GENERATORS}/*/generate_dataset.py")
    return simulators


def load_mapping(path: Path = DEFAULT_MAPPING) -> pd.DataFrame:
    """Read the editable per-simulator notation and classification registry."""
    mapping = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    required = ["simulator", "variable", "latex", "unit", "category"]
    if not set(required).issubset(mapping.columns):
        raise ValueError(f"{path}: expected columns {required}")
    if mapping.duplicated(["simulator", "variable"]).any():
        raise ValueError(f"{path}: duplicate simulator/variable mappings")
    for row in mapping.itertuples(index=False):
        if row.category not in {"physical", "solver"}:
            raise ValueError(f"Invalid category for {row.simulator}/{row.variable}: {row.category}")
        if not (row.latex.startswith("$") and row.latex.endswith("$") and len(row.latex) > 2):
            raise ValueError(f"LaTeX symbol must be dollar-delimited: {row.simulator}/{row.variable}")
        if not row.unit:
            raise ValueError(f"Missing unit for {row.simulator}/{row.variable}; use 1 or N/A explicitly")
    return mapping.set_index(["simulator", "variable"])


def format_value(value) -> str:
    """Keep small nonzero numbers visible and avoid binary floating-point noise."""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return str(value)
    if isinstance(value, (float, np.floating)):
        return format(value, ".8g")
    return str(value)


def sampling_description(spec) -> tuple[str, str]:
    if isinstance(spec, Constant):
        return "Constant", format_value(spec.value)
    if isinstance(spec, Uniform):
        return "Uniform", f"[{format_value(spec.low)}, {format_value(spec.high)}]"
    raise TypeError(f"Unsupported sampling specification: {type(spec).__name__}")


def build_tables(simulators: dict, mapping: pd.DataFrame, *, sampled_only: bool) -> dict[str, pd.DataFrame]:
    """Return one five-column DataFrame per simulator, without writing files.

    ``sampled_only`` drops constant parameters. Mapping coverage is checked
    even for filtered-out rows.
    """
    tables = {}
    for name, simulator in simulators.items():
        rows = []
        for variable, spec in simulator.parameter_space.items():
            if (name, variable) not in mapping.index:
                raise ValueError(f"Missing mapping for {name}/{variable}")
            if sampled_only and isinstance(spec, Constant):
                continue
            notation = mapping.loc[(name, variable)]
            rows.append([variable, notation["latex"], *sampling_description(spec), notation["unit"]])
        tables[name] = pd.DataFrame(rows, columns=COLUMNS)
    return tables


def _matches(value, expected) -> bool:
    if isinstance(expected, (bool, str)):
        return type(value) is type(expected) and value == expected
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(np.isclose(value, expected, rtol=1e-9, atol=0))
    return False


def validate_datasets(simulators: dict, datasets_dir: Path) -> None:
    """Check only case metadata, aggregating discrepancies per file/parameter."""
    found = {name: set() for name in simulators}
    excluded = []
    for path in sorted(datasets_dir.glob("*/*.h5")):
        with h5py.File(path, "r") as dataset:
            name = dataset.attrs.get("simulator", "")
            split = dataset.attrs.get("split", "")
            if isinstance(name, bytes):
                name = name.decode()
            if isinstance(split, bytes):
                split = split.decode()
            if name not in simulators or split not in {"train", "valid", "test"} or path.name != f"{name}_{split}.h5":
                excluded.append(str(path.relative_to(datasets_dir)))
                continue
            display_path = path.relative_to(datasets_dir)
            found[name].add(split)
            if "cases" not in dataset or not len(dataset["cases"]):
                LOG.warning("%s: no saved cases to validate", display_path)
                continue
            problems = Counter()
            examples = {}
            for case in dataset["cases"].values():
                try:
                    params = json.loads(case.attrs["metadata"])["params"]
                    if not isinstance(params, dict):
                        raise TypeError("params must be a mapping")
                except (KeyError, ValueError, TypeError) as exc:
                    problems[("metadata", "missing or invalid parameter metadata")] += 1
                    examples[("metadata", "missing or invalid parameter metadata")] = str(exc)
                    continue
                for variable, spec in simulators[name].parameter_space.items():
                    problem = None
                    value = params.get(variable)
                    if variable not in params:
                        problem = "missing parameter"
                    elif isinstance(spec, Constant) and not _matches(value, spec.value):
                        problem = f"constant differs from configured {format_value(spec.value)}"
                    elif isinstance(spec, Uniform):
                        if (isinstance(value, bool) or not isinstance(value, (int, float))
                                or not np.isfinite(value) or not spec.low <= value <= spec.high):
                            problem = f"outside configured [{format_value(spec.low)}, {format_value(spec.high)}]"
                    if problem:
                        key = (variable, problem)
                        problems[key] += 1
                        examples.setdefault(key, repr(value))
            for (variable, problem), count in sorted(problems.items()):
                LOG.warning("%s: %s: %s (%d cases; example %s)",
                            display_path, variable, problem, count, examples[(variable, problem)])
    for name, splits in found.items():
        missing = {"train", "valid", "test"} - splits
        if missing:
            LOG.warning("%s: missing dataset splits: %s", name, ", ".join(sorted(missing)))
    if excluded:
        LOG.warning("Excluded %d non-base dataset files: %s", len(excluded), ", ".join(excluded))


_LATEX_ESCAPES = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


def escape_text(value: str) -> str:
    return "".join(_LATEX_ESCAPES.get(char, char) for char in str(value))


def _render_latex_table(table: pd.DataFrame, *, include_raw_variable: bool) -> str:
    """Render a booktabs table with centered columns; mapping math is trusted LaTeX."""
    rendered = table.copy()
    if include_raw_variable:
        rendered["Variable"] = rendered["Variable"].map(lambda variable: rf"\verb|{variable}|")
    else:
        rendered = rendered.drop(columns="Variable").rename(columns={"Symbol": "Variable"})
    for column in ["Sampling type", "Sampling range"]:
        rendered[column] = rendered[column].map(escape_text)
    rendered["Unit"] = rendered["Unit"].map(
        lambda unit: unit if unit.startswith("$") and unit.endswith("$") else escape_text(unit)
    )
    if not rendered.empty and rendered["Sampling type"].eq("Uniform").all():
        rendered = rendered.drop(columns="Sampling type")
    return rendered.to_latex(
        index=False, escape=False, column_format="@{}" + "c" * len(rendered.columns) + "@{}"
    )


def export_tables(
    tables: dict[str, pd.DataFrame], output_dir: Path, *, include_raw_variable: bool
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        path = output_dir / f"{name}.tex"
        path.write_text(_render_latex_table(table, include_raw_variable=include_raw_variable), encoding="utf-8")
        paths.append(path)
    return paths


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    simulators = discover_simulators()
    mapping = load_mapping()
    validate_datasets(simulators, ROOT / "datasets")
    for output_dir, sampled_only in [(SAMPLED_OUTPUT_DIR, True), (FULL_OUTPUT_DIR, False)]:
        tables = build_tables(simulators, mapping, sampled_only=sampled_only)
        for path in export_tables(tables, output_dir, include_raw_variable=not sampled_only):
            LOG.info("Exported %s", path)


if __name__ == "__main__":
    main()

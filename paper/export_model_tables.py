"""Export LaTeX benchmark, timing, epoch, configuration, and sampling tables.

Reads canonical ``ExperimentRunner`` run directories
(``<runs-root>/<problem_id>/<model_id>/<run_id>/``) and optional HDF5 dataset
splits (``--datasets-root``) to generate publication-ready ``booktabs`` LaTeX
tables with:

- An explicit ``Task`` column disambiguating ``rollout`` vs.
  ``operator_cartesian`` (and ``data`` vs. ``physics``) variants.
- Separate ``E_tune`` and executed ``E_train`` columns read directly from
  saved manifests and ``history.csv`` trajectories (never mixing tuning and
  final-training epochs across model families).
- Filtering of ``--max-cases`` smoke runs, unrun directories, and single-seed
  exploratory runs out of primary summary tables (selecting primary multi-seed
  runs before exploratory runs and routing exploratory runs to
  ``model_configs_exploratory.tex`` unless ``--include-exploratory`` is given).
- Offline cost and break-even tables incorporating preprocessing time
  (``T_prep`` / ``preprocessing_seconds``), reference solver timing
  (``T_ref``), and per-case test-set normalization for ``T_inf`` (s/case).
- Explicit ``auto (POD rank at $\\tau_{\\mathrm{POD}}=99.9\\%$)`` labeling for
  ``latent_width = 0`` in ``search_space.tex``.
- ``booktabs``-formatted sampled-parameter tables with zero vertical rules.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import math
import re
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _candidate in (_REPO_ROOT / "src", _REPO_ROOT / "experiments" / "src"):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.append(str(_candidate))

import h5py

from chem_operator._experiments.comparison import (
    MetricSummary,
    RunArtifacts,
    aggregate_metrics,
    load_run,
    read_best_config,
)
from chem_operator.sampling import (
    CallableSample,
    Choice,
    Constant,
    Grid,
    LogUniform,
    Normal,
    ParameterSpec,
    Uniform,
)

POD_VARIANCE_THRESHOLD_PCT = 99.9

# Fallback defaults used only when the ``experiments`` package is not importable.
_FALLBACK_EPOCH_DEFAULTS: dict[str, tuple[int, int]] = {
    "cstr_non_isothermal": (40, 80),
    "pfr_chain": (40, 80),
    "packed_bed_1d": (30, 60),
    "pipe_flow": (20, 40),
    "pipe_flow_transient": (10, 20),
    "pfr_heat": (60, 120),
    "q2d_cmr": (30, 60),
}

_PROBLEM_COMMON_MODULES: dict[str, str] = {
    "cstr_non_isothermal": "experiments.cstr.common",
    "pfr_chain": "experiments.pfr.common",
    "packed_bed_1d": "experiments.packed_bed_1d.common",
    "pipe_flow": "experiments.pipe_flow.common",
    "pipe_flow_transient": "experiments.pipe_flow_transient.common",
    "pfr_heat": "experiments.pfr_heat.common",
    "q2d_cmr": "experiments.q2d.common",
}

_LATEX_ESCAPES: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


@dataclass(frozen=True)
class RunSummary:
    """Aggregated summary of one completed canonical run (flat or multi-seed)."""

    problem_id: str
    task: str
    variant: str
    model_id: str
    run_id: str
    run_dir: Path
    seed_count: int
    seeds: tuple[int, ...]
    tune_epochs: int | None
    configured_final_epochs: int | None
    executed_epochs_min: int | None
    executed_epochs_max: int | None
    parameter_count: int
    relative_l2: MetricSummary | None
    normalized_relative_l2: MetricSummary | None
    data_generation_seconds: float | None
    preprocessing_seconds: float | None
    tuning_seconds: float | None
    final_training_seconds: MetricSummary
    inference_seconds: MetricSummary
    best_config: dict[str, Any]
    completed_at: str = ""
    test_case_count: int | None = None
    reference_case_seconds: float | None = None
    inference_is_per_case: bool = False

    @property
    def task_label(self) -> str:
        if self.variant in ("data", "physics"):
            return f"{self.task} ({self.variant})"
        return self.task

    @property
    def tune_plus_train_seconds(self) -> float | None:
        if self.tuning_seconds is None or self.final_training_seconds.count == 0:
            return None
        return self.tuning_seconds + self.final_training_seconds.mean

    @property
    def prep_tune_train_seconds(self) -> float | None:
        base = self.tune_plus_train_seconds
        if base is None or self.preprocessing_seconds is None:
            return None
        return self.preprocessing_seconds + base

    @property
    def offline_seconds(self) -> float | None:
        base = self.prep_tune_train_seconds
        if base is None or self.data_generation_seconds is None:
            return None
        return self.data_generation_seconds + base

    @property
    def inference_per_case_seconds(self) -> float | None:
        """Per-case inference latency in s/case when units are established."""
        if self.inference_seconds.count == 0:
            return None
        if self.inference_is_per_case:
            return self.inference_seconds.mean
        if self.test_case_count is not None and self.test_case_count > 0:
            return self.inference_seconds.mean / float(self.test_case_count)
        return None


def escape_latex(text: Any) -> str:
    """Escape plain-text tokens for safe LaTeX table rendering in a single pass."""
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in str(text))


def _safe_positive_float(value: Any) -> float:
    if isinstance(value, bool) or value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def infer_task_and_variant(
    manifest: Mapping[str, Any],
    best_config: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """Infer explicit task (``rollout`` vs ``operator_cartesian``) and loss variant."""
    protocol = str(manifest.get("benchmark_protocol_id") or "").strip().lower()
    model_id = str(manifest.get("model_id") or "").strip().lower()

    if "rollout" in protocol:
        task = "rollout"
    elif "field" in protocol or "cartesian" in protocol or "operator" in protocol:
        task = "operator_cartesian"
    elif protocol:
        task = protocol
    elif "rollout" in model_id:
        task = "rollout"
    else:
        task = "operator_cartesian"

    if model_id.endswith("_physics") or (
        "physics" in model_id and not model_id.endswith("_data")
    ):
        variant = "physics"
    elif model_id.endswith("_data"):
        variant = "data"
    else:
        cfg = best_config or {}
        physics_keys = (
            "physics_weight",
            "constraint_weight",
            "lambda_f",
            "lambda_g",
            "lambda_s",
            "lambda_bc",
        )
        if any(_safe_positive_float(cfg.get(k)) > 0.0 for k in physics_keys):
            variant = "physics"
        else:
            variant = "standard"
    return task, variant


def _read_tuning_max_iteration(run_dir: Path) -> int | None:
    trials_path = run_dir / "tuning_trials.csv"
    if not trials_path.is_file():
        return None
    max_iter: int | None = None
    with trials_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            raw = row.get("training_iteration")
            if raw not in (None, ""):
                try:
                    val = int(float(raw))
                except ValueError:
                    continue
                max_iter = val if max_iter is None else max(max_iter, val)
    return max_iter


def _member_executed_epochs(member: RunArtifacts) -> int | None:
    """Return authoritative executed epoch count or terminal positive history epoch.

    Prefers ``training_metadata["executed_epochs"]`` (and
    ``provenance["executed_epochs"]``) when recorded. Otherwise uses the
    terminal positive epoch number in ``member.history`` (handling sparse
    logging intervals and ignoring epoch-0 initial evaluations). Returns
    ``None`` when history cannot establish executed epochs.
    """
    tm = member.manifest.get("training_metadata") or {}
    explicit = tm.get("executed_epochs")
    if explicit is None:
        explicit = (member.manifest.get("provenance") or {}).get("executed_epochs")
    if explicit is not None and not isinstance(explicit, bool):
        return int(explicit)
    if member.history:
        positive_epochs = [int(event.epoch) for event in member.history if int(event.epoch) > 0]
        if positive_epochs:
            return max(positive_epochs)
    return None


def _summarize_values(values: Sequence[float]) -> MetricSummary:
    vals = tuple(float(v) for v in values)
    if not vals:
        return MetricSummary(0.0, 0.0, 0, ())
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return MetricSummary(statistics.fmean(vals), std, len(vals), vals)


def load_canonical_epoch_defaults() -> dict[str, tuple[int, int]]:
    """Load canonical ``(tune_epochs, final_epochs)`` defaults from ``experiments.*.common``."""
    defaults: dict[str, tuple[int, int]] = dict(_FALLBACK_EPOCH_DEFAULTS)
    for problem_id, mod_name in _PROBLEM_COMMON_MODULES.items():
        try:
            mod = importlib.import_module(mod_name)
        except ImportError as exc:
            print(
                f"[warn] skipping epoch defaults for {problem_id} ({mod_name}): {exc}",
                file=sys.stderr,
            )
            continue
        problem = getattr(mod, "PROBLEM", None)
        tune_ep = getattr(mod, "TUNE_EPOCHS", None)
        if tune_ep is None and problem is not None:
            tune_ep = getattr(problem, "tune_epochs", None)
        if tune_ep is not None:
            tune_int = int(tune_ep)
            final_ep = getattr(mod, "FINAL_EPOCHS", 2 * tune_int)
            defaults[problem_id] = (tune_int, int(final_ep))
    return defaults


def load_canonical_sampled_spaces() -> tuple[
    dict[str, Mapping[str, ParameterSpec]],
    dict[str, Mapping[str, str]],
]:
    """Load canonical dataset-generator parameter spaces from ``experiments``."""
    specs: list[tuple[str, str, str, Mapping[str, str]]] = [
        (
            "cstr",
            "experiments.cstr.generate_dataset",
            "cstr_non_isothermal_simulator",
            {
                "T0": "K",
                "P0": "Pa",
                "phi": "-",
                "reactive_fraction": "-",
                "reactor_volume": "m^3",
                "residence_time": "s",
                "ambient_temperature": "K",
                "wall_area": "m^2",
                "heat_transfer_coefficient": "W/(m^2 K)",
                "t_final": "s",
            },
        ),
        (
            "pfr",
            "experiments.pfr.generate_dataset",
            "pfr_chain_param_space",
            {
                "T0": "K",
                "P0": "Pa",
                "phi": "-",
                "ar_o2_ratio": "-",
                "u0": "m/s",
                "length": "m",
                "area": "m^2",
            },
        ),
        (
            "packed_bed_1d",
            "experiments.packed_bed_1d.generate_dataset",
            "packed_bed_simulator",
            {
                "T0": "K",
                "P0": "Pa",
                "inlet_velocity": "m/s",
                "inlet_nh3_mole_fraction": "-",
                "wall_temperature": "K",
                "length": "m",
                "radius": "m",
                "porosity": "-",
                "particle_diameter": "m",
            },
        ),
        (
            "pipe_flow",
            "experiments.pipe_flow.generate_dataset",
            "pipe_flow_simulator",
            {
                "radius": "m",
                "length": "m",
                "pressure_drop": "Pa",
                "dynamic_viscosity": "Pa s",
                "density": "kg/m^3",
            },
        ),
        (
            "pipe_flow_transient",
            "experiments.pipe_flow_transient.generate_dataset",
            "pipe_flow_transient_simulator",
            {
                "radius": "m",
                "length": "m",
                "pressure_drop": "Pa",
                "dynamic_viscosity": "Pa s",
                "density": "kg/m^3",
                "max_fourier_number": "-",
            },
        ),
        (
            "pfr_heat",
            "experiments.pfr_heat.generate_dataset",
            "pfr_heat_simulator",
            {
                "inlet_flow_a": "mol/s",
                "inlet_concentration_a": "mol/m^3",
                "inlet_temperature": "K",
                "outer_temperature": "K",
                "volumetric_heat_transfer": "W/(m^3 K)",
                "wall_aspect_ratio_sq": "-",
                "interface_biot": "-",
                "inner_radius": "m",
                "outer_radius": "m",
            },
        ),
        (
            "q2d_cmr",
            "experiments.q2d.generate_dataset",
            "q2d_parameter_space",
            {
                "T0": "K",
                "P0": "Pa",
                "sccm": "sccm",
            },
        ),
    ]
    spaces: dict[str, Mapping[str, ParameterSpec]] = {}
    units: dict[str, Mapping[str, str]] = {}
    for name, mod_name, attr_name, unit_map in specs:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError as exc:
            print(
                f"[warn] skipping sampled parameter space for {name} ({mod_name}): {exc}",
                file=sys.stderr,
            )
            continue
        obj = getattr(mod, attr_name)
        if callable(obj):
            obj = obj()
        param_space = getattr(obj, "parameter_space", obj)
        if isinstance(param_space, Mapping) and param_space:
            spaces[name] = dict(param_space)
            units[name] = dict(unit_map)
    return spaces, units


def load_canonical_search_spaces() -> list[tuple[str, str, str, Mapping[str, Any]]]:
    """Load canonical model hyperparameter search spaces from ``experiments``."""
    entries: list[tuple[str, str, str, Mapping[str, Any]]] = []
    targets: list[tuple[str, str, str, str, tuple[Any, ...], dict[str, Any]]] = [
        ("cstr_non_isothermal", "operator_cartesian", "deeponet", "experiments.cstr.deeponet", (), {}),
        ("cstr_non_isothermal", "operator_cartesian", "pod_deeponet", "experiments.cstr.pod_deeponet", (0,), {}),
        ("cstr_non_isothermal", "operator_cartesian", "fno", "experiments.cstr.fno", (), {}),
        ("pfr_chain", "operator_cartesian", "deeponet", "experiments.pfr.deeponet", (), {}),
        ("pfr_chain", "operator_cartesian", "pod_deeponet", "experiments.pfr.pod_deeponet", (0,), {}),
        ("pfr_chain", "operator_cartesian", "fno", "experiments.pfr.fno", (), {}),
        ("packed_bed_1d", "operator_cartesian", "deeponet", "experiments.packed_bed_1d.deeponet", (), {}),
        ("packed_bed_1d", "operator_cartesian", "pod_deeponet", "experiments.packed_bed_1d.pod_deeponet", (0,), {}),
        ("packed_bed_1d", "operator_cartesian", "fno", "experiments.packed_bed_1d.fno", (), {}),
        ("pipe_flow", "operator_cartesian", "deeponet", "experiments.pipe_flow.deeponet", (), {}),
        ("pipe_flow", "operator_cartesian", "pod_deeponet", "experiments.pipe_flow.pod_deeponet", (0,), {}),
        ("pipe_flow", "operator_cartesian (data)", "physics_deeponet_data", "experiments.pipe_flow.physics_deeponet", (), {"variant": "data"}),
        ("pipe_flow", "operator_cartesian (physics)", "physics_deeponet_physics", "experiments.pipe_flow.physics_deeponet", (), {"variant": "physics"}),
        ("pipe_flow", "operator_cartesian (data)", "fno_data", "experiments.pipe_flow.fno", (), {"variant": "data"}),
        ("pipe_flow", "operator_cartesian (physics)", "fno_physics", "experiments.pipe_flow.fno", (), {"variant": "physics"}),
        ("pipe_flow_transient", "rollout", "rollout_deeponet", "experiments.pipe_flow_transient.rollout_deeponet", (), {}),
        ("pipe_flow_transient", "rollout", "rollout_pod_deeponet", "experiments.pipe_flow_transient.rollout_pod_deeponet", (SimpleNamespace(n_components=0),), {}),
        ("pipe_flow_transient", "rollout", "rollout_fno", "experiments.pipe_flow_transient.rollout_fno", (), {}),
        ("pipe_flow_transient", "rollout (data)", "nemo_deeponet_data", "experiments.pipe_flow_transient.rollout_nemo_deeponet", (), {"variant": "data"}),
        ("pipe_flow_transient", "rollout (physics)", "nemo_deeponet_physics", "experiments.pipe_flow_transient.rollout_nemo_deeponet", (), {"variant": "physics"}),
        ("pipe_flow_transient", "operator_cartesian", "transient_fno", "experiments.pipe_flow_transient.field_fno", (), {}),
        ("pipe_flow_transient", "operator_cartesian (data)", "transient_nemo_fno_data", "experiments.pipe_flow_transient.field_nemo_fno", (), {"variant": "data"}),
        ("pipe_flow_transient", "operator_cartesian (physics)", "transient_nemo_fno_physics", "experiments.pipe_flow_transient.field_nemo_fno", (), {"variant": "physics"}),
        ("pfr_heat", "operator_cartesian (data)", "fno_data", "experiments.pfr_heat.fno", (), {"variant": "data"}),
        ("pfr_heat", "operator_cartesian (physics)", "fno_physics", "experiments.pfr_heat.fno", (), {"variant": "physics"}),
        ("pfr_heat", "operator_cartesian (data)", "deeponet_fno_data", "experiments.pfr_heat.deeponet_fno", (), {"variant": "data"}),
        ("pfr_heat", "operator_cartesian (physics)", "deeponet_fno_physics", "experiments.pfr_heat.deeponet_fno", (), {"variant": "physics"}),
        ("pfr_heat", "operator_cartesian (data)", "pod_deeponet_fno_data", "experiments.pfr_heat.pod_deeponet_fno", (), {"variant": "data", "pod": None}),
        ("pfr_heat", "operator_cartesian (physics)", "pod_deeponet_fno_physics", "experiments.pfr_heat.pod_deeponet_fno", (), {"variant": "physics", "pod": None}),
        ("q2d_cmr", "operator_cartesian", "deeponet", "experiments.q2d.deeponet", (), {}),
        ("q2d_cmr", "operator_cartesian", "pod_deeponet", "experiments.q2d.pod_deeponet", (0,), {}),
        ("q2d_cmr", "operator_cartesian", "fno", "experiments.q2d.fno", (), {}),
        ("q2d_cmr", "operator_cartesian", "tfno", "experiments.q2d.tfno", (), {}),
        ("q2d_cmr", "operator_cartesian", "uno", "experiments.q2d.uno", (), {}),
    ]
    for problem_id, task_label, model_id, mod_name, pos_args, kw_args in targets:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError as exc:
            print(
                f"[warn] skipping search space for {problem_id}/{model_id} ({mod_name}): {exc}",
                file=sys.stderr,
            )
            continue
        fn = getattr(mod, "search_space")
        space = dict(fn(*pos_args, **kw_args))
        if model_id.startswith("pod_deeponet_fno_") and "latent_width" not in space:
            space["latent_width"] = 0
        entries.append((problem_id, task_label, model_id, space))
    return entries


_MESH_SWEEP_STEM_RE = re.compile(r"_\d+_\d+_test$")
_SHA256_RE = re.compile(r"^(?:sha256:)?[0-9a-fA-F]{64}$")


def _is_sweep_split_path(h5_path: Path, root: Path) -> bool:
    rel_parts = h5_path.relative_to(root).parts
    if any("sweep" in part.lower() for part in rel_parts[:-1]):
        return True
    stem = h5_path.stem
    if _MESH_SWEEP_STEM_RE.search(stem):
        return True
    lowered = stem.lower()
    return any(tok in lowered for tok in ("tolerance", "multires", "sweep"))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_sha256(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not _SHA256_RE.match(text):
        return None
    return text.removeprefix("sha256:").lower()


def load_dataset_reference_stats(
    datasets_root: str | Path,
) -> tuple[dict[str, float], dict[str, int]]:
    """Read per-case reference solver wall times and test-case counts from HDF5 test splits.

    Scans ``<datasets_root>/**/*_test.h5`` while skipping resolution/tolerance
    sweep directories and mesh-sweep splits (``*_<nz>_<nr>_test.h5``). Raises
    ``ValueError`` if duplicate non-sweep splits share the same problem stem
    with conflicting contents so ambiguous datasets never overwrite silently.
    """
    ref_times, test_counts, _ = _load_dataset_reference_index(datasets_root)
    return ref_times, test_counts


def _load_dataset_reference_index(
    datasets_root: str | Path,
) -> tuple[dict[str, float], dict[str, int], dict[str, str]]:
    root = Path(datasets_root)
    if not root.is_dir():
        return {}, {}, {}
    ref_times: dict[str, float] = {}
    test_counts: dict[str, int] = {}
    fingerprints: dict[str, str] = {}
    seen_paths: dict[str, Path] = {}
    for h5_path in sorted(root.rglob("*_test.h5")):
        if _is_sweep_split_path(h5_path, root):
            continue
        stem = h5_path.stem
        if not stem.endswith("_test"):
            continue
        problem_key = stem.removesuffix("_test")
        try:
            with h5py.File(h5_path, "r") as h5:
                if "cases" not in h5:
                    continue
                cases = h5["cases"]
                keys = list(cases.keys())
                if not keys:
                    continue
                count = len(keys)
                wall_times: list[float] = []
                for key in keys:
                    raw_meta = cases[key].attrs.get("metadata")
                    if raw_meta is None:
                        continue
                    if isinstance(raw_meta, bytes):
                        raw_meta = raw_meta.decode("utf-8", errors="replace")
                    if isinstance(raw_meta, str):
                        meta = json.loads(raw_meta)
                        wt = meta.get("wall_time")
                        if (
                            isinstance(wt, (int, float))
                            and not isinstance(wt, bool)
                            and math.isfinite(float(wt))
                            and float(wt) >= 0.0
                        ):
                            wall_times.append(float(wt))
                mean_ref = statistics.fmean(wall_times) if wall_times else None
        except (OSError, ValueError, KeyError):
            continue

        fp = _file_sha256(h5_path)
        if problem_key in seen_paths and fingerprints.get(problem_key) != fp:
            raise ValueError(
                f"Ambiguous duplicate test split for {problem_key!r}: "
                f"{seen_paths[problem_key]} vs {h5_path}."
            )
        seen_paths[problem_key] = h5_path
        fingerprints[problem_key] = fp
        test_counts[problem_key] = count
        if mean_ref is not None:
            ref_times[problem_key] = mean_ref
    return ref_times, test_counts, fingerprints


def _opt_non_negative_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval) or fval < 0.0:
        return None
    return fval


def summarize_run(
    run_dir: str | Path,
    *,
    reference_case_seconds: float | None = None,
    test_case_count: int | None = None,
    test_dataset_fingerprint: str | None = None,
    data_generation_seconds_override: float | None = None,
) -> RunSummary:
    """Load one completed canonical run directory into a ``RunSummary``."""
    run = load_run(run_dir, require_complete=True)
    manifest = run.manifest
    best_config = read_best_config(run.path) if (run.path / "best_config.json").is_file() else {}
    members = run.seed_members
    task, variant = infer_task_and_variant(manifest, best_config)

    # Metrics across seed members
    all_metrics = aggregate_metrics(members, split="test")
    rel_l2 = all_metrics.get("relative_l2")
    norm_rel_l2 = all_metrics.get("normalized_relative_l2")

    # Epochs: tuning vs executed final training (strictly separated)
    tuning_budget = manifest.get("tuning_budget") or {}
    raw_tune_epochs = tuning_budget.get("epochs")
    tune_epochs = (
        int(raw_tune_epochs)
        if raw_tune_epochs is not None
        else _read_tuning_max_iteration(run.path)
    )

    raw_cfg_epochs = best_config.get("epochs")
    if raw_cfg_epochs is None:
        raw_cfg_epochs = (manifest.get("provenance") or {}).get("final_epochs")
    configured_final_epochs = int(raw_cfg_epochs) if raw_cfg_epochs is not None else None

    exec_counts = [c for c in (_member_executed_epochs(m) for m in members) if c is not None]
    exec_min = min(exec_counts) if exec_counts else None
    exec_max = max(exec_counts) if exec_counts else None

    # Timings: preserve missing (None) entries without silently coercing to 0.0
    parent_timings = manifest.get("timings") or {}
    data_gen_s = (
        _opt_non_negative_float(data_generation_seconds_override)
        if data_generation_seconds_override is not None
        else _opt_non_negative_float(parent_timings.get("data_generation_seconds"))
    )
    prep_s = _opt_non_negative_float(parent_timings.get("preprocessing_seconds"))
    if prep_s is None:
        member_preps = [
            val
            for m in members
            if (val := _opt_non_negative_float((m.manifest.get("timings") or {}).get("preprocessing_seconds"))) is not None
        ]
        if member_preps:
            prep_s = statistics.fmean(member_preps)
    tune_s = _opt_non_negative_float(parent_timings.get("tuning_seconds"))

    train_vals = [
        val
        for m in members
        if (val := _opt_non_negative_float((m.manifest.get("timings") or {}).get("final_training_seconds"))) is not None
    ]
    inf_vals = [
        val
        for m in members
        if (val := _opt_non_negative_float((m.manifest.get("timings") or {}).get("inference_seconds"))) is not None
    ]
    train_summary = _summarize_values(train_vals)
    inf_summary = _summarize_values(inf_vals)

    param_count = int(
        manifest.get("parameter_count")
        or (members[0].manifest.get("parameter_count") if members else 0)
        or 0
    )

    eval_meta = manifest.get("evaluation_metadata") or {}
    if not eval_meta and members:
        eval_meta = members[0].manifest.get("evaluation_metadata") or {}
    prov = manifest.get("provenance") or {}
    # Prefer the run's own recorded evaluation count and reference time before
    # consulting external dataset splits; reject external stats when real SHA-256
    # test fingerprints disagree.
    saved_test_fp = _normalize_sha256((manifest.get("dataset_fingerprints") or {}).get("test"))
    external_fp = _normalize_sha256(test_dataset_fingerprint)
    fingerprint_compatible = (
        saved_test_fp is None or external_fp is None or saved_test_fp == external_fp
    )
    raw_tc = eval_meta.get("test_case_count", prov.get("test_case_count"))
    if raw_tc is not None and not isinstance(raw_tc, bool):
        resolved_test_cases: int | None = int(raw_tc)
    elif fingerprint_compatible:
        resolved_test_cases = test_case_count
    else:
        resolved_test_cases = None

    raw_ref = eval_meta.get("reference_case_seconds", prov.get("reference_case_seconds"))
    if raw_ref is not None and not isinstance(raw_ref, bool):
        resolved_ref_s: float | None = _opt_non_negative_float(raw_ref)
    elif fingerprint_compatible:
        resolved_ref_s = _opt_non_negative_float(reference_case_seconds)
    else:
        resolved_ref_s = None
    inf_is_per_case = bool(eval_meta.get("inference_is_per_case", False))
    completed_at = str(manifest.get("completed_at") or manifest.get("created_at") or "")

    return RunSummary(
        problem_id=str(manifest["problem_id"]),
        task=task,
        variant=variant,
        model_id=str(manifest["model_id"]),
        run_id=run.path.name,
        run_dir=run.path,
        seed_count=len(members),
        seeds=run.seeds,
        tune_epochs=tune_epochs,
        configured_final_epochs=configured_final_epochs,
        executed_epochs_min=exec_min,
        executed_epochs_max=exec_max,
        parameter_count=param_count,
        relative_l2=rel_l2,
        normalized_relative_l2=norm_rel_l2,
        data_generation_seconds=data_gen_s,
        preprocessing_seconds=prep_s,
        tuning_seconds=tune_s,
        final_training_seconds=train_summary,
        inference_seconds=inf_summary,
        best_config=best_config,
        completed_at=completed_at,
        test_case_count=resolved_test_cases,
        reference_case_seconds=resolved_ref_s,
        inference_is_per_case=inf_is_per_case,
    )


def _is_smoke_run(run_dir: Path) -> bool:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    prov = manifest.get("provenance") or {}
    return prov.get("max_cases") is not None


def discover_completed_runs(
    runs_root: str | Path,
    *,
    latest_only: bool = True,
    exclude_smoke: bool = True,
    reference_case_seconds_by_problem: Mapping[str, float] | None = None,
    test_case_count_by_problem: Mapping[str, int] | None = None,
    test_fingerprint_by_problem: Mapping[str, str] | None = None,
) -> list[RunSummary]:
    """Discover completed runs under ``<runs_root>/<problem>/<model>/<run_id>``.

    Excludes ``--max-cases`` smoke runs when ``exclude_smoke=True``. When
    ``latest_only=True``, selects the latest run per
    ``(problem_id, task_label, model_id)`` so distinct tasks/variants under the
    same model directory never collide.
    """
    root = Path(runs_root)
    if not root.is_dir():
        return []
    all_runs: list[RunSummary] = []
    ref_map = reference_case_seconds_by_problem or {}
    count_map = test_case_count_by_problem or {}
    fp_map = test_fingerprint_by_problem or {}
    for problem_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for model_dir in sorted(m for m in problem_dir.iterdir() if m.is_dir()):
            for run_dir in sorted(r for r in model_dir.iterdir() if r.is_dir()):
                if not (run_dir / "manifest.json").is_file():
                    continue
                if exclude_smoke and _is_smoke_run(run_dir):
                    continue
                try:
                    summary = summarize_run(
                        run_dir,
                        reference_case_seconds=ref_map.get(problem_dir.name),
                        test_case_count=count_map.get(problem_dir.name),
                        test_dataset_fingerprint=fp_map.get(problem_dir.name),
                    )
                except (OSError, ValueError, KeyError):
                    continue
                # Fallback lookup by manifest problem_id without redundant re-reading
                if summary.problem_id != problem_dir.name:
                    new_ref = summary.reference_case_seconds
                    new_cnt = summary.test_case_count
                    if new_ref is None and summary.problem_id in ref_map:
                        new_ref = ref_map[summary.problem_id]
                    if new_cnt is None and summary.problem_id in count_map:
                        new_cnt = count_map[summary.problem_id]
                    if new_ref != summary.reference_case_seconds or new_cnt != summary.test_case_count:
                        summary = replace(
                            summary,
                            reference_case_seconds=new_ref,
                            test_case_count=new_cnt,
                        )
                all_runs.append(summary)

    if not latest_only:
        return sorted(
            all_runs,
            key=lambda s: (s.problem_id, s.task_label, s.model_id, s.run_id),
        )

    by_key: dict[tuple[str, str, str], list[RunSummary]] = {}
    for s in all_runs:
        by_key.setdefault((s.problem_id, s.task_label, s.model_id), []).append(s)

    selected: list[RunSummary] = []
    for group in by_key.values():
        best = max(group, key=lambda s: (s.completed_at, s.run_id))
        selected.append(best)
    return sorted(
        selected,
        key=lambda s: (s.problem_id, s.task_label, s.model_id, s.run_id),
    )


def partition_primary_and_exploratory(
    summaries: Sequence[RunSummary],
    *,
    min_seeds: int | None = None,
    include_exploratory: bool = False,
    deduplicate_latest: bool = True,
) -> tuple[list[RunSummary], list[RunSummary]]:
    """Separate multi-seed primary runs from single-seed exploratory runs.

    Applies primary seed eligibility BEFORE choosing the latest run per
    ``(problem_id, task_label, model_id)`` so a newer single-seed exploratory
    run can never shadow an existing completed multi-seed primary run.
    """
    if include_exploratory:
        if not deduplicate_latest:
            return list(summaries), []
        by_key: dict[tuple[str, str, str], list[RunSummary]] = {}
        for s in summaries:
            by_key.setdefault((s.problem_id, s.task_label, s.model_id), []).append(s)
        picked = [
            max(group, key=lambda s: (s.completed_at, s.run_id))
            for group in by_key.values()
        ]
        return (
            sorted(picked, key=lambda s: (s.problem_id, s.task_label, s.model_id, s.run_id)),
            [],
        )

    threshold = 2 if min_seeds is None else int(min_seeds)

    eligible_primary = [s for s in summaries if s.seed_count >= threshold]
    eligible_exploratory = [s for s in summaries if s.seed_count < threshold]

    if not deduplicate_latest:
        return eligible_primary, eligible_exploratory

    def _latest_per_key(items: Sequence[RunSummary]) -> list[RunSummary]:
        grouped: dict[tuple[str, str, str], list[RunSummary]] = {}
        for item in items:
            grouped.setdefault(
                (item.problem_id, item.task_label, item.model_id), []
            ).append(item)
        return sorted(
            (max(g, key=lambda s: (s.completed_at, s.run_id)) for g in grouped.values()),
            key=lambda s: (s.problem_id, s.task_label, s.model_id, s.run_id),
        )

    return _latest_per_key(eligible_primary), _latest_per_key(eligible_exploratory)


def reconcile_epoch_defaults(
    summaries: Sequence[RunSummary],
    *,
    epoch_defaults: Mapping[str, tuple[int, int]] | None = None,
) -> list[str]:
    """Compare saved configured epochs against canonical ``common.py`` defaults.

    Reports configured-budget overrides separately from early stopping
    (``executed_epochs_max < configured_final_epochs``).
    """
    defaults = (
        dict(epoch_defaults)
        if epoch_defaults is not None
        else load_canonical_epoch_defaults()
    )
    notes: list[str] = []
    for s in summaries:
        pair = defaults.get(s.problem_id)
        if pair is None:
            continue
        default_tune, default_final = pair
        if s.tune_epochs is not None and s.tune_epochs != default_tune:
            notes.append(
                f"{s.problem_id}/{s.model_id} ({s.task_label}): saved E_tune={s.tune_epochs} "
                f"differs from common.py default {default_tune}"
            )
        if (
            s.configured_final_epochs is not None
            and s.configured_final_epochs != default_final
        ):
            notes.append(
                f"{s.problem_id}/{s.model_id} ({s.task_label}): configured E_train={s.configured_final_epochs} "
                f"differs from common.py default {default_final}"
            )
        if (
            s.configured_final_epochs is not None
            and s.executed_epochs_min is not None
            and s.executed_epochs_min < s.configured_final_epochs
        ):
            exec_label = _fmt_epochs(s.executed_epochs_min, s.executed_epochs_max)
            notes.append(
                f"{s.problem_id}/{s.model_id} ({s.task_label}): early stopping triggered "
                f"(executed E_train={exec_label} < configured {s.configured_final_epochs})"
            )
    return notes


def _fmt_sci_number(value: float) -> str:
    if not math.isfinite(value):
        return "--"
    if value == 0.0:
        return "0"
    mantissa_str, exp_str = f"{value:.2e}".split("e")
    exponent = int(exp_str)
    if exponent == 0:
        return mantissa_str
    return rf"{mantissa_str} \times 10^{{{exponent}}}"


def _fmt_seconds(value: float | None, *, in_math: bool = False) -> str:
    if value is None or not math.isfinite(value):
        return "--"
    if value == 0.0:
        return "0"
    if abs(value) < 1.0e-3:
        sci = _fmt_sci_number(value)
        return sci if in_math else f"${sci}$"
    if abs(value) < 1.0:
        return f"{value:.3g}"
    if abs(value) < 100.0:
        return f"{value:.2f}"
    return f"{value:,.1f}"


def _fmt_seconds_summary(summary: MetricSummary | None) -> str:
    if summary is None or summary.count == 0:
        return "--"
    if not math.isfinite(summary.mean) or not math.isfinite(summary.std):
        return "--"
    if summary.count == 1:
        return _fmt_seconds(summary.mean)
    return f"${_fmt_seconds(summary.mean, in_math=True)} \\pm {_fmt_seconds(summary.std, in_math=True)}$"


def _fmt_mean_std(summary: MetricSummary | None, *, sci: bool = False) -> str:
    if summary is None or summary.count == 0:
        return "--"
    if not math.isfinite(summary.mean) or not math.isfinite(summary.std):
        return "--"
    if sci:
        if summary.count == 1:
            return f"${_fmt_sci_number(summary.mean)}$"
        return f"${_fmt_sci_number(summary.mean)} \\pm {_fmt_sci_number(summary.std)}$"
    return _fmt_seconds_summary(summary)


def _fmt_epochs(lo: int | None, hi: int | None) -> str:
    if lo is None or hi is None:
        return "--"
    return str(lo) if lo == hi else f"{lo}--{hi}"


def _booktabs_table(
    headers: Sequence[str],
    colspec: str,
    rows: Sequence[Sequence[str]],
) -> str:
    lines = [
        f"\\begin{{tabular}}{{{colspec}}}",
        "\\toprule",
        " & ".join(headers) + r" \\",
        "\\midrule",
    ]
    for row in rows:
        lines.append(" & ".join(row) + r" \\")
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    return "\n".join(lines)


def _is_zero_sentinel(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return value == 0
    if isinstance(value, str):
        return value.strip() in {"0", "0.0"}
    return False


def _fmt_range_bound(value: float) -> str:
    if not math.isfinite(value):
        return "--"
    if value == 0.0:
        return "0"
    if abs(value) < 1.0e-3 or abs(value) >= 1.0e5:
        return _fmt_sci_number(value)
    return f"{value:g}"


def format_search_space_value(name: str, value: Any) -> str:
    """Format a hyperparameter search-space value for ``search_space.tex``."""
    auto_pod = (
        rf"auto (POD rank at $\tau_{{\mathrm{{POD}}}}={POD_VARIANCE_THRESHOLD_PCT:.1f}\%$)"
    )
    if isinstance(value, (Choice, Grid)):
        vals = ", ".join(format_search_space_value(name, v) for v in value.values)
        return r"\{" + vals + r"\}"
    if isinstance(value, Constant):
        return format_search_space_value(name, value.value)
    if isinstance(value, (Uniform, LogUniform)):
        return f"$[{_fmt_range_bound(float(value.low))}, {_fmt_range_bound(float(value.high))}]$"
    if hasattr(value, "categories"):
        items = list(value.categories)
        if len(items) == 1:
            return format_search_space_value(name, items[0])
        vals = ", ".join(format_search_space_value(name, v) for v in items)
        return r"\{" + vals + r"\}"
    if (
        not isinstance(value, (str, bytes))
        and hasattr(value, "lower")
        and hasattr(value, "upper")
        and not callable(value.lower)
        and not callable(value.upper)
    ):
        return f"$[{_fmt_range_bound(float(value.lower))}, {_fmt_range_bound(float(value.upper))}]$"
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            return format_search_space_value(name, value[0])
        return r"\{" + ", ".join(format_search_space_value(name, v) for v in value) + r"\}"
    if name == "latent_width" and _is_zero_sentinel(value):
        return auto_pod
    return escape_latex(value)


def render_stats_table(summaries: Sequence[RunSummary]) -> str:
    headers = (
        "Problem",
        "Task",
        "Model",
        "Seeds",
        r"Rel.\ $L_2$ (phys.)",
        r"Norm.\ Rel.\ $L_2$",
        "Params",
        r"$T_{\mathrm{prep}}$ (s)",
        r"$T_{\mathrm{tune}} + T_{\mathrm{train}}$ (s)",
        r"$T_{\mathrm{inf}}$ (s)",
    )
    rows = [
        (
            escape_latex(s.problem_id),
            escape_latex(s.task_label),
            escape_latex(s.model_id),
            str(s.seed_count),
            _fmt_mean_std(s.relative_l2, sci=True),
            _fmt_mean_std(s.normalized_relative_l2, sci=True),
            f"{s.parameter_count:,}",
            _fmt_seconds(s.preprocessing_seconds),
            _fmt_seconds(s.tune_plus_train_seconds),
            _fmt_seconds_summary(s.inference_seconds),
        )
        for s in summaries
    ]
    return _booktabs_table(headers, "lllrrrrrrr", rows)


def render_epochs_table(summaries: Sequence[RunSummary]) -> str:
    headers = (
        "Problem",
        "Task",
        "Model",
        r"$E_{\mathrm{tune}}$",
        r"$E_{\mathrm{train}}$ (exec.)",
        r"$E_{\mathrm{train}}$ (cfg.)",
    )
    rows = [
        (
            escape_latex(s.problem_id),
            escape_latex(s.task_label),
            escape_latex(s.model_id),
            str(s.tune_epochs) if s.tune_epochs is not None else "--",
            _fmt_epochs(s.executed_epochs_min, s.executed_epochs_max),
            str(s.configured_final_epochs) if s.configured_final_epochs is not None else "--",
        )
        for s in summaries
    ]
    return _booktabs_table(headers, "lllrrr", rows)


def render_relative_l2_table(summaries: Sequence[RunSummary]) -> str:
    headers = (
        "Problem",
        "Task",
        "Model",
        "Seeds",
        r"Physical Rel.\ $L_2$",
        r"Normalized Rel.\ $L_2$",
    )
    rows = [
        (
            escape_latex(s.problem_id),
            escape_latex(s.task_label),
            escape_latex(s.model_id),
            str(s.seed_count),
            _fmt_mean_std(s.relative_l2, sci=True),
            _fmt_mean_std(s.normalized_relative_l2, sci=True),
        )
        for s in summaries
    ]
    return _booktabs_table(headers, "lllrrr", rows)


def render_parameters_table(summaries: Sequence[RunSummary]) -> str:
    headers = ("Problem", "Task", "Model", "Trainable Parameters")
    rows = [
        (
            escape_latex(s.problem_id),
            escape_latex(s.task_label),
            escape_latex(s.model_id),
            f"{s.parameter_count:,}",
        )
        for s in summaries
    ]
    return _booktabs_table(headers, "lllr", rows)


def render_training_time_table(summaries: Sequence[RunSummary]) -> str:
    headers = (
        "Problem",
        "Task",
        "Model",
        r"$T_{\mathrm{prep}}$ (s)",
        r"$T_{\mathrm{tune}}$ (s)",
        r"$T_{\mathrm{train}}$ (s)",
        r"$T_{\mathrm{prep}} + T_{\mathrm{tune}} + T_{\mathrm{train}}$ (s)",
    )
    rows = [
        (
            escape_latex(s.problem_id),
            escape_latex(s.task_label),
            escape_latex(s.model_id),
            _fmt_seconds(s.preprocessing_seconds),
            _fmt_seconds(s.tuning_seconds),
            _fmt_seconds_summary(s.final_training_seconds),
            _fmt_seconds(s.prep_tune_train_seconds),
        )
        for s in summaries
    ]
    return _booktabs_table(headers, "lllrrrr", rows)


def render_inference_time_table(summaries: Sequence[RunSummary]) -> str:
    headers = ("Problem", "Task", "Model", "Seeds", r"$T_{\mathrm{inf}}$ (s)")
    rows = [
        (
            escape_latex(s.problem_id),
            escape_latex(s.task_label),
            escape_latex(s.model_id),
            str(s.seed_count),
            _fmt_seconds_summary(s.inference_seconds),
        )
        for s in summaries
    ]
    return _booktabs_table(headers, "lllrr", rows)


def render_breakeven_table(summaries: Sequence[RunSummary]) -> str:
    headers = (
        "Problem",
        "Task",
        "Model",
        r"$T_{\mathrm{offline}}$ (s)",
        r"$T_{\mathrm{ref}}$ (s/case)",
        r"$T_{\mathrm{inf}}$ (s/case)",
        r"Break-even $N^*$",
    )
    rows = []
    for s in summaries:
        t_ref = s.reference_case_seconds
        t_inf = s.inference_per_case_seconds
        t_off = s.offline_seconds
        if t_off is not None and t_ref is not None and t_inf is not None and t_ref > t_inf:
            breakeven = f"{t_off / (t_ref - t_inf):,.1f}"
        else:
            breakeven = "--"
        rows.append(
            (
                escape_latex(s.problem_id),
                escape_latex(s.task_label),
                escape_latex(s.model_id),
                _fmt_seconds(t_off),
                _fmt_seconds(t_ref),
                _fmt_seconds(t_inf),
                breakeven,
            )
        )
    return _booktabs_table(headers, "lllrrrr", rows)


def render_model_configs_table(summaries: Sequence[RunSummary]) -> str:
    headers = ("Problem", "Task", "Model", "Seeds", "Selected Configuration")
    rows = []
    for s in summaries:
        pairs = [
            f"{escape_latex(k)}={format_search_space_value(str(k), v)}"
            for k, v in sorted(s.best_config.items())
            if k not in ("seed",)
        ]
        rows.append(
            (
                escape_latex(s.problem_id),
                escape_latex(s.task_label),
                escape_latex(s.model_id),
                str(s.seed_count),
                ", ".join(pairs) if pairs else "--",
            )
        )
    return _booktabs_table(headers, "lllrl", rows)


def render_search_space_table(
    entries: Sequence[tuple[str, str, str, Mapping[str, Any]]],
) -> str:
    """Render hyperparameter search-space definitions with explicit POD rank labels."""
    headers = ("Problem", "Task", "Model", "Parameter", "Search Range / Value")
    rows = []
    for problem_id, task_label, model_id, space in entries:
        for param_name, spec in sorted(space.items()):
            rows.append(
                (
                    escape_latex(problem_id),
                    escape_latex(task_label),
                    escape_latex(model_id),
                    escape_latex(param_name),
                    format_search_space_value(str(param_name), spec),
                )
            )
    return _booktabs_table(headers, "lllll", rows)


def _describe_parameter_spec(spec: ParameterSpec) -> tuple[str, str]:
    if isinstance(spec, Constant):
        return ("Constant", escape_latex(spec.value))
    if isinstance(spec, Uniform):
        return ("Uniform", f"$[{spec.low:g}, {spec.high:g}]$")
    if isinstance(spec, LogUniform):
        return ("Log-uniform", f"$[{spec.low:g}, {spec.high:g}]$")
    if isinstance(spec, Normal):
        desc = f"$\\mathcal{{N}}({spec.mean:g}, {spec.std:g}^2)$"
        if spec.clip is not None:
            desc += f" clipped to $[{spec.clip[0]:g}, {spec.clip[1]:g}]$"
        return ("Normal", desc)
    if isinstance(spec, Choice):
        vals = ", ".join(escape_latex(v) for v in spec.values)
        return ("Choice", r"\{" + vals + r"\}")
    if isinstance(spec, Grid):
        vals = ", ".join(escape_latex(v) for v in spec.values)
        return ("Grid", r"\{" + vals + r"\}")
    if isinstance(spec, CallableSample):
        return ("Callable", "Custom sampler")
    return (escape_latex(type(spec).__name__), escape_latex(spec))


def render_sampled_parameter_table(
    parameter_space: Mapping[str, ParameterSpec],
    *,
    units: Mapping[str, str] | None = None,
) -> str:
    """Render a ``booktabs`` sampled-parameter table with zero vertical rules."""
    headers = ("Parameter", "Distribution", "Range / Values", "Unit")
    rows = []
    for name, spec in parameter_space.items():
        dist, range_desc = _describe_parameter_spec(spec)
        unit = (units or {}).get(name, "--")
        rows.append((escape_latex(name), dist, range_desc, escape_latex(unit)))
    return _booktabs_table(headers, "llll", rows)


def export_tables(
    runs_root: str | Path,
    output_dir: str | Path,
    *,
    min_seeds: int | None = None,
    include_exploratory: bool = False,
    datasets_root: str | Path | None = None,
    reference_case_seconds_by_problem: Mapping[str, float] | None = None,
    test_case_count_by_problem: Mapping[str, int] | None = None,
    sampled_spaces: Mapping[str, Mapping[str, ParameterSpec]] | None = None,
    sampled_units: Mapping[str, Mapping[str, str]] | None = None,
    search_spaces: Sequence[tuple[str, str, str, Mapping[str, Any]]] | None = None,
    summaries: Sequence[RunSummary] | None = None,
) -> dict[str, Path]:
    """Export all canonical LaTeX tables and return a map of filename to path."""
    ref_map: dict[str, float] = {}
    count_map: dict[str, int] = {}
    fp_map: dict[str, str] = {}
    if datasets_root is not None:
        ds_ref, ds_counts, ds_fps = _load_dataset_reference_index(datasets_root)
        ref_map.update(ds_ref)
        count_map.update(ds_counts)
        fp_map.update(ds_fps)
    if reference_case_seconds_by_problem:
        ref_map.update(reference_case_seconds_by_problem)
    if test_case_count_by_problem:
        count_map.update(test_case_count_by_problem)

    all_summaries = (
        list(summaries)
        if summaries is not None
        else discover_completed_runs(
            runs_root,
            latest_only=False,
            reference_case_seconds_by_problem=ref_map or None,
            test_case_count_by_problem=count_map or None,
            test_fingerprint_by_problem=fp_map or None,
        )
    )
    primary, exploratory = partition_primary_and_exploratory(
        all_summaries,
        min_seeds=min_seeds,
        include_exploratory=include_exploratory,
        deduplicate_latest=True,
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}
    outputs: dict[str, str] = {
        "stats.tex": render_stats_table(primary),
        "epochs.tex": render_epochs_table(primary),
        "Relative_L2_Error.tex": render_relative_l2_table(primary),
        "Model_parameters.tex": render_parameters_table(primary),
        "T_tune_T_train_s.tex": render_training_time_table(primary),
        "T_inf_s.tex": render_inference_time_table(primary),
        "breakeven_evaluations.tex": render_breakeven_table(primary),
        "model_configs.tex": render_model_configs_table(primary),
    }
    exploratory_path = out / "model_configs_exploratory.tex"
    if exploratory:
        outputs["model_configs_exploratory.tex"] = render_model_configs_table(exploratory)
    elif exploratory_path.is_file():
        exploratory_path.unlink()
    if search_spaces is not None:
        outputs["search_space.tex"] = render_search_space_table(search_spaces)

    for name, content in outputs.items():
        dest = out / name
        dest.write_text(content, encoding="utf-8")
        written[name] = dest

    if sampled_spaces:
        sampled_dir = out / "data_generation" / "sampled"
        sampled_dir.mkdir(parents=True, exist_ok=True)
        for problem_name, space in sampled_spaces.items():
            dest = sampled_dir / f"{problem_name}.tex"
            dest.write_text(
                render_sampled_parameter_table(
                    space, units=(sampled_units or {}).get(problem_name)
                ),
                encoding="utf-8",
            )
            written[f"data_generation/sampled/{problem_name}.tex"] = dest

    return written


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-root",
        type=Path,
        default=Path("artifacts/runs"),
        help="Root directory of canonical experiment runs.",
    )
    parser.add_argument(
        "--datasets-root",
        type=Path,
        default=None,
        help="Optional root directory of HDF5 dataset splits for T_ref and test-case counts.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/tables"),
        help="Destination directory for exported LaTeX tables.",
    )
    parser.add_argument(
        "--min-seeds",
        type=int,
        default=None,
        help="Minimum completed seeds required for primary summary tables "
        "(default: 2; pass --min-seeds 1 or --include-exploratory for single-seed runs).",
    )
    parser.add_argument(
        "--include-exploratory",
        action="store_true",
        help="Keep single-seed exploratory runs in primary tables rather than "
        "routing them to model_configs_exploratory.tex.",
    )
    parser.add_argument(
        "--no-sampled-tables",
        action="store_true",
        help="Skip exporting canonical data_generation/sampled/*.tex tables.",
    )
    parser.add_argument(
        "--no-search-space",
        action="store_true",
        help="Skip exporting canonical search_space.tex.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Path]:
    args = _build_parser().parse_args(argv)
    ref_map: dict[str, float] = {}
    count_map: dict[str, int] = {}
    fp_map: dict[str, str] = {}
    if args.datasets_root is not None:
        ref_map, count_map, fp_map = _load_dataset_reference_index(args.datasets_root)

    all_summaries = discover_completed_runs(
        args.runs_root,
        latest_only=False,
        reference_case_seconds_by_problem=ref_map or None,
        test_case_count_by_problem=count_map or None,
        test_fingerprint_by_problem=fp_map or None,
    )
    primary, _ = partition_primary_and_exploratory(
        all_summaries,
        min_seeds=args.min_seeds,
        include_exploratory=args.include_exploratory,
        deduplicate_latest=True,
    )
    for note in reconcile_epoch_defaults(primary):
        print(f"[epoch-note] {note}")

    sampled_spaces = None
    sampled_units = None
    if not args.no_sampled_tables:
        sampled_spaces, sampled_units = load_canonical_sampled_spaces()
    search_spaces = None if args.no_search_space else load_canonical_search_spaces()

    written = export_tables(
        args.runs_root,
        args.output_dir,
        min_seeds=args.min_seeds,
        include_exploratory=args.include_exploratory,
        sampled_spaces=sampled_spaces or None,
        sampled_units=sampled_units or None,
        search_spaces=search_spaces or None,
        summaries=all_summaries,
    )
    for rel, path in sorted(written.items()):
        print(f"Wrote {rel} -> {path}")
    return written


if __name__ == "__main__":
    main()

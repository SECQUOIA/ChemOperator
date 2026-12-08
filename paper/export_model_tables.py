"""Export LaTeX benchmark, timing, epoch, configuration, and sampling tables.

Reads canonical ``ExperimentRunner`` run directories
(``<runs-root>/<problem_id>/<model_id>/<run_id>/``) and optional HDF5 dataset
splits to generate publication-ready ``booktabs`` LaTeX tables with:

- An explicit ``Task`` column disambiguating ``rollout`` vs.
  ``operator_cartesian`` (and ``data`` vs. ``physics``) variants.
- Separate ``E_tune`` and executed ``E_train`` columns read directly from
  saved manifests and ``history.csv`` trajectories (never mixing tuning and
  final-training epochs across model families).
- Filtering of unrun and single-seed exploratory runs out of primary summary
  tables (routing exploratory runs to ``model_configs_exploratory.tex`` unless
  ``--include-exploratory`` is given).
- Offline cost and break-even tables incorporating preprocessing time
  (``T_prep`` / ``preprocessing_seconds``) alongside data generation, tuning,
  and training costs.
- Explicit ``auto (POD rank at $\\tau_{\\mathrm{POD}}=99.9\\%$)`` labeling for
  ``latent_width = 0`` in ``search_space.tex``.
- ``booktabs``-formatted sampled-parameter tables with zero vertical rules.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

# Canonical problem-level tune-epoch defaults (final default is 2 * TUNE_EPOCHS).
PROBLEM_TUNE_EPOCH_DEFAULTS: dict[str, int] = {
    "cstr_non_isothermal": 40,
    "pfr_chain": 40,
    "packed_bed_1d": 30,
    "pipe_flow": 20,
    "pipe_flow_transient": 10,
    "pfr_heat": 60,
    "q2d_cmr": 30,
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
    data_generation_seconds: float
    preprocessing_seconds: float
    tuning_seconds: float
    final_training_seconds: MetricSummary
    inference_seconds: MetricSummary
    best_config: dict[str, Any]
    test_case_count: int | None = None
    reference_case_seconds: float | None = None

    @property
    def task_label(self) -> str:
        if self.variant in ("data", "physics"):
            return f"{self.task} ({self.variant})"
        return self.task

    @property
    def offline_seconds(self) -> float:
        return (
            self.data_generation_seconds
            + self.preprocessing_seconds
            + self.tuning_seconds
            + self.final_training_seconds.mean
        )

    @property
    def tune_plus_train_seconds(self) -> float:
        return self.tuning_seconds + self.final_training_seconds.mean


def escape_latex(text: Any) -> str:
    """Escape plain-text tokens for safe LaTeX table rendering."""
    raw = str(text)
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    )
    for old, new in replacements:
        raw = raw.replace(old, new)
    return raw


def infer_task_and_variant(
    manifest: Mapping[str, Any],
    best_config: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """Infer explicit task (``rollout`` vs ``operator_cartesian``) and loss variant."""
    protocol = str(manifest.get("benchmark_protocol_id", "")).lower()
    model_id = str(manifest.get("model_id", "")).lower()

    if "rollout" in protocol or "rollout" in model_id:
        task = "rollout"
    elif "field" in protocol or "cartesian" in protocol or "operator" in protocol:
        task = "operator_cartesian"
    elif protocol:
        task = protocol
    else:
        task = "operator_cartesian"

    if model_id.endswith("_physics") or "physics" in model_id and not model_id.endswith("_data"):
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
        if any(float(cfg.get(k, 0.0) or 0.0) > 0.0 for k in physics_keys):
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
    tm = member.manifest.get("training_metadata") or {}
    if tm.get("executed_epochs") is not None:
        return int(tm["executed_epochs"])
    if member.history:
        return len({event.epoch for event in member.history})
    return None


def _summarize_values(values: Sequence[float]) -> MetricSummary:
    vals = tuple(float(v) for v in values)
    if not vals:
        return MetricSummary(0.0, 0.0, 0, ())
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return MetricSummary(statistics.fmean(vals), std, len(vals), vals)


def summarize_run(
    run_dir: str | Path,
    *,
    reference_case_seconds: float | None = None,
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
    tune_epochs = int(raw_tune_epochs) if raw_tune_epochs is not None else _read_tuning_max_iteration(run.path)

    raw_cfg_epochs = best_config.get("epochs")
    if raw_cfg_epochs is None:
        raw_cfg_epochs = (manifest.get("provenance") or {}).get("final_epochs")
    configured_final_epochs = int(raw_cfg_epochs) if raw_cfg_epochs is not None else None

    exec_counts = [c for c in (_member_executed_epochs(m) for m in members) if c is not None]
    exec_min = min(exec_counts) if exec_counts else None
    exec_max = max(exec_counts) if exec_counts else None

    # Timings
    parent_timings = manifest.get("timings") or {}
    data_gen_s = (
        float(data_generation_seconds_override)
        if data_generation_seconds_override is not None
        else float(parent_timings.get("data_generation_seconds") or 0.0)
    )
    prep_s = float(parent_timings.get("preprocessing_seconds") or 0.0)
    if prep_s == 0.0:
        member_preps = [
            float((m.manifest.get("timings") or {}).get("preprocessing_seconds") or 0.0)
            for m in members
        ]
        if any(v > 0.0 for v in member_preps):
            prep_s = statistics.fmean(member_preps)
    tune_s = float(parent_timings.get("tuning_seconds") or 0.0)
    train_summary = _summarize_values(
        [float((m.manifest.get("timings") or {}).get("final_training_seconds") or 0.0) for m in members]
    )
    inf_summary = _summarize_values(
        [float((m.manifest.get("timings") or {}).get("inference_seconds") or 0.0) for m in members]
    )
    param_count = int(manifest.get("parameter_count") or members[0].manifest.get("parameter_count") or 0)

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
        reference_case_seconds=reference_case_seconds,
    )


def discover_completed_runs(
    runs_root: str | Path,
    *,
    latest_only: bool = True,
) -> list[RunSummary]:
    """Discover completed runs under ``<runs_root>/<problem>/<model>/<run_id>``."""
    root = Path(runs_root)
    if not root.is_dir():
        return []
    discovered: list[RunSummary] = []
    for problem_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for model_dir in sorted(m for m in problem_dir.iterdir() if m.is_dir()):
            candidates: list[tuple[str, str, RunSummary]] = []
            for run_dir in sorted(r for r in model_dir.iterdir() if r.is_dir()):
                if not (run_dir / "manifest.json").is_file():
                    continue
                try:
                    summary = summarize_run(run_dir)
                except (OSError, ValueError, KeyError):
                    continue
                manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
                stamp = str(manifest.get("completed_at") or manifest.get("created_at") or "")
                candidates.append((stamp, run_dir.name, summary))
            if not candidates:
                continue
            if latest_only:
                best = max(candidates, key=lambda item: (item[0], item[1]))
                discovered.append(best[2])
            else:
                discovered.extend(item[2] for item in candidates)
    return sorted(discovered, key=lambda s: (s.problem_id, s.task_label, s.model_id, s.run_id))


def partition_primary_and_exploratory(
    summaries: Sequence[RunSummary],
    *,
    min_seeds: int | None = None,
    include_exploratory: bool = False,
) -> tuple[list[RunSummary], list[RunSummary]]:
    """Separate multi-seed primary runs from single-seed exploratory runs.

    When ``min_seeds`` is ``None``, automatically sets the primary threshold to
    ``2`` if any run has multiple seeds (so single-seed exploratory runs move to
    the exploratory appendix table), or ``1`` if all runs are single-seed.
    """
    if include_exploratory:
        return list(summaries), []
    threshold = min_seeds
    if threshold is None:
        threshold = 2 if any(s.seed_count > 1 for s in summaries) else 1
    primary = [s for s in summaries if s.seed_count >= threshold]
    exploratory = [s for s in summaries if s.seed_count < threshold]
    return primary, exploratory


def reconcile_epoch_defaults(summaries: Sequence[RunSummary]) -> list[str]:
    """Return human-readable notes where saved runs differ from ``common.py`` defaults."""
    notes: list[str] = []
    for s in summaries:
        default_tune = PROBLEM_TUNE_EPOCH_DEFAULTS.get(s.problem_id)
        if default_tune is None:
            continue
        default_final = 2 * default_tune
        if s.tune_epochs is not None and s.tune_epochs != default_tune:
            notes.append(
                f"{s.problem_id}/{s.model_id} ({s.task_label}): saved E_tune={s.tune_epochs} "
                f"differs from common.py default {default_tune}"
            )
        if s.executed_epochs_max is not None and s.executed_epochs_max != default_final:
            notes.append(
                f"{s.problem_id}/{s.model_id} ({s.task_label}): executed E_train={s.executed_epochs_max} "
                f"differs from common.py default 2x={default_final}"
            )
    return notes


def _fmt_mean_std(summary: MetricSummary | None, *, sci: bool = False) -> str:
    if summary is None or summary.count == 0:
        return "--"
    if sci:
        if summary.count == 1:
            return f"${summary.mean:.2e}$"
        return f"${summary.mean:.2e} \\pm {summary.std:.2e}$"
    if summary.count == 1:
        return f"{summary.mean:.3g}"
    return f"${summary.mean:.3g} \\pm {summary.std:.2g}$"


def _fmt_seconds(value: float) -> str:
    if value == 0.0:
        return "0"
    if value < 1.0:
        return f"{value:.3g}"
    if value < 100.0:
        return f"{value:.2f}"
    return f"{value:,.1f}"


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


def format_search_space_value(name: str, value: Any) -> str:
    """Format a hyperparameter search-space value for ``search_space.tex``."""
    if name == "latent_width" and value == 0:
        return rf"auto (POD rank at $\tau_{{\mathrm{{POD}}}}={POD_VARIANCE_THRESHOLD_PCT:.1f}\%$)"
    if isinstance(value, (list, tuple)):
        return r"\{" + ", ".join(escape_latex(v) for v in value) + r"\}"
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
            _fmt_mean_std(s.inference_seconds, sci=False),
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
            _fmt_mean_std(s.final_training_seconds),
            _fmt_seconds(s.preprocessing_seconds + s.tune_plus_train_seconds),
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
            _fmt_mean_std(s.inference_seconds),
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
        t_inf = s.inference_seconds.mean
        if t_ref is not None and t_ref > t_inf:
            breakeven = f"{s.offline_seconds / (t_ref - t_inf):,.1f}"
        else:
            breakeven = "--"
        rows.append(
            (
                escape_latex(s.problem_id),
                escape_latex(s.task_label),
                escape_latex(s.model_id),
                _fmt_seconds(s.offline_seconds),
                _fmt_seconds(t_ref) if t_ref is not None else "--",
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
    sampled_spaces: Mapping[str, Mapping[str, ParameterSpec]] | None = None,
    sampled_units: Mapping[str, Mapping[str, str]] | None = None,
    search_spaces: Sequence[tuple[str, str, str, Mapping[str, Any]]] | None = None,
) -> dict[str, Path]:
    """Export all canonical LaTeX tables and return a map of filename to path."""
    summaries = discover_completed_runs(runs_root)
    primary, exploratory = partition_primary_and_exploratory(
        summaries, min_seeds=min_seeds, include_exploratory=include_exploratory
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
    if exploratory:
        outputs["model_configs_exploratory.tex"] = render_model_configs_table(exploratory)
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
        "(default: 2 when multi-seed runs are present, else 1).",
    )
    parser.add_argument(
        "--include-exploratory",
        action="store_true",
        help="Keep single-seed exploratory runs in primary tables rather than "
        "routing them to model_configs_exploratory.tex.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Path]:
    args = _build_parser().parse_args(argv)
    summaries = discover_completed_runs(args.runs_root)
    for note in reconcile_epoch_defaults(summaries):
        print(f"[epoch-note] {note}")
    written = export_tables(
        args.runs_root,
        args.output_dir,
        min_seeds=args.min_seeds,
        include_exploratory=args.include_exploratory,
    )
    for rel, path in sorted(written.items()):
        print(f"Wrote {rel} -> {path}")
    return written


if __name__ == "__main__":
    main()

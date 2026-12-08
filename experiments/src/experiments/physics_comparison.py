"""Unified data-only vs. physics-informed comparison tables and run-matching checks.

Pairs completed ``*_data`` and ``*_physics`` canonical run directories across
steady pipe flow, transient pipe flow (field and rollout tasks), and PFR with
wall heat conduction. Reports held-out data relative L2 error, shared-stencil
PDE/BC residuals (separating recursive-trajectory residuals from teacher-forced
rollout residuals, alongside analytical/reference discrete residual baselines),
offline training cost (``T_tune + T_train``, plus ``T_prep``), and ``T_inf``.

Also provides :func:`verify_matched_runs` to guarantee that tuning-progress
comparison figures are generated from the exact frozen runs reported in summary
tables.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from chem_operator.experiments import (
    MetricSummary,
    RunArtifacts,
    load_run,
)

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

# Expected (problem_id, task, base_architecture, variant) matrix for the
# complete physics-informed benchmark (Issue #49).
EXPECTED_PHYSICS_BENCHMARK_ENTRIES: tuple[tuple[str, str, str, str], ...] = (
    ("pipe_flow", "operator_cartesian", "fno", "data"),
    ("pipe_flow", "operator_cartesian", "fno", "physics"),
    ("pipe_flow", "operator_cartesian", "physics_deeponet", "data"),
    ("pipe_flow", "operator_cartesian", "physics_deeponet", "physics"),
    ("pipe_flow_transient", "operator_cartesian", "field_physics_fno", "data"),
    ("pipe_flow_transient", "operator_cartesian", "field_physics_fno", "physics"),
    ("pipe_flow_transient", "operator_cartesian", "field_physics_deeponet", "data"),
    ("pipe_flow_transient", "operator_cartesian", "field_physics_deeponet", "physics"),
    ("pipe_flow_transient", "operator_cartesian", "field_physics_pod_deeponet", "data"),
    ("pipe_flow_transient", "operator_cartesian", "field_physics_pod_deeponet", "physics"),
    ("pipe_flow_transient", "rollout", "rollout_physics_fno", "data"),
    ("pipe_flow_transient", "rollout", "rollout_physics_fno", "physics"),
    ("pipe_flow_transient", "rollout", "rollout_physics_deeponet", "data"),
    ("pipe_flow_transient", "rollout", "rollout_physics_deeponet", "physics"),
    ("pipe_flow_transient", "rollout", "rollout_physics_pod_deeponet", "data"),
    ("pipe_flow_transient", "rollout", "rollout_physics_pod_deeponet", "physics"),
    ("pfr_heat", "operator_cartesian", "fno", "data"),
    ("pfr_heat", "operator_cartesian", "fno", "physics"),
    ("pfr_heat", "operator_cartesian", "deeponet_fno", "data"),
    ("pfr_heat", "operator_cartesian", "deeponet_fno", "physics"),
    ("pfr_heat", "operator_cartesian", "pod_deeponet_fno", "data"),
    ("pfr_heat", "operator_cartesian", "pod_deeponet_fno", "physics"),
)


def escape_latex(text: Any) -> str:
    """Escape plain-text tokens for LaTeX table rendering in a single pass."""
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in str(text))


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


def _summarize_values(values: Sequence[float]) -> MetricSummary | None:
    vals = tuple(float(v) for v in values if math.isfinite(float(v)))
    if not vals:
        return None
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return MetricSummary(statistics.fmean(vals), std, len(vals), vals)


def _fmt_sci(value: float) -> str:
    if not math.isfinite(value):
        return "--"
    if value == 0.0:
        return "0"
    mantissa, exp = f"{value:.2e}".split("e")
    exponent = int(exp)
    if exponent == 0:
        return mantissa
    return rf"{mantissa} \times 10^{{{exponent}}}"


def _fmt_metric_sci(summary: MetricSummary | None) -> str:
    if summary is None or summary.count == 0:
        return "--"
    if not math.isfinite(summary.mean) or not math.isfinite(summary.std):
        return "--"
    if summary.count == 1:
        return f"${_fmt_sci(summary.mean)}$"
    return f"${_fmt_sci(summary.mean)} \\pm {_fmt_sci(summary.std)}$"


def _fmt_seconds(value: float | None, *, in_math: bool = False) -> str:
    if value is None or not math.isfinite(value):
        return "--"
    if value == 0.0:
        return "0"
    if abs(value) < 1.0e-3:
        sci = _fmt_sci(value)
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


def parse_physics_model_id(
    model_id: str,
    protocol: str = "",
) -> tuple[str, str, str] | None:
    """Split a ``*_data`` or ``*_physics`` model ID into ``(task, base_arch, variant)``."""
    raw_model = str(model_id or "").strip()
    lowered = raw_model.lower()
    if lowered.endswith("_data"):
        variant = "data"
        base_arch = raw_model[:-5]
    elif lowered.endswith("_physics"):
        variant = "physics"
        base_arch = raw_model[:-8]
    else:
        return None
    if not base_arch:
        return None

    proto = str(protocol or "").strip().lower()
    if "rollout" in proto or "rollout" in lowered:
        task = "rollout"
    elif "field" in proto or "cartesian" in proto or "operator" in proto:
        task = "operator_cartesian"
    else:
        task = "operator_cartesian"
    return task, base_arch, variant


def _best_config_sha256(run_dir: Path) -> str:
    cfg_path = run_dir / "best_config.json"
    if not cfg_path.is_file():
        return ""
    try:
        parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
        canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
    except (OSError, ValueError):
        canonical = cfg_path.read_text(encoding="utf-8", errors="replace")
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metrics_sha256(run: RunArtifacts) -> str:
    digest = hashlib.sha256()
    members = sorted(run.seed_members, key=lambda m: str(m.path))
    for member in members:
        rel = member.path.relative_to(run.path).as_posix() if member.path != run.path else "."
        metrics_path = member.path / "metrics.csv"
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        if metrics_path.is_file():
            digest.update(metrics_path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def run_identity_fingerprint(run_dir: str | Path) -> dict[str, Any]:
    """Return the canonical identity fingerprint for a completed run directory."""
    run = load_run(run_dir, require_complete=True)
    manifest = run.manifest
    return {
        "problem_id": str(manifest.get("problem_id", "")),
        "model_id": str(manifest.get("model_id", "")),
        "run_id": run.path.name,
        "run_path": str(run.path.resolve()),
        "git_commit": str(manifest.get("git_commit") or ""),
        "seeds": list(run.seeds),
        "best_config_sha256": _best_config_sha256(run.path),
        "tuning_trials_sha256": _file_sha256(run.path / "tuning_trials.csv"),
        "metrics_sha256": _metrics_sha256(run),
    }


def _coerce_expected_fingerprint(item: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(item, Mapping):
        required = ("problem_id", "model_id", "run_id", "git_commit", "seeds", "best_config_sha256")
        missing = [k for k in required if k not in item]
        if missing:
            raise ValueError(f"Expected fingerprint dict missing fields: {', '.join(missing)}.")
        return dict(item)
    return run_identity_fingerprint(item)


def verify_matched_runs(
    table_run_dirs: Sequence[str | Path | Mapping[str, Any]] | None,
    plot_run_dirs: Sequence[str | Path],
    *,
    comparison_json: str | Path | None = None,
    allow_subset: bool = False,
) -> list[dict[str, Any]]:
    """Verify that plotted runs match the exact frozen summary-table runs.

    Supports either direct ``table_run_dirs`` (paths or pre-captured fingerprint
    dicts) or a frozen ``comparison_json`` snapshot written by
    :func:`export_physics_comparison`. When ``comparison_json`` is provided,
    saved ``run_fingerprints`` are filtered to the problem ID(s) represented in
    ``plot_run_dirs`` and verified against live plot runs across ``run_id``,
    ``git_commit``, ``seeds``, ``best_config_sha256``, ``tuning_trials_sha256``,
    and ``metrics_sha256``. By default requires exact set equality for the
    problem(s); pass ``allow_subset=True`` to verify an explicit subset of
    frozen runs while still rejecting any extra or post-export modified run.
    """
    if table_run_dirs is None and comparison_json is None:
        raise ValueError("Provide either table_run_dirs or comparison_json.")
    if not plot_run_dirs:
        raise ValueError("plot_run_dirs must be non-empty.")

    plot_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for path in plot_run_dirs:
        fp = run_identity_fingerprint(path)
        key = (fp["problem_id"], fp["model_id"])
        if key in plot_by_key:
            raise ValueError(f"Duplicate plot run entry for {key[0]}/{key[1]}.")
        plot_by_key[key] = fp

    expected_items: list[dict[str, Any]] = []
    if comparison_json is not None:
        snap_path = Path(comparison_json)
        payload = json.loads(snap_path.read_text(encoding="utf-8"))
        saved_fps = payload.get("run_fingerprints")
        if not isinstance(saved_fps, list) or not saved_fps:
            raise ValueError(
                f"{snap_path} does not contain a non-empty 'run_fingerprints' snapshot."
            )
        plot_problems = {fp["problem_id"] for fp in plot_by_key.values()}
        filtered = [
            _coerce_expected_fingerprint(item)
            for item in saved_fps
            if str(item.get("problem_id", "")) in plot_problems
        ]
        if not filtered:
            raise ValueError(
                f"{snap_path} has no frozen run fingerprints for problem(s) "
                + ", ".join(sorted(plot_problems))
            )
        expected_items.extend(filtered)

    if table_run_dirs is not None:
        expected_items.extend(_coerce_expected_fingerprint(item) for item in table_run_dirs)

    table_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for fp in expected_items:
        key = (fp["problem_id"], fp["model_id"])
        if key in table_by_key:
            raise ValueError(f"Duplicate table run entry for {key[0]}/{key[1]}.")
        table_by_key[key] = fp

    mismatches: list[str] = []
    missing = sorted(set(table_by_key) - set(plot_by_key))
    extra = sorted(set(plot_by_key) - set(table_by_key))
    if missing and not allow_subset:
        mismatches.append(
            "Missing from plot runs: " + ", ".join(f"{p}/{m}" for p, m in missing)
        )
    if extra:
        mismatches.append(
            "Unexpected in plot runs: " + ", ".join(f"{p}/{m}" for p, m in extra)
        )

    matched: list[dict[str, Any]] = []
    for key in sorted(set(table_by_key) & set(plot_by_key)):
        t_fp = table_by_key[key]
        p_fp = plot_by_key[key]
        diffs: list[str] = []
        fields_to_check = (
            "run_id",
            "git_commit",
            "seeds",
            "best_config_sha256",
            "tuning_trials_sha256",
            "metrics_sha256",
        )
        for field in fields_to_check:
            if field in t_fp and t_fp[field] != p_fp.get(field):
                diffs.append(f"{field}: table={t_fp[field]!r} vs plot={p_fp.get(field)!r}")
        if diffs:
            mismatches.append(f"{key[0]}/{key[1]} mismatch ({'; '.join(diffs)})")
        else:
            matched.append(p_fp)

    if mismatches:
        raise ValueError("Frozen table/plot run mismatch:\n- " + "\n- ".join(mismatches))
    return matched


@dataclass(frozen=True)
class PhysicsRunRecord:
    """Aggregated accuracy, residual, and cost metrics for one data or physics run."""

    problem_id: str
    task: str
    base_architecture: str
    variant: str
    model_id: str
    run_id: str
    run_dir: str
    git_commit: str
    seed_count: int
    seeds: tuple[int, ...]
    completed_at: str
    relative_l2: MetricSummary | None
    shared_pde_residual_mse: MetricSummary | None
    shared_bc_residual_mse: MetricSummary | None
    teacher_forced_pde_residual_mse: MetricSummary | None
    teacher_forced_bc_residual_mse: MetricSummary | None
    reference_shared_pde_residual_mse: MetricSummary | None
    reference_shared_bc_residual_mse: MetricSummary | None
    residual_evaluation_mode: str
    preprocessing_seconds: float | None
    tuning_seconds: float | None
    final_training_seconds: MetricSummary | None
    inference_seconds: MetricSummary | None
    incomplete_metrics: tuple[str, ...] = ()
    diagnostics_complete: bool = False

    @property
    def tune_plus_train_seconds(self) -> float | None:
        if self.tuning_seconds is None or self.final_training_seconds is None:
            return None
        total = self.tuning_seconds + self.final_training_seconds.mean
        return total if math.isfinite(total) else None


def _read_manifest_provenance(run_dir: Path) -> Mapping[str, Any]:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        return {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    prov = manifest.get("provenance")
    return prov if isinstance(prov, Mapping) else {}


def _is_smoke_run(run_dir: Path) -> bool:
    return _read_manifest_provenance(run_dir).get("max_cases") is not None


def _is_reduced_data_run(run_dir: Path) -> bool:
    raw = _read_manifest_provenance(run_dir).get("train_fraction")
    if raw is None:
        return False
    if isinstance(raw, bool):
        return True
    try:
        fraction = float(raw)
    except (TypeError, ValueError):
        return True
    return (not math.isfinite(fraction)) or fraction < 1.0 - 1.0e-12


def _first_present(
    metrics: Mapping[str, MetricSummary],
    keys: Sequence[str],
) -> MetricSummary | None:
    for key in keys:
        if key in metrics:
            return metrics[key]
    return None


def _aggregate_member_metrics(
    members: Sequence[RunArtifacts],
    *,
    split: str = "test",
) -> tuple[dict[str, MetricSummary], dict[str, int]]:
    """Aggregate member metrics strictly when every seed has a finite value.

    Returns ``(complete_summaries, incomplete_counts)`` where metrics with any
    missing or non-finite seed value are withheld from ``complete_summaries``
    and recorded with their finite observation count in ``incomplete_counts`` so
    partial-seed failures are never silently averaged under the full seed count.
    """
    n_members = len(members)
    finite_by_metric: dict[str, list[float]] = {}
    seen_metrics: set[str] = set()
    for member in members:
        member_finite: dict[str, float] = {}
        for row in member.metrics:
            if row.get("split") != split:
                continue
            name = str(row.get("metric") or "")
            if not name:
                continue
            seen_metrics.add(name)
            try:
                val = float(row["value"])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(val):
                member_finite[name] = val
        for name, val in member_finite.items():
            finite_by_metric.setdefault(name, []).append(val)

    complete_summaries: dict[str, MetricSummary] = {}
    incomplete_counts: dict[str, int] = {}
    for name in sorted(seen_metrics):
        vals = finite_by_metric.get(name, [])
        if len(vals) == n_members and n_members > 0:
            summary = _summarize_values(vals)
            if summary is not None:
                complete_summaries[name] = summary
        else:
            incomplete_counts[name] = len(vals)
    return complete_summaries, incomplete_counts


def summarize_physics_run(run_dir: str | Path) -> PhysicsRunRecord | None:
    """Summarize one completed ``*_data`` or ``*_physics`` run directory."""
    run = load_run(run_dir, require_complete=True)
    manifest = run.manifest
    parsed = parse_physics_model_id(
        str(manifest.get("model_id") or ""),
        str(manifest.get("benchmark_protocol_id") or ""),
    )
    if parsed is None:
        return None
    task, base_arch, variant = parsed
    members: tuple[RunArtifacts, ...] = run.seed_members
    n_members = len(members)
    metrics, incomplete_counts = _aggregate_member_metrics(members, split="test")

    if task == "rollout":
        shared_pde = metrics.get("recursive_shared_pde_residual_mse")
        shared_bc = metrics.get("recursive_shared_bc_residual_mse")
        tf_pde = _first_present(
            metrics,
            ("teacher_forced_physics_loss", "physics_loss"),
        )
        tf_bc = _first_present(
            metrics,
            ("teacher_forced_constraint_loss", "constraint_loss"),
        )
        if shared_pde is not None and shared_bc is not None:
            mode = "recursive_shared_stencil"
        elif tf_pde is not None or tf_bc is not None:
            mode = "teacher_forced_only"
        else:
            mode = "legacy_unverified"
    else:
        # Require explicit shared-stencil residual keys; never relabel unverified
        # legacy training losses (e.g. physics_loss/pde_loss) as shared-stencil residuals.
        shared_pde = metrics.get("shared_pde_residual_mse")
        shared_bc = metrics.get("shared_bc_residual_mse")
        tf_pde = None
        tf_bc = None
        mode = (
            "field_shared_stencil"
            if (shared_pde is not None and shared_bc is not None)
            else "legacy_unverified"
        )

    ref_pde = metrics.get("reference_shared_pde_residual_mse")
    ref_bc = metrics.get("reference_shared_bc_residual_mse")

    incomplete_reasons: list[str] = [
        f"{name} ({count}/{n_members} finite)"
        for name, count in sorted(incomplete_counts.items())
    ]
    required_diagnostics: list[tuple[str, MetricSummary | None]] = [
        ("relative_l2", metrics.get("relative_l2")),
        ("shared_pde_residual_mse", shared_pde),
        ("shared_bc_residual_mse", shared_bc),
        ("reference_shared_pde_residual_mse", ref_pde),
        ("reference_shared_bc_residual_mse", ref_bc),
    ]
    if task == "rollout":
        required_diagnostics.extend(
            [
                ("teacher_forced_pde_residual_mse", tf_pde),
                ("teacher_forced_bc_residual_mse", tf_bc),
            ]
        )
    missing_required = [
        label
        for label, summary in required_diagnostics
        if summary is None and not any(r.startswith(f"{label} ") for r in incomplete_reasons)
    ]
    diagnostics_complete = (
        n_members > 0
        and all(summary is not None for _, summary in required_diagnostics)
        and not incomplete_counts
    )
    incomplete_metrics = tuple(
        incomplete_reasons + [f"{label} (missing)" for label in missing_required]
    )

    parent_timings = manifest.get("timings") or {}
    prep_s = _opt_non_negative_float(parent_timings.get("preprocessing_seconds"))
    if prep_s is None:
        member_preps = [
            val
            for m in members
            if (
                val := _opt_non_negative_float(
                    (m.manifest.get("timings") or {}).get("preprocessing_seconds")
                )
            )
            is not None
        ]
        if len(member_preps) == n_members and n_members > 0:
            prep_s = statistics.fmean(member_preps)
    tune_s = _opt_non_negative_float(parent_timings.get("tuning_seconds"))

    train_vals = [
        val
        for m in members
        if (
            val := _opt_non_negative_float(
                (m.manifest.get("timings") or {}).get("final_training_seconds")
            )
        )
        is not None
    ]
    inf_vals = [
        val
        for m in members
        if (
            val := _opt_non_negative_float(
                (m.manifest.get("timings") or {}).get("inference_seconds")
            )
        )
        is not None
    ]
    train_summary = _summarize_values(train_vals) if len(train_vals) == n_members and n_members > 0 else None
    inf_summary = _summarize_values(inf_vals) if len(inf_vals) == n_members and n_members > 0 else None

    return PhysicsRunRecord(
        problem_id=str(manifest.get("problem_id", "")),
        task=task,
        base_architecture=base_arch,
        variant=variant,
        model_id=str(manifest.get("model_id", "")),
        run_id=run.path.name,
        run_dir=str(run.path),
        git_commit=str(manifest.get("git_commit") or ""),
        seed_count=n_members,
        seeds=tuple(run.seeds),
        completed_at=str(manifest.get("completed_at") or manifest.get("created_at") or ""),
        relative_l2=metrics.get("relative_l2"),
        shared_pde_residual_mse=shared_pde,
        shared_bc_residual_mse=shared_bc,
        teacher_forced_pde_residual_mse=tf_pde,
        teacher_forced_bc_residual_mse=tf_bc,
        reference_shared_pde_residual_mse=ref_pde,
        reference_shared_bc_residual_mse=ref_bc,
        residual_evaluation_mode=mode,
        preprocessing_seconds=prep_s,
        tuning_seconds=tune_s,
        final_training_seconds=train_summary,
        inference_seconds=inf_summary,
        incomplete_metrics=incomplete_metrics,
        diagnostics_complete=diagnostics_complete,
    )


def discover_physics_runs(
    runs_root: str | Path,
    *,
    min_seeds: int = 1,
    target_seeds: int = 5,
    exclude_smoke: bool = True,
    exclude_reduced_data: bool = True,
) -> list[PhysicsRunRecord]:
    """Discover completed ``*_data`` and ``*_physics`` runs meeting ``min_seeds``.

    Excludes ``--max-cases`` smoke runs and ``--train-fraction < 1.0`` reduced-data
    ablation runs by default. When multiple completed runs exist for the same
    ``(problem_id, task, base_architecture, variant)``, prefers runs with higher
    seed coverage (capped at ``target_seeds``) before tie-breaking by
    ``(completed_at, run_id)`` so a newer single-seed exploratory run never
    shadows a completed multi-seed benchmark run.
    """
    root = Path(runs_root)
    if not root.is_dir():
        return []
    grouped: dict[tuple[str, str, str, str], list[PhysicsRunRecord]] = {}
    for problem_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for model_dir in sorted(m for m in problem_dir.iterdir() if m.is_dir()):
            for run_dir in sorted(r for r in model_dir.iterdir() if r.is_dir()):
                if not (run_dir / "manifest.json").is_file():
                    continue
                if exclude_smoke and _is_smoke_run(run_dir):
                    continue
                if exclude_reduced_data and _is_reduced_data_run(run_dir):
                    continue
                try:
                    rec = summarize_physics_run(run_dir)
                except (OSError, ValueError, KeyError):
                    continue
                if rec is None or rec.seed_count < min_seeds:
                    continue
                key = (rec.problem_id, rec.task, rec.base_architecture, rec.variant)
                grouped.setdefault(key, []).append(rec)

    cap = max(1, int(target_seeds))
    selected = [
        max(items, key=lambda r: (min(r.seed_count, cap), r.completed_at, r.run_id))
        for items in grouped.values()
    ]
    return sorted(
        selected,
        key=lambda r: (r.problem_id, r.task, r.base_architecture, r.variant),
    )


def audit_physics_benchmark_coverage(
    records: Sequence[PhysicsRunRecord],
    *,
    target_seeds: int = 5,
    expected_entries: Sequence[tuple[str, str, str, str]] = EXPECTED_PHYSICS_BENCHMARK_ENTRIES,
) -> dict[str, Any]:
    """Report execution coverage, diagnostic completeness, and commit provenance."""
    by_key = {
        (r.problem_id, r.task, r.base_architecture, r.variant): r for r in records
    }
    missing: list[dict[str, str]] = []
    under_seeded: list[dict[str, Any]] = []
    execution_complete: list[dict[str, Any]] = []
    diagnostically_incomplete: list[dict[str, Any]] = []
    diagnostically_complete: list[dict[str, Any]] = []
    missing_commit_runs: list[dict[str, Any]] = []
    commits: set[str] = set()
    observed_count = 0

    for prob, task, arch, variant in expected_entries:
        rec = by_key.get((prob, task, arch, variant))
        if rec is None:
            missing.append(
                {
                    "problem_id": prob,
                    "task": task,
                    "base_architecture": arch,
                    "variant": variant,
                }
            )
            continue
        observed_count += 1
        entry = {
            "problem_id": prob,
            "task": task,
            "base_architecture": arch,
            "variant": variant,
            "seed_count": rec.seed_count,
            "git_commit": rec.git_commit,
            "run_id": rec.run_id,
            "residual_evaluation_mode": rec.residual_evaluation_mode,
            "diagnostics_complete": rec.diagnostics_complete,
            "incomplete_metrics": list(rec.incomplete_metrics),
        }
        if rec.git_commit:
            commits.add(rec.git_commit)
        else:
            missing_commit_runs.append(entry)
        if not rec.diagnostics_complete:
            diagnostically_incomplete.append(entry)
        if rec.seed_count < target_seeds:
            under_seeded.append(entry)
        else:
            execution_complete.append(entry)
            if rec.diagnostics_complete:
                diagnostically_complete.append(entry)

    single_frozen = (
        observed_count > 0
        and len(commits) == 1
        and not missing_commit_runs
    )
    return {
        "target_seeds": int(target_seeds),
        "expected_count": len(expected_entries),
        "observed_count": observed_count,
        "execution_complete_count": len(execution_complete),
        "diagnostically_complete_count": len(diagnostically_complete),
        "complete_count": len(diagnostically_complete),
        "missing": missing,
        "under_seeded": under_seeded,
        "diagnostically_incomplete": diagnostically_incomplete,
        "missing_commit_runs": missing_commit_runs,
        "observed_commits": sorted(commits),
        "single_frozen_commit": single_frozen,
        "all_required_complete_on_single_commit": (
            single_frozen and len(diagnostically_complete) == len(expected_entries)
        ),
    }


def render_data_vs_physics_table(records: Sequence[PhysicsRunRecord]) -> str:
    """Render a publication-ready ``booktabs`` data-only vs. physics-informed LaTeX table."""
    headers = (
        "Problem",
        "Task",
        "Architecture",
        "Variant",
        "Seeds",
        r"Rel.\ $L_2$",
        r"Shared PDE MSE",
        r"Shared BC MSE",
        r"TF PDE MSE",
        r"Ref.\ PDE MSE",
        r"$T_{\mathrm{prep}}$ (s)",
        r"$T_{\mathrm{tune}} + T_{\mathrm{train}}$ (s)",
        r"$T_{\mathrm{inf}}$ (s)",
    )
    lines = [
        r"\begin{tabular}{llllrrrrrrrrr}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]
    for r in records:
        row = (
            escape_latex(r.problem_id),
            escape_latex(r.task),
            escape_latex(r.base_architecture),
            escape_latex(r.variant),
            str(r.seed_count),
            _fmt_metric_sci(r.relative_l2),
            _fmt_metric_sci(r.shared_pde_residual_mse),
            _fmt_metric_sci(r.shared_bc_residual_mse),
            _fmt_metric_sci(r.teacher_forced_pde_residual_mse),
            _fmt_metric_sci(r.reference_shared_pde_residual_mse),
            _fmt_seconds(r.preprocessing_seconds),
            _fmt_seconds(r.tune_plus_train_seconds),
            _fmt_seconds_summary(r.inference_seconds),
        )
        lines.append(" & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def _finite_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _metric_to_dict(summary: MetricSummary | None) -> dict[str, Any] | None:
    if summary is None:
        return None
    return {
        "mean": _finite_or_none(summary.mean),
        "std": _finite_or_none(summary.std),
        "count": summary.count,
        "values": [_finite_or_none(v) for v in summary.values],
    }


def export_physics_comparison(
    runs_root: str | Path,
    output_dir: str | Path,
    *,
    min_seeds: int = 1,
    target_seeds: int = 5,
    exclude_smoke: bool = True,
    exclude_reduced_data: bool = True,
) -> dict[str, Path]:
    """Export ``data_vs_physics_comparison.tex`` and ``data_vs_physics_comparison.json``."""
    records = discover_physics_runs(
        runs_root,
        min_seeds=min_seeds,
        target_seeds=target_seeds,
        exclude_smoke=exclude_smoke,
        exclude_reduced_data=exclude_reduced_data,
    )
    coverage = audit_physics_benchmark_coverage(records, target_seeds=target_seeds)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    tex_path = out / "data_vs_physics_comparison.tex"
    tex_path.write_text(render_data_vs_physics_table(records), encoding="utf-8")

    json_rows = []
    run_fingerprints = []
    for r in records:
        raw = asdict(r)
        for key in (
            "relative_l2",
            "shared_pde_residual_mse",
            "shared_bc_residual_mse",
            "teacher_forced_pde_residual_mse",
            "teacher_forced_bc_residual_mse",
            "reference_shared_pde_residual_mse",
            "reference_shared_bc_residual_mse",
            "final_training_seconds",
            "inference_seconds",
        ):
            raw[key] = _metric_to_dict(getattr(r, key))
        raw["preprocessing_seconds"] = _finite_or_none(r.preprocessing_seconds)
        raw["tuning_seconds"] = _finite_or_none(r.tuning_seconds)
        raw["tune_plus_train_seconds"] = _finite_or_none(r.tune_plus_train_seconds)
        json_rows.append(raw)
        run_fingerprints.append(run_identity_fingerprint(r.run_dir))

    json_path = out / "data_vs_physics_comparison.json"
    json_path.write_text(
        json.dumps(
            {
                "records": json_rows,
                "run_fingerprints": run_fingerprints,
                "coverage_audit": coverage,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"tex": tex_path, "json": json_path}


def main(argv: Sequence[str] | None = None) -> dict[str, Path]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=Path("artifacts/runs"))
    parser.add_argument("--output-dir", type=Path, default=Path("paper/tables"))
    parser.add_argument("--min-seeds", type=int, default=1)
    parser.add_argument("--target-seeds", type=int, default=5)
    parser.add_argument("--include-smoke", action="store_true")
    parser.add_argument("--include-reduced-data", action="store_true")
    args = parser.parse_args(argv)
    written = export_physics_comparison(
        args.runs_root,
        args.output_dir,
        min_seeds=args.min_seeds,
        target_seeds=args.target_seeds,
        exclude_smoke=not args.include_smoke,
        exclude_reduced_data=not args.include_reduced_data,
    )
    for label, path in written.items():
        print(f"Wrote {label} -> {path}")
    return written


if __name__ == "__main__":
    main()

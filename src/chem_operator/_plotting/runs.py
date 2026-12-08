"""Select and plot canonical runs for the problem-specific plot CLIs."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Sequence
from datetime import datetime
import json
from pathlib import Path
from zipfile import BadZipFile

import matplotlib.pyplot as plt
import numpy as np

from chem_operator._experiments.comparison import (
    RunArtifacts, final_validation_value, load_run, manifest_train_fraction, read_reconstructions,
    validate_complete_run, validate_model_comparison,
)
from chem_operator._plotting.plots import (
    _case_parameters_for_id,
    _coordinate_bounds,
    _format_unit_label,
    plot_experiment_histories, plot_operator_runs, plot_tuning_comparison, plot_tuning_progress,
    select_channels,
    set_log_xscale,
)


def print_plot_paths(paths: Iterable[Path]) -> None:
    """Report saved plots with one path per line."""
    print("Plots written to:")
    for path in paths:
        print(path)


def _positive_int(value: str) -> int:
    try:
        count = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid int value: {value!r}") from error
    if count < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return count


def add_plot_run_arguments(parser: argparse.ArgumentParser, *, root: Path,
                           problem_id: str, cases: int = 2,
                           required: bool = True) -> None:
    """Register the run selection and output options shared by every plot CLI.

    Plots default to ``<root>/artifacts/plots/<problem_id>`` so they mirror the
    ``<root>/artifacts/runs/<problem_id>`` layout used by training runners.
    """
    selection = parser.add_mutually_exclusive_group(required=required)
    selection.add_argument("--run", type=Path, action="append",
                           help="Canonical run directory; repeat to plot multiple runs. "
                                "A multi-seed parent aggregates its seeds; pass "
                                "<run>/seeds/<seed> to plot one seed.")
    selection.add_argument("--recent", action="store_true",
                           help="Plot the newest completed run for every model, skipping "
                                "reduced-data (--train-fraction below 1) runs.")
    parser.add_argument("--runs-root", type=Path, default=root / "artifacts" / "runs",
                        help="Root containing problem/model/run artifact directories.")
    parser.add_argument("--output-dir", type=Path,
                        default=root / "artifacts" / "plots" / problem_id,
                        help="Directory for plots (default: artifacts/plots/<problem_id>).")
    parser.add_argument("--cases", type=_positive_int, default=cases,
                        help="Number of test cases to plot.")
    parser.add_argument("--use-tex", action="store_true",
                        help="Render text with an external LaTeX installation.")


def _timestamp(manifest: dict) -> datetime:
    value = manifest.get("completed_at") or manifest.get("created_at")
    if not isinstance(value, str):
        raise ValueError("Missing run timestamp.")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Run timestamp must include a timezone.")
    return stamp


def _plot_ready(run: RunArtifacts, arrays: dict[str, np.ndarray]) -> bool:
    """Reject completed directories that cannot supply the generic run plots."""
    if not run.history or not run.metrics or "case_ids" not in arrays:
        return False
    if arrays["case_ids"].ndim != 1 or not len(arrays["case_ids"]):
        return False
    if "pfr_reference" in arrays:
        required = {"pfr_reference", "pfr_prediction", "pfr_labels",
                    "wall_reference", "wall_prediction", "wall_labels", "z", "r"}
        return required <= arrays.keys() and all(
            arrays[f"{prefix}_reference"].ndim >= 3
            and arrays[f"{prefix}_reference"].shape == arrays[f"{prefix}_prediction"].shape
            and arrays[f"{prefix}_reference"].shape[0] == len(arrays["case_ids"])
            and arrays[f"{prefix}_reference"].shape[1] == len(arrays[f"{prefix}_labels"])
            for prefix in ("pfr", "wall"))
    required = {"reference", "prediction", "labels"}
    if not required <= arrays.keys():
        return False
    reference = arrays["reference"]
    if reference.shape != arrays["prediction"].shape or reference.shape[0] != len(arrays["case_ids"]):
        return False
    if "coordinate_names" in arrays:
        names = tuple(str(name) for name in arrays["coordinate_names"])
        return (reference.ndim in (3, 4) and len(names) == reference.ndim - 2
                and reference.shape[1] == len(arrays["labels"])
                and all(name in arrays for name in names))
    return (reference.ndim == 3 and reference.shape[-1] == len(arrays["labels"])
            and "coordinates" in arrays
            and arrays["coordinates"].shape[:2] == reference.shape[:2]
            and bool(run.manifest.get("coordinates")))


def _group_plot_ready(run: RunArtifacts) -> bool:
    """A run is plot-ready when every seed member is."""
    return all(_plot_ready(member, read_reconstructions(member.path))
               for member in run.seed_members)


def select_plot_runs(args: argparse.Namespace, parser: argparse.ArgumentParser,
                     *, problem_id: str) -> tuple[RunArtifacts, ...]:
    """Validate explicit paths or find the newest usable completed run per model.

    ``--recent`` skips runs trained on part of the training set
    (``--train-fraction`` below 1); pass them with ``--run`` instead.
    """
    if args.run:
        return tuple(load_run(path) for path in args.run)
    problem = args.runs_root / problem_id
    latest: list[tuple[datetime, RunArtifacts]] = []
    if problem.is_dir():
        for model_dir in sorted(problem.iterdir()):
            if not model_dir.is_dir():
                continue
            candidates = []
            # Only <problem>/<model>/<run_id> is visited, so seed children
            # under <run_id>/seeds/ are never selected on their own.
            for run_dir in model_dir.iterdir():
                if not run_dir.is_dir():
                    continue
                try:
                    run = load_run(run_dir)
                    validate_complete_run(run)
                    manifest = run.manifest
                    if (manifest["problem_id"] != problem_id
                            or manifest["model_id"] != model_dir.name):
                        continue
                    if manifest_train_fraction(manifest) < 1:
                        continue
                    if not _group_plot_ready(run):
                        continue
                    candidates.append((_timestamp(manifest), run))
                except (OSError, ValueError, KeyError, TypeError, AttributeError,
                        IndexError, BadZipFile):
                    continue
            if candidates:
                latest.append(max(candidates, key=lambda item: (item[0], item[1].path.name)))
    if not latest:
        parser.error(f"No completed runs found under {problem}.")
    return tuple(run for _, run in latest)


def _same_array(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    if np.issubdtype(a.dtype, np.number) and np.issubdtype(b.dtype, np.number):
        return bool(np.allclose(a, b, rtol=1e-6, atol=1e-9, equal_nan=True))
    return bool(np.array_equal(a, b))


def _reference_arrays(run: RunArtifacts) -> dict[str, np.ndarray]:
    data = read_reconstructions(run.representative.path)
    return {key: value for key, value in data.items()
            if key in {"case_ids", "reference", "coordinates", "coordinate_names",
                       "t", "r", "z", "labels"}
            or key.endswith(("_reference", "_labels"))}


def _comparable(a: RunArtifacts, b: RunArtifacts) -> bool:
    try:
        validate_model_comparison((a, b))
        left, right = _reference_arrays(a), _reference_arrays(b)
        return left.keys() == right.keys() and all(
            _same_array(left[key], right[key]) for key in left)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def comparison_groups(runs: tuple[RunArtifacts, ...]) -> tuple[tuple[RunArtifacts, ...], ...]:
    groups: list[list[RunArtifacts]] = []
    for run in runs:
        for group in groups:
            if all(_comparable(run, member) for member in group):
                group.append(run)
                break
        else:
            groups.append([run])
    return tuple(tuple(group) for group in groups if len(group) > 1)


def _overlay(group: tuple[RunArtifacts, ...], destination: Path, cases: int,
             labels: Sequence[str] | None = None, *, xlog: bool = False) -> Path | None:
    """Overlay channel-last or channel-first one-dimensional reconstructions.

    Multi-seed runs contribute their best member (lowest final validation loss).
    """
    data = [read_reconstructions(run.best_member.path) for run in group]
    baseline = data[0]
    if "pfr_reference" in baseline:
        reference_key, prediction_key, labels_key = (
            "pfr_reference", "pfr_prediction", "pfr_labels")
        if "z" not in baseline:
            return None
        x = baseline["z"]
        channel_last = False
        channel_first = True
    else:
        reference_key, prediction_key, labels_key = "reference", "prediction", "labels"
        if not {reference_key, prediction_key, labels_key} <= baseline.keys():
            return None
        if "coordinates" in baseline:
            x = baseline["coordinates"]
        elif "coordinate_names" in baseline and len(baseline["coordinate_names"]) == 1:
            name = str(baseline["coordinate_names"][0])
            if name not in baseline:
                return None
            x = baseline[name]
        else:
            return None
        channel_last = baseline[reference_key].shape[-1] == len(baseline[labels_key])
        channel_first = baseline[reference_key].shape[1] == len(baseline[labels_key])
    reference = baseline[reference_key]
    if reference.ndim != 3 or cases < 1:
        return None
    if not (channel_last or channel_first):
        return None
    count = min(cases, len(reference))
    selected = select_channels(baseline[labels_key], labels)
    channels = len(selected)
    if channels == 0:
        return None
    points = reference.shape[1] if channel_last else reference.shape[2]
    if count == 0 or x.shape[0] < count or x[0].size != points:
        return None
    if any(prediction_key not in sample or sample[prediction_key].shape != reference.shape
           for sample in data):
        return None
    units = group[0].manifest.get("units") or {}
    fig, axes = plt.subplots(channels, count, squeeze=False,
                            figsize=(5 * count, 2.8 * channels))
    for column in range(count):
        coordinate = x[column].reshape(-1)
        for row, channel in enumerate(selected):
            label = baseline[labels_key][channel]
            axis = axes[row, column]
            actual = reference[column, :, channel] if channel_last else reference[column, channel]
            axis.plot(coordinate, actual, color="black", label="Reference")
            for run, sample in zip(group, data):
                prediction = sample[prediction_key]
                values = prediction[column, :, channel] if channel_last else prediction[column, channel]
                axis.plot(coordinate, values, label=str(run.manifest["model_id"]))
            axis.set_ylabel(_format_unit_label(str(label), units))
            if xlog:
                set_log_xscale(axis, coordinate)
            axis.grid(alpha=0.2)
            if row == 0:
                axis.set_title(f"Case {baseline['case_ids'][column]}")
            if row == channels - 1:
                axis.set_xlabel("Coordinate")
            if row == 0 and column == 0:
                axis.legend(fontsize=8)
    fig.tight_layout()
    path = destination / "reconstruction_overlay.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _write_comparison_case_metadata(
    group: tuple[RunArtifacts, ...],
    destination: Path,
    cases: int,
) -> Path | None:
    """Persist plotted test-case metadata alongside comparison figures."""
    leader = group[0].best_member
    data = read_reconstructions(leader.path)
    if "case_ids" not in data:
        return None
    count = min(cases, len(data["case_ids"]))
    if count < 1:
        return None
    axis_names: list[str]
    if "pfr_reference" in data:
        axis_names = [name for name in ("z", "r") if name in data]
    elif "coordinate_names" in data:
        axis_names = [str(name) for name in data["coordinate_names"].tolist() if str(name) in data]
    else:
        coords = leader.manifest.get("coordinates") or ("coordinate",)
        axis_names = [str(coords[0])] if "coordinates" in data else []

    plotted_cases: list[dict[str, object]] = []
    for index in range(count):
        raw_id = data["case_ids"][index]
        case_id: int | str = int(raw_id) if isinstance(raw_id, (int, np.integer)) else str(raw_id)
        bounds: dict[str, dict[str, float | int | None]] = {}
        if "coordinates" in data and axis_names and axis_names[0] not in data:
            bounds[axis_names[0]] = _coordinate_bounds(data["coordinates"][index])
        else:
            for axis in axis_names:
                bounds[axis] = _coordinate_bounds(data[axis][index])
        entry: dict[str, object] = {
            "plot_index": index,
            "case_id": case_id,
            "coordinate_bounds": bounds,
        }
        params = _case_parameters_for_id(leader, data, index, case_id)
        if params is None:
            for sibling in group[1:]:
                sibling_member = sibling.best_member
                params = _case_parameters_for_id(sibling_member, {}, index, case_id)
                if params is not None:
                    break
        if params is not None:
            entry["parameters"] = params
        plotted_cases.append(entry)

    payload = {
        "problem_id": leader.manifest.get("problem_id"),
        "benchmark_protocol_id": leader.manifest.get("benchmark_protocol_id"),
        "models": [str(run.manifest["model_id"]) for run in group],
        "run_ids": [str(_run_plot_name(run)) for run in group],
        "units": dict(leader.manifest.get("units") or {}),
        "selected_test_case_ids": [entry["case_id"] for entry in plotted_cases],
        "cases": plotted_cases,
    }
    destination.mkdir(parents=True, exist_ok=True)
    meta_path = destination / "case_metadata.json"
    meta_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return meta_path


def _run_plot_name(run: RunArtifacts) -> Path:
    """Mirror the run layout: ``<run_id>`` or ``<run_id>/seeds/<seed>`` for one seed."""
    if run.path.parent.name == "seeds":
        return Path(run.path.parent.parent.name) / "seeds" / run.path.name
    return Path(run.path.name)


# Validation curves compared across models, most preferred first: every
# non-rollout model records the normalized one, rollouts the normalized error of
# their recursive validation rollouts, and every model the pooled one.
COMPARISON_HISTORY_METRICS = ("normalized_relative_l2", "rollout_normalized_relative_l2", "relative_l2")


def _comparison_history_metric(runs: Sequence[RunArtifacts]) -> str:
    """The first comparison metric that every seed member of every run records in validation."""
    for metric in COMPARISON_HISTORY_METRICS:
        if all(final_validation_value(member, metric) is not None
               for run in runs for member in run.seed_members):
            return metric
    return COMPARISON_HISTORY_METRICS[-1]


def _plot_comparison(runs: tuple[RunArtifacts, ...], destination: Path, *, cases: int,
                     labels: Sequence[str] | None, xlog: bool,
                     overlay: bool) -> list[Path]:
    """Write validation history, tuning, and (optionally) overlay comparisons."""
    saved = [plot_experiment_histories(
        runs, output=destination / "validation_history.png",
        metric=_comparison_history_metric(runs), split="val")]
    tuning = plot_tuning_comparison(runs, destination / "tuning_progress.png")
    if tuning is not None:
        saved.append(tuning)
    if overlay:
        path = _overlay(runs, destination, cases, labels, xlog=xlog)
        if path is not None:
            saved.append(path)
        case_meta = _write_comparison_case_metadata(runs, destination, cases)
        if case_meta is not None:
            saved.append(case_meta)
    return saved


def plot_selected_runs(runs: tuple[RunArtifacts, ...], output_dir: Path,
                       *, cases: int, labels: Sequence[str] | None = None,
                       xlog: bool = False) -> tuple[Path, ...]:
    """Plot each run, overlay comparable runs, and compare every model.

    ``comparisons/group_N/`` holds runs that share a test set and reference
    arrays. ``comparisons/all/`` compares every selected run; it includes the
    reconstruction overlay only when all runs form one comparable group, since
    the overlay draws a single reference.

    ``labels`` limits reconstruction figures and overlays to those channels,
    which keeps problems with many saved fields (e.g. CSTR species) bounded.
    ``xlog`` draws reconstructions and overlays on a log coordinate axis so
    early transients (e.g. CSTR ignition) are visible.
    """
    saved: list[Path] = []
    for run in runs:
        destination = output_dir / str(run.manifest["model_id"]) / _run_plot_name(run)
        saved.extend(plot_operator_runs((run,), destination, cases=cases, labels=labels,
                                        xlog=xlog))
        tuning = plot_tuning_progress(run.path, destination / "tuning_progress.png")
        if tuning is not None:
            saved.append(tuning)
    groups = comparison_groups(runs)
    for index, group in enumerate(groups, start=1):
        saved.extend(_plot_comparison(
            group, output_dir / "comparisons" / f"group_{index}",
            cases=cases, labels=labels, xlog=xlog, overlay=True))
    if len(runs) > 1:
        saved.extend(_plot_comparison(
            runs, output_dir / "comparisons" / "all", cases=cases, labels=labels,
            xlog=xlog, overlay=len(groups) == 1 and len(groups[0]) == len(runs)))
    return tuple(saved)

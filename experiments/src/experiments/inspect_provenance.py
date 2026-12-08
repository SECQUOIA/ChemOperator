"""Extract dataset summary statistics, species-activity metrics, and case provenance.

Provides programmatic helpers and a CLI (`python -m experiments.inspect_provenance`)
to inspect saved HDF5 splits (`simulation-record-split-v0`) and canonical run
directories (`manifest.json`), including:

- Split-level case counts, rejection counts, and coordinate/field ranges.
- Per-species variation statistics (min, max, mean, std, range, active/inactive
  species counts) computed via Chan's parallel online variance update for
  numerical stability on high-offset physical fields and large mechanisms.
- Exact test-case parameters and initial states for plotted cases (e.g. ``case_00``).
- Run-manifest provenance summaries (git commit, hardware CPU/GPU/RAM, Ray tuning
  resources, data-cache resolution, seeds, and executed epochs).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def _decode_text(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return _decode_text(value.item())
    return str(value)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, (np.floating, float)):
        val = float(value)
        return val if math.isfinite(val) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return _json_safe(value.item())
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _sorted_case_keys(cases_group: h5py.Group) -> list[str]:
    def _sort_key(name: str) -> tuple[int, int | str]:
        suffix = name.rsplit("_", 1)[-1]
        if suffix.isdigit():
            return (0, int(suffix))
        if name.isdigit():
            return (0, int(name))
        return (1, name)

    return sorted(cases_group.keys(), key=_sort_key)


def _read_metadata(case_group: h5py.Group) -> dict[str, Any]:
    raw = case_group.attrs.get("metadata")
    if raw is None:
        return {}
    if isinstance(raw, (bytes, np.bytes_)):
        raw = bytes(raw).decode("utf-8", errors="replace")
    if isinstance(raw, str):
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _read_group_tree(group: h5py.Group) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for attr_key, attr_val in group.attrs.items():
        result[str(attr_key)] = _json_safe(attr_val)
    for key, item in group.items():
        if isinstance(item, h5py.Group):
            result[key] = _read_group_tree(item)
        else:
            result[key] = _json_safe(item[()])
    return result


def _species_labels_for_field(
    field_name: str,
    n_channels: int,
    metadata: Mapping[str, Any],
) -> list[str] | None:
    field_species = metadata.get("field_species")
    if isinstance(field_species, Mapping) and field_name in field_species:
        labels = [str(s) for s in field_species[field_name]]
        if len(labels) == n_channels:
            return labels
    if field_name in ("X", "Y"):
        for key in ("species", "gas_species"):
            raw = metadata.get(key)
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                labels = [str(s) for s in raw]
                if len(labels) == n_channels:
                    return labels
    if field_name in ("Z", "theta"):
        for key in ("surface_species",):
            raw = metadata.get(key)
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                labels = [str(s) for s in raw]
                if len(labels) == n_channels:
                    return labels
    return None


def _chan_merge_scalar(
    count_a: int,
    mean_a: float,
    m2_a: float,
    values: np.ndarray,
) -> tuple[int, float, float]:
    """Merge 1D finite float64 batch into running (count, mean, m2) via Chan's algorithm."""
    count_b = int(values.size)
    if count_b == 0:
        return count_a, mean_a, m2_a
    mean_b = float(np.mean(values))
    diff_b = values - mean_b
    m2_b = float(np.sum(diff_b * diff_b))
    if count_a == 0:
        return count_b, mean_b, m2_b
    total = count_a + count_b
    delta = mean_b - mean_a
    mean = mean_a + delta * (count_b / total)
    m2 = m2_a + m2_b + (delta * delta) * (count_a * count_b / total)
    return total, mean, m2


def _chan_merge_vector(
    count_a: np.ndarray,
    mean_a: np.ndarray,
    m2_a: np.ndarray,
    flat: np.ndarray,
    finite: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Merge 2D [N, C] finite values per channel via Chan's parallel online update."""
    count_b = np.sum(finite, axis=0).astype(np.int64)
    has_b = count_b > 0
    if not np.any(has_b):
        return count_a, mean_a, m2_a
    safe_sum = np.sum(np.where(finite, flat, 0.0), axis=0)
    mean_b = np.divide(safe_sum, count_b, out=np.zeros_like(mean_a), where=has_b)
    centered = np.where(finite, flat - mean_b[None, :], 0.0)
    m2_b = np.sum(centered * centered, axis=0)

    total = count_a + count_b
    both = (count_a > 0) & has_b
    only_b = (count_a == 0) & has_b

    delta = mean_b - mean_a
    new_mean = mean_a.copy()
    new_m2 = m2_a.copy()

    new_mean[only_b] = mean_b[only_b]
    new_m2[only_b] = m2_b[only_b]

    if np.any(both):
        factor = (count_a[both] * count_b[both]) / total[both]
        new_mean[both] = mean_a[both] + delta[both] * (count_b[both] / total[both])
        new_m2[both] = m2_a[both] + m2_b[both] + (delta[both] * delta[both]) * factor
    return total, new_mean, new_m2


def summarize_hdf5_split(
    path: str | Path,
    *,
    max_cases: int | None = None,
    activity_threshold: float = 1.0e-6,
    top_k: int = 10,
) -> dict[str, Any]:
    """Stream summary statistics and species-activity variation from an HDF5 split."""
    if activity_threshold < 0.0 or not math.isfinite(activity_threshold):
        raise ValueError("activity_threshold must be finite and non-negative.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    if max_cases is not None and max_cases < 1:
        raise ValueError("max_cases must be positive when provided.")
    split_path = Path(path)
    if not split_path.is_file():
        raise FileNotFoundError(split_path)

    with h5py.File(split_path, "r") as h5:
        attrs = dict(h5.attrs)
        cases_group = h5["cases"]
        all_keys = _sorted_case_keys(cases_group)
        selected_keys = all_keys if max_cases is None else all_keys[:max_cases]

        field_stats: dict[str, dict[str, Any]] = {}
        species_stats: dict[str, dict[str, Any]] = {}
        first_units: dict[str, str] = {}
        mechanism: str | None = None

        for case_key in selected_keys:
            case = cases_group[case_key]
            meta = _read_metadata(case)
            if not first_units and isinstance(meta.get("units"), Mapping):
                first_units = {str(k): str(v) for k, v in meta["units"].items()}
            if mechanism is None and meta.get("mechanism") is not None:
                mechanism = _decode_text(meta["mechanism"])

            if "fields" not in case:
                continue
            for field_name, dataset in case["fields"].items():
                arr = np.asarray(dataset[()], dtype=np.float64)
                finite_mask = np.isfinite(arr)
                if not np.any(finite_mask):
                    continue
                valid = arr[finite_mask]
                entry = field_stats.setdefault(
                    field_name,
                    {
                        "count": 0,
                        "mean": 0.0,
                        "m2": 0.0,
                        "min": float("inf"),
                        "max": float("-inf"),
                        "sample_shape": list(arr.shape),
                    },
                )
                entry["count"], entry["mean"], entry["m2"] = _chan_merge_scalar(
                    entry["count"], entry["mean"], entry["m2"], valid
                )
                entry["min"] = min(entry["min"], float(np.min(valid)))
                entry["max"] = max(entry["max"], float(np.max(valid)))

                if arr.ndim >= 2:
                    n_channels = int(arr.shape[-1])
                    labels = _species_labels_for_field(field_name, n_channels, meta)
                    if labels is not None:
                        flat = arr.reshape(-1, n_channels)
                        sp_entry = species_stats.get(field_name)
                        if sp_entry is None:
                            sp_entry = {
                                "labels": list(labels),
                                "count": np.zeros(n_channels, dtype=np.int64),
                                "mean": np.zeros(n_channels, dtype=np.float64),
                                "m2": np.zeros(n_channels, dtype=np.float64),
                                "min": np.full(n_channels, np.inf, dtype=np.float64),
                                "max": np.full(n_channels, -np.inf, dtype=np.float64),
                            }
                            species_stats[field_name] = sp_entry
                        elif list(labels) != sp_entry["labels"]:
                            raise ValueError(
                                f"Inconsistent species labels for field {field_name!r} "
                                f"in {case_key}: expected {sp_entry['labels']!r}, got {labels!r}."
                            )
                        finite = np.isfinite(flat)
                        (
                            sp_entry["count"],
                            sp_entry["mean"],
                            sp_entry["m2"],
                        ) = _chan_merge_vector(
                            sp_entry["count"],
                            sp_entry["mean"],
                            sp_entry["m2"],
                            flat,
                            finite,
                        )
                        with np.errstate(all="ignore"):
                            batch_min = np.where(finite, flat, np.inf).min(axis=0)
                            batch_max = np.where(finite, flat, -np.inf).max(axis=0)
                        sp_entry["min"] = np.minimum(sp_entry["min"], batch_min)
                        sp_entry["max"] = np.maximum(sp_entry["max"], batch_max)
                    elif field_name in species_stats:
                        raise ValueError(
                            f"Missing or mismatched species metadata for field {field_name!r} "
                            f"in {case_key}: expected {len(species_stats[field_name]['labels'])} "
                            f"species channels, got {n_channels} channels without matching labels."
                        )

        summarized_fields: dict[str, dict[str, Any]] = {}
        for name, entry in sorted(field_stats.items()):
            count = int(entry["count"])
            variance = max(0.0, float(entry["m2"]) / count) if count > 0 else 0.0
            summarized_fields[name] = {
                "count": count,
                "sample_shape": entry["sample_shape"],
                "unit": first_units.get(name),
                "min": entry["min"],
                "max": entry["max"],
                "range": entry["max"] - entry["min"],
                "mean": float(entry["mean"]),
                "std": math.sqrt(variance),
            }

        summarized_species: dict[str, dict[str, Any]] = {}
        for field_name, entry in sorted(species_stats.items()):
            labels = entry["labels"]
            counts = entry["count"]
            means = entry["mean"]
            variances = np.maximum(
                0.0,
                np.divide(
                    entry["m2"],
                    counts,
                    out=np.zeros_like(entry["m2"]),
                    where=counts > 0,
                ),
            )
            stds = np.sqrt(variances)
            mins = entry["min"]
            maxs = entry["max"]
            ranges = np.where(counts > 0, maxs - mins, 0.0)

            active_variation_mask = (counts > 0) & (ranges > activity_threshold)
            active_magnitude_mask = (counts > 0) & (
                np.maximum(np.abs(mins), np.abs(maxs)) > activity_threshold
            )
            order = np.argsort(-ranges)
            top_species = [
                {
                    "species": labels[int(idx)],
                    "index": int(idx),
                    "min": float(mins[idx]),
                    "max": float(maxs[idx]),
                    "range": float(ranges[idx]),
                    "mean": float(means[idx]),
                    "std": float(stds[idx]),
                }
                for idx in order[: min(top_k, len(labels))]
                if counts[idx] > 0
            ]
            n_total = len(labels)
            observed_mask = counts > 0
            n_observed = int(np.sum(observed_mask))
            n_unobserved = n_total - n_observed
            n_active_var = int(np.sum(active_variation_mask))
            n_inactive_var = int(np.sum(observed_mask & ~active_variation_mask))
            n_active_mag = int(np.sum(active_magnitude_mask))
            summarized_species[field_name] = {
                "total_species": n_total,
                "observed_species": n_observed,
                "unobserved_species_count": n_unobserved,
                "activity_threshold": float(activity_threshold),
                "active_by_range_count": n_active_var,
                "inactive_by_range_count": n_inactive_var,
                "active_by_range_fraction": (n_active_var / n_observed) if n_observed else 0.0,
                "active_by_range_denominator": "observed_species",
                "active_by_magnitude_count": n_active_mag,
                "top_active_species": top_species,
            }

        rejections_raw = attrs.get("rejections")
        n_rejected = attrs.get("n_rejected")
        if n_rejected is None and isinstance(rejections_raw, (str, bytes, np.bytes_)):
            parsed_rej = json.loads(_decode_text(rejections_raw))
            n_rejected = len(parsed_rej) if isinstance(parsed_rej, list) else None

        return _json_safe(
            {
                "path": str(split_path),
                "schema": _decode_text(attrs.get("schema", "")),
                "simulator": _decode_text(attrs.get("simulator", "")),
                "split": _decode_text(attrs.get("split", "")),
                "mechanism": mechanism,
                "total_cases": len(all_keys),
                "inspected_cases": len(selected_keys),
                "n_attempted": int(attrs["n_attempted"]) if "n_attempted" in attrs else None,
                "n_rejected": int(n_rejected) if n_rejected is not None else None,
                "units": first_units,
                "fields": summarized_fields,
                "species_activity": summarized_species,
            }
        )


def _resolve_case_key(
    case_id: int | str,
    keys: Sequence[str],
    cases_group: h5py.Group,
    split_path: Path,
) -> tuple[int, str]:
    """Resolve an integer index or string HDF5 case identifier to ``(position, case_key)``."""
    if isinstance(case_id, bool):
        raise TypeError("case_id cannot be a boolean.")
    if isinstance(case_id, (int, np.integer)):
        idx = int(case_id)
        if idx < 0 or idx >= len(keys):
            raise IndexError(
                f"case_id {idx} is out of range for {split_path} ({len(keys)} cases)."
            )
        return idx, keys[idx]
    text = str(case_id).strip()
    if text in cases_group:
        return keys.index(text), text
    if text.isdigit():
        idx = int(text)
        if idx < 0 or idx >= len(keys):
            raise IndexError(
                f"case_id {idx} is out of range for {split_path} ({len(keys)} cases)."
            )
        return idx, keys[idx]
    if text.startswith("case_"):
        suffix = text.split("_", 1)[1]
        if suffix.isdigit():
            target_num = int(suffix)
            matches: list[tuple[int, str]] = []
            for pos, key in enumerate(keys):
                if key.startswith("case_"):
                    key_suffix = key.split("_", 1)[1]
                    if key_suffix.isdigit() and int(key_suffix) == target_num:
                        matches.append((pos, key))
                elif key.isdigit() and int(key) == target_num:
                    matches.append((pos, key))
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise KeyError(
                    f"Ambiguous case_id {case_id!r} in {split_path}: "
                    f"matched multiple keys {[m[1] for m in matches]}."
                )
    raise KeyError(
        f"case_id {case_id!r} was not found in {split_path} (available keys: {list(keys[:5])})."
    )


def extract_case_parameters(
    path: str | Path,
    case_ids: Sequence[int | str] = (0,),
    *,
    nonzero_species_threshold: float = 1.0e-12,
) -> list[dict[str, Any]]:
    """Extract exact constants, coordinates, initial values, and metadata for selected cases."""
    split_path = Path(path)
    if not split_path.is_file():
        raise FileNotFoundError(split_path)
    if not case_ids:
        raise ValueError("case_ids must be non-empty.")

    extracted: list[dict[str, Any]] = []
    with h5py.File(split_path, "r") as h5:
        cases_group = h5["cases"]
        keys = _sorted_case_keys(cases_group)
        for case_id in case_ids:
            idx, case_key = _resolve_case_key(case_id, keys, cases_group, split_path)
            case = cases_group[case_key]
            meta = _read_metadata(case)
            constants = _read_group_tree(case["constants"]) if "constants" in case else {}

            coordinates: dict[str, dict[str, Any]] = {}
            if "coordinates" in case:
                for coord_name, ds in case["coordinates"].items():
                    arr = np.asarray(ds[()], dtype=np.float64)
                    coordinates[coord_name] = {
                        "shape": list(arr.shape),
                        "min": float(np.nanmin(arr)) if arr.size else None,
                        "max": float(np.nanmax(arr)) if arr.size else None,
                    }

            initial_state: dict[str, Any] = {}
            if "fields" in case:
                for field_name, ds in case["fields"].items():
                    arr = np.asarray(ds[()], dtype=np.float64)
                    if arr.size == 0:
                        continue
                    if arr.ndim == 0:
                        initial_state[field_name] = float(arr.item())
                    elif arr.ndim == 1:
                        initial_state[field_name] = float(arr[0])
                    else:
                        first_slice = arr[(0,) * (arr.ndim - 1)]
                        labels = _species_labels_for_field(
                            field_name, int(arr.shape[-1]), meta
                        )
                        if labels is not None:
                            initial_state[field_name] = {
                                labels[k]: float(first_slice[k])
                                for k in range(len(labels))
                                if abs(float(first_slice[k])) > nonzero_species_threshold
                            }
                        else:
                            initial_state[field_name] = _json_safe(first_slice)

            selected_meta = {
                key: meta[key]
                for key in (
                    "mechanism",
                    "wall_time",
                    "solver_wall_time",
                    "params",
                    "seed",
                    "units",
                    "solver_parameters",
                )
                if key in meta
            }
            extracted.append(
                _json_safe(
                    {
                        "case_id": idx,
                        "case_key": case_key,
                        "constants": constants,
                        "coordinates": coordinates,
                        "initial_state": initial_state,
                        "metadata": selected_meta,
                    }
                )
            )
    return extracted


def summarize_run_provenance(
    run_dir: str | Path,
    *,
    test_split: str | Path | None = None,
    activity_threshold: float = 1.0e-6,
    max_cases: int | None = None,
    top_k: int = 10,
) -> dict[str, Any]:
    """Summarize manifest provenance for a run directory and optional test HDF5 split."""
    directory = Path(run_dir)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    summary: dict[str, Any] = {
        "run_dir": str(directory),
        "problem_id": manifest.get("problem_id"),
        "model_id": manifest.get("model_id"),
        "status": manifest.get("status"),
        "git_commit": manifest.get("git_commit"),
        "dirty_worktree": manifest.get("dirty_worktree"),
        "dependency_lock_hash": manifest.get("dependency_lock_hash"),
        "device": manifest.get("device"),
        "precision": manifest.get("precision"),
        "hardware": manifest.get("hardware"),
        "random_seed": manifest.get("random_seed"),
        "seeds": manifest.get("seeds"),
        "tuning_budget": manifest.get("tuning_budget"),
        "timings": manifest.get("timings"),
        "provenance": manifest.get("provenance"),
        "training_metadata": {
            key: (manifest.get("training_metadata") or {}).get(key)
            for key in ("executed_epochs", "best_epoch", "n_params")
            if key in (manifest.get("training_metadata") or {})
        },
        "selected_test_case_ids": manifest.get("selected_test_case_ids"),
    }
    if test_split is not None:
        split_path = Path(test_split)
        selected_ids = manifest.get("selected_test_case_ids") or [0]
        summary["test_split_summary"] = summarize_hdf5_split(
            split_path,
            max_cases=max_cases,
            activity_threshold=activity_threshold,
            top_k=top_k,
        )
        summary["selected_test_cases"] = extract_case_parameters(
            split_path, case_ids=list(selected_ids)
        )
    return _json_safe(summary)


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, default=None, help="HDF5 split file to summarize.")
    parser.add_argument(
        "--case-ids",
        type=str,
        nargs="+",
        default=None,
        help="Case indices or HDF5 keys to extract parameters for (e.g. --case-ids 0 case_01).",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Canonical experiment run directory containing manifest.json.",
    )
    parser.add_argument(
        "--activity-threshold",
        type=float,
        default=1.0e-6,
        help="Minimum variation range to count a species as active (default: 1e-6).",
    )
    parser.add_argument(
        "--max-cases",
        type=_positive_int,
        default=None,
        help="Optional positive cap on cases inspected when summarizing an HDF5 split.",
    )
    parser.add_argument(
        "--top-k",
        type=_positive_int,
        default=10,
        help="Number of most active species to include per grouped species field.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional destination JSON path; prints to stdout when omitted.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.split is None and args.run_dir is None:
        parser.error("Provide at least one of --split or --run-dir.")
    if args.case_ids is not None and args.split is None:
        parser.error("--case-ids requires --split.")

    payload: dict[str, Any] = {}
    if args.run_dir is not None:
        payload["run"] = summarize_run_provenance(
            args.run_dir,
            test_split=args.split,
            activity_threshold=args.activity_threshold,
            max_cases=args.max_cases,
            top_k=args.top_k,
        )
    if args.split is not None and args.run_dir is None:
        payload["split"] = summarize_hdf5_split(
            args.split,
            max_cases=args.max_cases,
            activity_threshold=args.activity_threshold,
            top_k=args.top_k,
        )
    if args.split is not None and args.case_ids is not None:
        payload["cases"] = extract_case_parameters(args.split, case_ids=args.case_ids)

    rendered = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return payload


if __name__ == "__main__":
    main()

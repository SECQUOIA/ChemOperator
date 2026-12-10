"""Tune, train, and evaluate a NeuralOperator FNO on Q2D data, with optional mesh-sweep benchmarks."""

from __future__ import annotations
import argparse
from pathlib import Path
from collections.abc import Mapping, Sequence
import json
import math
import time
from typing import Any
from neuralop.models import FNO
import numpy as np
import pandas as pd
from ray import tune
import torch
from chem_operator.experiments import ArtifactStore, fingerprint_path, parse_operator_args
from chem_operator.models import FNOAdapter
from chem_operator.normalization import ZScoreNormalizer
from experiments.q2d.common import (
    PROBLEM,
    PROBLEM_ID,
    LATENCY_WARMUPS,
    LATENCY_REPEATS,
    AMORTIZED_EVALUATION_COUNTS,
    REPRESENTATIVE_RESOLUTION_COUNT,
    INPUT_CHANNELS,
    OUTPUT_CHANNELS,
    OUTPUT_LABELS,
    MeshFile,
    case_controls,
    raw_dataset,
    make_adapter,
    discover_mesh_files,
    find_superresolution_pair,
    relative_l2_per_case,
    run_model,
)


def model_from_config(
    config: Mapping[str, Any],
    device: torch.device,
) -> FNO:
    """Construct the configured two-dimensional NeuralOperator FNO."""
    return FNO(
        n_modes=(int(config["modes_z"]), int(config["modes_r"])),
        in_channels=len(INPUT_CHANNELS),
        out_channels=len(OUTPUT_CHANNELS),
        hidden_channels=int(config["hidden_channels"]),
        n_layers=int(config["n_layers"]),
        positional_embedding="grid",
        domain_padding=float(config.get("domain_padding", 0.0)),
    ).to(device)


def evaluation_input(
    dataset: FNOAdapter,
    physical_input: torch.Tensor,
    shape: tuple[int, int],
) -> torch.Tensor:
    """Normalize the scalar controls and broadcast them over a requested mesh.

    Every Q2D input channel is a case-wide control, so the FNO input at any
    resolution is the same normalized vector repeated at each mesh point.
    Evaluating directly on the requested mesh keeps NeuralOperator domain
    padding and unpadding resolution-consistent.
    """
    flat = physical_input.flatten(1)
    if not torch.equal(flat, flat[:, :1].expand_as(flat)):
        raise ValueError("Q2D FNO inputs must be spatially constant controls.")
    normalized = torch.stack(
        [
            dataset.normalizer.normalize(flat[index, 0], channel.label)
            for index, channel in enumerate(dataset.input_channels)
        ]
    )
    return normalized.reshape(-1, 1, 1).expand(-1, *shape).contiguous()


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def complete_fno_evaluation(
    model: FNO,
    physical_input: torch.Tensor,
    dataset: FNOAdapter,
    output_shape: tuple[int, int],
    *,
    device: torch.device,
) -> torch.Tensor:
    """Run preprocessing, inference, and postprocessing once."""
    model_input = evaluation_input(dataset, physical_input, output_shape)
    normalized_output = model(model_input.unsqueeze(0).to(device)).cpu()[0]
    return dataset.denormalize_output(normalized_output)


def inference_latency(
    model: FNO,
    physical_input: torch.Tensor,
    dataset: FNOAdapter,
    output_shape: tuple[int, int],
    *,
    device: torch.device,
) -> float:
    """Return median end-to-end single-case FNO evaluation time."""
    model.eval()
    with torch.no_grad():
        for _ in range(LATENCY_WARMUPS):
            complete_fno_evaluation(
                model,
                physical_input,
                dataset,
                output_shape,
                device=device,
            )
        _synchronize(device)
        durations = []
        for _ in range(LATENCY_REPEATS):
            _synchronize(device)
            tic = time.perf_counter()
            complete_fno_evaluation(
                model,
                physical_input,
                dataset,
                output_shape,
                device=device,
            )
            _synchronize(device)
            durations.append(time.perf_counter() - tic)
    return float(np.median(durations))


def benchmark_meshes(  # pylint: disable=too-many-locals
    model: FNO,
    normalizer: ZScoreNormalizer,
    geometry: tuple[float, float],
    mesh_files: Sequence[MeshFile],
    *,
    device: torch.device,
) -> pd.DataFrame:
    """Evaluate all runs in every discovered resolution-sweep file."""
    rows: list[dict[str, Any]] = []
    model.eval()
    for mesh_file in mesh_files:
        # The adapter rejects any case whose stored mesh differs from the file name.
        raw, dataset = make_adapter(mesh_file.path, normalizer, geometry, mesh_file.shape)
        try:
            for case_index in range(len(dataset)):
                physical = dataset.physical_item(case_index)
                target = dataset[case_index]["y"].unsqueeze(0).to(device)
                model_input = evaluation_input(dataset, physical["x"], mesh_file.shape)
                with torch.no_grad():
                    prediction = model(model_input.unsqueeze(0).to(device))
                global_l2, field_l2 = relative_l2_per_case(prediction, target)
                metadata = physical["metadata"]
                t0, sccm = case_controls(metadata)
                row: dict[str, Any] = {
                    "dataset_file": mesh_file.path.name,
                    "case_index": case_index,
                    "n_z": mesh_file.n_z,
                    "n_r": mesh_file.n_r,
                    "mesh_points": mesh_file.mesh_points,
                    "T0_K": t0,
                    "SCCM": sccm,
                    "normalized_relative_l2": float(global_l2.cpu()[0]),
                    "solver_wall_time_s": float(metadata["wall_time"]),
                    "fno_wall_time_s": inference_latency(
                        model,
                        physical["x"],
                        dataset,
                        mesh_file.shape,
                        device=device,
                    ),
                }
                for field_index, label in enumerate(OUTPUT_LABELS):
                    row[f"normalized_relative_l2_{label}"] = float(
                        field_l2.cpu()[0, field_index]
                    )
                rows.append(row)
        finally:
            raw.close()
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("The mesh benchmark produced no rows.")
    return frame.sort_values(
        ["mesh_points", "n_z", "n_r", "case_index"],
        ignore_index=True,
    )


def dataset_generation_costs(data_dir) -> dict[str, float | int]:
    """Return numerical-simulation costs for training and validation data."""
    result: dict[str, float | int] = {}
    total_seconds = 0.0
    total_cases = 0
    for split in ("train", "valid"):
        dataset = raw_dataset(data_dir / f"{PROBLEM_ID}_{split}.h5")
        try:
            wall_times = [
                float(dataset[index]["metadata"]["wall_time"])
                for index in range(len(dataset))
            ]
        finally:
            dataset.close()
        if not wall_times or any(
            not math.isfinite(value) or value < 0.0 for value in wall_times
        ):
            raise ValueError(
                f"{split} data contain missing or invalid solver wall times."
            )
        split_seconds = sum(wall_times)
        result[f"{split}_data_generation_seconds"] = split_seconds
        result[f"{split}_data_cases"] = len(wall_times)
        total_seconds += split_seconds
        total_cases += len(wall_times)
    result["data_generation_seconds"] = total_seconds
    result["data_generation_cases"] = total_cases
    return result


def _resolution_cost_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Aggregate benchmark costs for each exact axial-radial resolution."""
    summary = (
        frame.groupby(["n_z", "n_r"], as_index=False, sort=True)
        .agg(
            mesh_points=("mesh_points", "first"),
            benchmark_cases=("case_index", "size"),
            numerical_solver_seconds=("solver_wall_time_s", "mean"),
            fno_evaluation_seconds=("fno_wall_time_s", "mean"),
            normalized_relative_l2=("normalized_relative_l2", "mean"),
        )
        .sort_values(["mesh_points", "n_z", "n_r"], ignore_index=True)
    )
    records: list[dict[str, Any]] = []
    for row in summary.itertuples(index=False):
        records.append(
            {
                "n_z": int(row.n_z),
                "n_r": int(row.n_r),
                "mesh_points": int(row.mesh_points),
                "benchmark_cases": int(row.benchmark_cases),
                "numerical_solver_seconds": float(
                    row.numerical_solver_seconds
                ),
                "fno_evaluation_seconds": float(row.fno_evaluation_seconds),
                "normalized_relative_l2": float(row.normalized_relative_l2),
            }
        )
    return records


def _representative_resolutions(
    records: Sequence[Mapping[str, Any]],
    training_shape: tuple[int, int],
) -> list[Mapping[str, Any]]:
    """Select dataset-derived resolutions spanning the benchmark range."""
    if len(records) <= REPRESENTATIVE_RESOLUTION_COUNT:
        selected = list(records)
    else:
        indices = np.linspace(
            0,
            len(records) - 1,
            REPRESENTATIVE_RESOLUTION_COUNT,
        ).round().astype(int)
        selected = [records[index] for index in dict.fromkeys(indices)]
    training_record = next(
        (
            record
            for record in records
            if (record["n_z"], record["n_r"]) == training_shape
        ),
        None,
    )
    if training_record is not None and training_record not in selected:
        if len(selected) < 3:
            selected.append(training_record)
        else:
            replacement = min(
                range(1, len(selected) - 1),
                key=lambda index: abs(
                    selected[index]["mesh_points"]
                    - training_record["mesh_points"]
                ),
            )
            selected[replacement] = training_record
    return sorted(
        selected,
        key=lambda record: (
            record["mesh_points"],
            record["n_z"],
            record["n_r"],
        ),
    )


def build_cost_model(
    frame: pd.DataFrame,
    training_shape: tuple[int, int],
    *,
    ray_tuning_seconds: float,
    final_training_seconds: float,
    data_dir: Path,
    preprocessing_seconds: float = 0.0,
) -> dict[str, Any]:
    """Build the persisted offline, online, and break-even cost model."""
    data_costs = dataset_generation_costs(data_dir)
    offline_seconds = (
        float(data_costs["data_generation_seconds"])
        + preprocessing_seconds
        + ray_tuning_seconds
        + final_training_seconds
    )
    records = _resolution_cost_records(frame)
    for record in records:
        difference = (
            record["numerical_solver_seconds"]
            - record["fno_evaluation_seconds"]
        )
        record["break_even_evaluations"] = (
            offline_seconds / difference if difference > 0.0 else None
        )
        record["asymptotic_speedup"] = (
            record["numerical_solver_seconds"]
            / record["fno_evaluation_seconds"]
        )
    representatives = _representative_resolutions(records, training_shape)
    return {
        "definitions": {
            "fno_total": (
                "T_data + T_prep + T_tune + T_final_train + "
                "N * t_FNO(resolution)"
            ),
            "numerical_total": "N * t_num(resolution)",
            "fno_amortized": (
                "T_offline / N + t_FNO(resolution)"
            ),
            "speedup": "T_num(N, resolution) / T_FNO(N, resolution)",
            "data_generation_source": (
                "sum of per-case solver wall_time metadata for the complete "
                "training and validation datasets"
            ),
            "preprocessing_scope": (
                "elapsed wall time for fitting the training-split normalizer"
            ),
            "ray_tuning_scope": (
                "elapsed wall time around all Ray Tune trials, including "
                "pruned or unsuccessful trials"
            ),
            "resolution_aggregation": (
                "mean per-case wall time for each exact (n_z, n_r) mesh"
            ),
            "fno_evaluation_includes": [
                "input normalization",
                "broadcast of the controls onto the requested mesh",
                "device transfer",
                "model inference",
                "output denormalization",
            ],
        },
        **data_costs,
        "preprocessing_seconds": float(preprocessing_seconds),
        "ray_tuning_seconds": float(ray_tuning_seconds),
        "final_training_seconds": float(final_training_seconds),
        "offline_seconds": float(offline_seconds),
        "amortized_evaluation_counts": list(AMORTIZED_EVALUATION_COUNTS),
        "representative_resolutions": [
            {
                "n_z": int(record["n_z"]),
                "n_r": int(record["n_r"]),
                "mesh_points": int(record["mesh_points"]),
            }
            for record in representatives
        ],
        "resolutions": records,
    }

def search_space():
    return {
        "modes_z": tune.choice([4, 5, 6]), 
        "modes_r": tune.choice([2, 3, 4]), 
        "hidden_channels": tune.choice([16, 32]), 
        "n_layers": tune.choice([3, 4, 5]), 
        "learning_rate": tune.loguniform(1e-4, 5e-3), 
        "weight_decay": tune.loguniform(1e-08, 0.0001), 
        "batch_size": tune.choice([4, 8, 16]), 
        "domain_padding": tune.choice([0.0, 0.05, 0.1, 0.15])
    }

MODEL_ID = "fno"

def offline_timings(context) -> dict[str, Any]:
    """Return the run's manifest timings, with a seed member's shared costs taken from its parent.

    Seed members share the parent's tuning and preprocessing, and their own
    manifests record neither.
    """
    timings = ArtifactStore(context).read_manifest()["timings"]
    if context.paths.is_seed_child:
        parent = ArtifactStore(context.paths.root_run_dir).read_manifest()["timings"]
        timings = {**timings, "tuning_seconds": parent["tuning_seconds"],
                   "preprocessing_seconds": parent.get("preprocessing_seconds")}
    return timings


def save_benchmarks(trainer, result, *, data_dir, normalizer, geometry, shape):
    output = result.context.paths.run_dir
    mesh_files = discover_mesh_files(data_dir)
    frame = benchmark_meshes(trainer.model,normalizer,geometry,mesh_files,device=result.context.device)
    frame.to_csv(output / "mesh_benchmark.csv",index=False)
    store = ArtifactStore(result.context)
    timings = offline_timings(result.context)
    costs = build_cost_model(frame,shape,ray_tuning_seconds=timings["tuning_seconds"],
                            final_training_seconds=timings["final_training_seconds"],data_dir=data_dir,
                            preprocessing_seconds=timings.get("preprocessing_seconds") or 0.0)
    (output / "cost_model.json").write_text(json.dumps(costs,indent=2,allow_nan=False)+"\n")
    provenance = {item.path.name: fingerprint_path(item.path) for item in mesh_files}
    coarse,ci,fine,fi = find_superresolution_pair(mesh_files,normalizer,geometry,shape)
    arrays = {}
    for label,item,index in (("coarse",coarse,ci),("fine",fine,fi)):
        raw,data = make_adapter(item.path,normalizer,geometry,item.shape)
        try:
            physical = data.physical_item(index)
            with torch.no_grad():
                pred = complete_fno_evaluation(trainer.model,physical["x"],data,item.shape,
                                               device=result.context.device)
            arrays.update({f"{label}_{name}": value.numpy() for name,value in
                (("reference",physical["y"]),("prediction",pred),("z",physical["z"]),("r",physical["r"]))})
        finally: raw.close()
    arrays["labels"] = np.asarray(OUTPUT_LABELS)
    np.savez_compressed(output / "superresolution.npz",**arrays)
    store.update_manifest(benchmark_metadata={"dataset_fingerprints": provenance, "training_shape": list(shape),
                          "coarse_case": [coarse.path.name,ci], "fine_case": [fine.path.name,fi]})

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action=argparse.BooleanOptionalAction, default=True,
                        help="Evaluate available mesh-sweep files and save cost and superresolution artifacts.")
    args = parse_operator_args(PROBLEM, parser=parser)
    run_model(
        args, MODEL_ID, model_from_config, search_space(),
        after_run=save_benchmarks if args.benchmark else None,
    )

if __name__ == "__main__":
    main()

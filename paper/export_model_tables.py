"""Export model, timing, and search-space views from one pandas DataFrame.

Run metrics come from each model's newest completed manifest, skipping
``--max-cases`` and ``--train-fraction`` runs. A multi-seed run
(``seeds/<seed>/`` children, plus the root when it holds ``metrics.csv``)
reports the mean across its members and the sample standard deviation of each
test error: the relative L2 (for rollouts, over full recursive rollouts), the
normalized relative L2, and, for rollouts, the teacher-forced one-step relative
L2. An error a run does not record is left blank. Dataset generation time is the sum of case wall times in the three
dataset splits for its problem. The reference solver time per case, T_ref, is
the mean case wall time of the test split. Inference time, T_inf, is per test
case: one batched prediction over the test split divided by its case count.
The preprocessing time, T_prep, is the run's one-time normalizer and POD
fitting time; runs from before it was recorded leave it blank and count it as
0 in T_prep + T_tune + T_train and in T_offline = T_data + T_prep + T_tune + T_train.
The breakeven number of evaluations N solves
T_offline + N T_inf = N T_ref and is defined only when
T_inf < T_ref. A run trained from another run's
hyperparameters reports the tuning time and tuning epochs per trial, E_tune, of
the run that tuned them. E_train is the number of final-training epochs the run
executed, and the training time per epoch divides by it (by the configured
epochs for runs from before it was recorded). Trained
hyperparameters come from the same run's ``best_config.json``. The largest
parameter count in each search space is found by building the model for every
combination of its architecture choices, with data-dependent sizes taken from
the selected run's checkpoint. A POD-DeepONet's latent width is the POD rank
the run picks to reach the script's variance threshold, so the search-space
tables label it "auto". The test residual of a data/physics model pair
is the unweighted sum of a run's physics loss terms on the test split,
averaged over its seed members, and is left blank when a run does not record
them. The reference residual is the same sum for the reference solution on the
same stencil. It does not depend on the model, so the reference table has one
row per problem and residual group, next to the range of the models' residuals.
"""
from __future__ import annotations

import argparse
import ast
import collections
import csv
import dataclasses
import itertools
import json
import math
import re
import statistics
import warnings
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import h5py
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUNS = ROOT / "artifacts" / "runs"
DEFAULT_DATASETS = ROOT / "datasets"
# Experiment scripts live in the ``experiments`` package (``experiments/src``).
EXPERIMENTS_SRC = ROOT / "experiments" / "src"
# Tables built from experiment scripts (search spaces) go in ``search``; all
# other tables (run artifacts, datasets, model metadata) go in ``model``.
DEFAULT_MODEL_DIR = ROOT / "paper" / "Tables" / "model"
DEFAULT_SEARCH_DIR = ROOT / "paper" / "Tables" / "search"

PROBLEM_NAMES = {
    "cstr_non_isothermal": "CSTR",
    "pfr_chain": "PFR",
    "packed_bed_1d": "Packed-bed",
    "pipe_flow": "Steady pipe",
    "pipe_flow_transient": "Transient pipe",
    "pfr_heat": "PFR with wall",
    "q2d_cmr": "CMR",
}
PROBLEM_DIMENSIONS = {
    "cstr_non_isothermal": 1,
    "pfr_chain": 1,
    "pipe_flow_transient": 2,
    "pfr_heat": 2,
    "q2d_cmr": 2,
    "packed_bed_1d": 1,
    "pipe_flow": 1,
}
PROBLEM_DATASETS = {
    "cstr_non_isothermal": ("cstr", "cstr_non_isothermal"),
    "pfr_chain": ("pfr", "pfr_chain"),
    "pipe_flow_transient": ("pipe_flow_transient", "pipe_flow_transient"),
    "pfr_heat": ("pfr_heat", "pfr_heat"),
    "q2d_cmr": ("q2d_cmr", "q2d_cmr"),
    "packed_bed_1d": ("packed_bed_1D", "packed_bed_1d"),
    "pipe_flow": ("pipe_flow", "pipe_flow"),
}
MODEL_NAMES = {
    "deeponet": "DeepONet",
    "pod_deeponet": "POD-DeepONet",
    "fno": "FNO",
    # "tfno": "TFNO",
    # "uno": "U-NO",
    "fno_data": "FNO (data)",
    "fno_physics": "FNO (physics)",
    "deeponet_fno_data": "DeepONet--FNO (data)",
    "deeponet_fno_physics": "DeepONet--FNO (physics)",
    "pod_deeponet_fno_data": "POD-DeepONet--FNO (data)",
    "pod_deeponet_fno_physics": "POD-DeepONet--FNO (physics)",
    "field_physics_fno": "FNO",
    "field_physics_fno_data": "FNO (data)",
    "field_physics_fno_physics": "FNO (physics)",
    "rollout_physics_deeponet_data": "DeepONet (data)",
    "rollout_physics_deeponet_physics": "DeepONet (physics)",
    "rollout_physics_pod_deeponet_data": "POD-DeepONet (data)",
    "rollout_physics_pod_deeponet_physics": "POD-DeepONet (physics)",
    "rollout_physics_fno_data": "FNO (data)",
    "rollout_physics_fno_physics": "FNO (physics)",
    "field_physics_deeponet_data": "DeepONet (data)",
    "field_physics_deeponet_physics": "DeepONet (physics)",
    "field_physics_pod_deeponet_data": "POD-DeepONet (data)",
    "field_physics_pod_deeponet_physics": "POD-DeepONet (physics)",
    "physics_deeponet_data": "DeepONet (data)",
    "physics_deeponet_physics": "DeepONet (physics)",
    "physics_pod_deeponet_data": "POD-DeepONet (data)",
    "physics_pod_deeponet_physics": "POD-DeepONet (physics)",
    "physics_fno_data": "FNO (data)",
    "physics_fno_physics": "FNO (physics)",
}
ROW_MODEL_NAMES = {
    ("pfr_heat", "fno_data"): "FNO--FNO (data)",
    ("pfr_heat", "fno_physics"): "FNO--FNO (physics)",
}
MODEL_LIBRARIES = {
    "deeponet": "DeepXDE",
    "pod_deeponet": "DeepXDE",
    "fno": "neuralop",
    # "tfno": "neuralop",
    # "uno": "neuralop",
    "fno_data": "Physics NeMo",
    "fno_physics": "Physics NeMo",
    "deeponet_fno_data": "Physics NeMo",
    "deeponet_fno_physics": "Physics NeMo",
    "pod_deeponet_fno_data": "Physics NeMo",
    "pod_deeponet_fno_physics": "Physics NeMo",
    "field_physics_fno": "Physics NeMo",
    "field_physics_fno_data": "Physics NeMo",
    "field_physics_fno_physics": "Physics NeMo",
    "rollout_physics_deeponet_data": "Physics NeMo",
    "rollout_physics_deeponet_physics": "Physics NeMo",
    "rollout_physics_pod_deeponet_data": "Physics NeMo",
    "rollout_physics_pod_deeponet_physics": "Physics NeMo",
    "rollout_physics_fno_data": "Physics NeMo",
    "rollout_physics_fno_physics": "Physics NeMo",
    "field_physics_deeponet_data": "Physics NeMo",
    "field_physics_deeponet_physics": "Physics NeMo",
    "field_physics_pod_deeponet_data": "Physics NeMo",
    "field_physics_pod_deeponet_physics": "Physics NeMo",
    "physics_deeponet_data": "Physics NeMo",
    "physics_deeponet_physics": "Physics NeMo",
    "physics_pod_deeponet_data": "Physics NeMo",
    "physics_pod_deeponet_physics": "Physics NeMo",
    "physics_fno_data": "Physics NeMo",
    "physics_fno_physics": "Physics NeMo",
}


ROW_TASKS = {
    (problem, model): task
    for problem, task, models in (
        ("cstr_non_isothermal", "operator_cartesian", ("deeponet", "pod_deeponet", "fno")),
        ("pfr_chain", "operator_cartesian", ("deeponet", "pod_deeponet", "fno")),
        (
            "pipe_flow_transient",
            "operator_cartesian",
            (
                "field_physics_deeponet_data",
                "field_physics_deeponet_physics",
                "field_physics_pod_deeponet_data",
                "field_physics_pod_deeponet_physics",
                "field_physics_fno_data",
                "field_physics_fno_physics",
            ),
        ),
        (
            "pipe_flow_transient",
            "rollout",
            (
                "rollout_physics_deeponet_data",
                "rollout_physics_deeponet_physics",
                "rollout_physics_pod_deeponet_data",
                "rollout_physics_pod_deeponet_physics",
                "rollout_physics_fno_data",
                "rollout_physics_fno_physics",
            ),
        ),
        (
            "pfr_heat",
            "field_map",
            (
                "fno_data",
                "fno_physics",
                "deeponet_fno_data",
                "deeponet_fno_physics",
                "pod_deeponet_fno_data",
                "pod_deeponet_fno_physics",
            ),
        ),
        # TFNO and U-NO are left out of the tables; restore with:
        # ("q2d_cmr", "field_map", ("fno", "tfno", "uno", "deeponet", "pod_deeponet")),
        ("q2d_cmr", "field_map", ("fno", "deeponet", "pod_deeponet")),
        ("packed_bed_1d", "operator_cartesian", ("deeponet", "pod_deeponet", "fno")),
        (
            "pipe_flow",
            "operator_cartesian",
            (
                "physics_deeponet_data",
                "physics_deeponet_physics",
                "physics_pod_deeponet_data",
                "physics_pod_deeponet_physics",
                "physics_fno_data",
                "physics_fno_physics",
            ),
        ),
    )
    for model in models
}

# Search-space values are stored independently of Ray so that extracting them
# does not import model libraries or initialize accelerator code. Only
# ``max_search_parameters`` imports the experiment scripts, to build models.
Choice = tuple[str, tuple[object, ...]]
Range = tuple[str, float, float]
SearchValue = Choice | Range
SearchSpaceRow = tuple[str, str, dict[str, SearchValue]]
SearchSpaceSpec = tuple[str, str, str, tuple[object, ...]]


SEARCH_SPACE_SPECS: tuple[SearchSpaceSpec, ...] = (
    ("cstr_non_isothermal", "deeponet", "cstr/deeponet.py", ()),
    ("cstr_non_isothermal", "pod_deeponet", "cstr/pod_deeponet.py", (0,)),
    ("cstr_non_isothermal", "fno", "cstr/fno.py", ()),
    ("pfr_chain", "deeponet", "pfr/deeponet.py", ()),
    ("pfr_chain", "pod_deeponet", "pfr/pod_deeponet.py", (0,)),
    ("pfr_chain", "fno", "pfr/fno.py", ()),
    ("pipe_flow_transient", "field_physics_deeponet_data", "pipe_flow_transient/field_physics_deeponet.py", ("data",)),
    ("pipe_flow_transient", "field_physics_deeponet_physics", "pipe_flow_transient/field_physics_deeponet.py", ("physics",)),
    ("pipe_flow_transient", "field_physics_pod_deeponet_data", "pipe_flow_transient/field_physics_pod_deeponet.py", ("data",)),
    ("pipe_flow_transient", "field_physics_pod_deeponet_physics", "pipe_flow_transient/field_physics_pod_deeponet.py", ("physics",)),
    ("pipe_flow_transient", "field_physics_fno_data", "pipe_flow_transient/field_physics_fno.py", ("data",)),
    ("pipe_flow_transient", "field_physics_fno_physics", "pipe_flow_transient/field_physics_fno.py", ("physics",)),
    ("pipe_flow_transient", "rollout_physics_deeponet_data", "pipe_flow_transient/rollout_physics_deeponet.py", ("data",)),
    ("pipe_flow_transient", "rollout_physics_deeponet_physics", "pipe_flow_transient/rollout_physics_deeponet.py", ("physics",)),
    ("pipe_flow_transient", "rollout_physics_pod_deeponet_data", "pipe_flow_transient/rollout_physics_pod_deeponet.py", ("data",)),
    ("pipe_flow_transient", "rollout_physics_pod_deeponet_physics", "pipe_flow_transient/rollout_physics_pod_deeponet.py", ("physics",)),
    ("pipe_flow_transient", "rollout_physics_fno_data", "pipe_flow_transient/rollout_physics_fno.py", ("data",)),
    ("pipe_flow_transient", "rollout_physics_fno_physics", "pipe_flow_transient/rollout_physics_fno.py", ("physics",)),
    ("pfr_heat", "fno_data", "pfr_heat/fno.py", ("data",)),
    ("pfr_heat", "fno_physics", "pfr_heat/fno.py", ("physics",)),
    ("pfr_heat", "deeponet_fno_data", "pfr_heat/deeponet_fno.py", ("data",)),
    ("pfr_heat", "deeponet_fno_physics", "pfr_heat/deeponet_fno.py", ("physics",)),
    (
        "pfr_heat",
        "pod_deeponet_fno_data",
        "pfr_heat/pod_deeponet_fno.py",
        ("data", SimpleNamespace(n_components=0)),
    ),
    (
        "pfr_heat",
        "pod_deeponet_fno_physics",
        "pfr_heat/pod_deeponet_fno.py",
        ("physics", SimpleNamespace(n_components=0)),
    ),
    ("q2d_cmr", "fno", "q2d/fno.py", ()),
    # ("q2d_cmr", "tfno", "q2d/tfno.py", ()),
    # ("q2d_cmr", "uno", "q2d/uno.py", ()),
    ("q2d_cmr", "deeponet", "q2d/deeponet.py", ()),
    ("q2d_cmr", "pod_deeponet", "q2d/pod_deeponet.py", (0,)),
    ("packed_bed_1d", "deeponet", "packed_bed_1d/deeponet.py", ()),
    ("packed_bed_1d", "pod_deeponet", "packed_bed_1d/pod_deeponet.py", (0,)),
    ("packed_bed_1d", "fno", "packed_bed_1d/fno.py", ()),
    ("pipe_flow", "physics_deeponet_data", "pipe_flow/physics_deeponet.py", ("data",)),
    ("pipe_flow", "physics_deeponet_physics", "pipe_flow/physics_deeponet.py", ("physics",)),
    ("pipe_flow", "physics_pod_deeponet_data", "pipe_flow/physics_pod_deeponet.py", ("data",)),
    ("pipe_flow", "physics_pod_deeponet_physics", "pipe_flow/physics_pod_deeponet.py", ("physics",)),
    ("pipe_flow", "physics_fno_data", "pipe_flow/physics_fno.py", ("data",)),
    ("pipe_flow", "physics_fno_physics", "pipe_flow/physics_fno.py", ("physics",)),
)


class _Tune:
    @staticmethod
    def choice(values: list[object]) -> Choice:
        return ("choice", tuple(values))

    @staticmethod
    def uniform(lower: float, upper: float) -> Range:
        return ("uniform", lower, upper)

    @staticmethod
    def loguniform(lower: float, upper: float) -> Range:
        return ("loguniform", lower, upper)


def extract_search_space(path: Path, args: tuple[object, ...]) -> dict[str, SearchValue]:
    """Evaluate only ``search_space`` from an import-safe experiment script."""
    values = _search_function(path)(*args)
    return {
        name: value if is_search_value(value) else ("constant", value)
        for name, value in values.items()
        if is_search_value(value) or isinstance(value, (int, float, str))
    }


def _search_function(path: Path):
    """Compile a script's ``search_space`` without importing the script."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    has_main_guard = any(
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and ast.unparse(node.test) == "__name__ == '__main__'"
        for node in tree.body
    )
    if not has_main_guard:
        raise ValueError(f"{path}: expected an if __name__ == '__main__' guard")
    function = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "search_space"),
        None,
    )
    if function is None:
        raise ValueError(f"{path}: no search_space function")

    namespace: dict[str, object] = {"tune": _Tune, "Any": object}
    sources = [tree]
    common_path = path.with_name("common.py")
    if common_path.is_file():
        sources.insert(0, ast.parse(common_path.read_text(encoding="utf-8")))
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("experiments."):
            imported_path = EXPERIMENTS_SRC.joinpath(*node.module.split(".")).with_suffix(".py")
            if imported_path.is_file():
                sources.insert(0, ast.parse(imported_path.read_text(encoding="utf-8")))
    for source in sources:
        for node in source.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
                targets = node.targets if isinstance(node, ast.Assign) else (node.target,)
                for target in targets:
                    if isinstance(target, ast.Name):
                        namespace[target.id] = value
    referenced = {node.id for node in ast.walk(function) if isinstance(node, ast.Name)}
    for name in referenced:
        namespace.setdefault(name, None)
    namespace["tune"] = _Tune
    namespace["Any"] = object
    # Sibling scripts imported as modules (``from experiments.pfr_heat import
    # deeponet_fno``) expose their own ``search_space``.
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("experiments."):
            for alias in node.names:
                module_path = EXPERIMENTS_SRC.joinpath(*node.module.split("."), alias.name).with_suffix(".py")
                name = alias.asname or alias.name
                if name in referenced and module_path.is_file():
                    namespace[name] = SimpleNamespace(search_space=_search_function(module_path))
    # Shared search-space helpers (e.g. ``rollout_search_space`` in common.py).
    helpers = [
        node
        for source in sources
        for node in source.body
        if isinstance(node, ast.FunctionDef)
        and node.name in referenced
        and node.name != "search_space"
    ]
    if helpers:
        exec(compile(ast.Module(body=helpers, type_ignores=[]), str(path), "exec"), namespace)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["search_space"]


def is_search_value(value: object) -> bool:
    return isinstance(value, tuple) and bool(value) and value[0] in {"choice", "uniform", "loguniform"}


def search_space_rows() -> list[SearchSpaceRow]:
    """Extract tunable variables from each experiment script."""
    scripts = EXPERIMENTS_SRC / "experiments"
    return [
        (problem, model, extract_search_space(scripts / relative_path, args))
        for problem, model, relative_path, args in SEARCH_SPACE_SPECS
    ]


# POD-DeepONet scripts take the POD rank as an argument, and the specs above
# pass 0 for it, so their latent width reads as this constant.
POD_RANK_PLACEHOLDER = ("constant", 0)


def pod_rank_label(problem: str, model: str) -> str:
    """Search-space cell for a latent width that the POD rank sets at run time.

    The threshold is the script's ``POD_VARIANCE_THRESHOLD``: each run keeps
    the fewest POD modes that explain that fraction of the training variance.
    """
    relative_path = next(path for p, m, path, _ in SEARCH_SPACE_SPECS if (p, m) == (problem, model))
    path = EXPERIMENTS_SRC / "experiments" / relative_path
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "POD_VARIANCE_THRESHOLD"):
            return f"auto (POD rank, {ast.literal_eval(node.value):.1%} variance)"
    raise ValueError(f"{path}: no POD_VARIANCE_THRESHOLD")


# Search-space choices that never change a model's parameter count; skipping
# them keeps the enumeration of architecture choices small. The rollout
# ``target`` (state or delta) keeps the architecture; for POD-DeepONets it picks
# the basis, and the count uses the basis stored in the checkpoint.
NON_ARCHITECTURE_KEYS = frozenset({
    "activation", "batch_size", "epochs", "learning_rate", "loss", "seed", "weight_decay",
    "domain_padding", "padding", "wall_padding", "target",
})


def _script(name: str):
    """Import an experiment script (``experiments/<dir>/<file>.py``) as a module."""
    import importlib

    return importlib.import_module(f"experiments.{name}")


def _deepxde_model(config: dict, payload: dict, meta):
    """Rebuild a DeepONetTrainer network from its checkpoint's data dimensions."""
    from chem_operator._models.deeponet import _network, _PODOnlyDeepONet
    from chem_operator.models import DeepONetTrainingConfig, PODTransform

    names = {field.name for field in dataclasses.fields(DeepONetTrainingConfig)}
    settings = DeepONetTrainingConfig(**{key: value for key, value in config.items() if key in names})
    architecture = payload["architecture"]
    if payload.get("pod") is not None:
        pod = PODTransform.from_state_dict(payload["pod"])
        return _PODOnlyDeepONet(int(architecture["branch_width"]), pod, settings)
    return _network(int(architecture["branch_width"]), int(architecture["trunk_width"]),
                    int(architecture["output_width"]), settings)


def _checkpoint_pod(payload: dict):
    from chem_operator.models import PODTransform

    return PODTransform.from_state_dict(payload["metadata"]["pod"])


# (problem, model) -> (config, checkpoint payload, device) -> torch module. The
# payload supplies data-dependent sizes (species, grid points, POD basis) that
# the search space does not determine.
MODEL_BUILDERS = {
    **{
        (problem, model): _deepxde_model
        for problem in ("cstr_non_isothermal", "pfr_chain", "packed_bed_1d", "q2d_cmr")
        for model in ("deeponet", "pod_deeponet")
    },
    ("cstr_non_isothermal", "fno"): lambda c, p, d: _script("cstr.fno").model_from_config(
        c, d, int(p["metadata"]["input_channels"]) - 3),
    ("pfr_chain", "fno"): lambda c, p, d: _script("pfr.fno").model_from_config(
        c, d, int(p["metadata"]["output_channels"]) - 3),
    ("packed_bed_1d", "fno"): lambda c, p, d: _script("packed_bed_1d.fno").model_from_config(
        c, d, int(p["metadata"]["output_channels"])),
    **{
        ("pipe_flow", f"physics_fno_{variant}"): lambda c, p, d: _script(
            "pipe_flow.physics_fno").model_from_config(c, d)
        for variant in ("data", "physics")
    },
    **{
        ("pipe_flow", f"physics_deeponet_{variant}"): lambda c, p, d: _script(
            "pipe_flow.physics_deeponet").model_from_config(c, d)
        for variant in ("data", "physics")
    },
    **{
        ("pipe_flow", f"physics_pod_deeponet_{variant}"): lambda c, p, d: _script(
            "pipe_flow.physics_pod_deeponet").model_from_config(c, _checkpoint_pod(p), d)
        for variant in ("data", "physics")
    },
    ("q2d_cmr", "fno"): lambda c, p, d: _script("q2d.fno").model_from_config(c, d),
    # ("q2d_cmr", "tfno"): lambda c, p, d: _script("q2d.tfno").model_from_config(c, d),
    # ("q2d_cmr", "uno"): lambda c, p, d: _script("q2d.uno").model_from_config(c, d),
    **{
        ("pipe_flow_transient", f"field_physics_fno_{variant}"): lambda c, p, d: _script(
            "pipe_flow_transient.field_physics_fno").model_from_config(c, d)
        for variant in ("data", "physics")
    },
    **{
        ("pipe_flow_transient", f"rollout_physics_deeponet_{variant}"): lambda c, p, d: _script(
            "pipe_flow_transient.rollout_physics_deeponet").model_from_config(
            c, int(p["metadata"]["n_radial"]), d)
        for variant in ("data", "physics")
    },
    **{
        ("pipe_flow_transient", f"rollout_physics_pod_deeponet_{variant}"): lambda c, p, d: _script(
            "pipe_flow_transient.rollout_physics_pod_deeponet").model_from_config(
            c, int(p["metadata"]["n_radial"]), _checkpoint_pod(p), d)
        for variant in ("data", "physics")
    },
    **{
        ("pipe_flow_transient", f"rollout_physics_fno_{variant}"): lambda c, p, d: _script(
            "pipe_flow_transient.rollout_physics_fno").model_from_config(
            c, int(p["metadata"]["n_radial"]), d)
        for variant in ("data", "physics")
    },
    **{
        ("pipe_flow_transient", f"field_physics_deeponet_{variant}"): lambda c, p, d: _script(
            "pipe_flow_transient.field_physics_deeponet").model_from_config(
            c, tuple(p["metadata"]["field_shape"]), d)
        for variant in ("data", "physics")
    },
    **{
        ("pipe_flow_transient", f"field_physics_pod_deeponet_{variant}"): lambda c, p, d: _script(
            "pipe_flow_transient.field_physics_pod_deeponet").model_from_config(
            c, _checkpoint_pod(p), d)
        for variant in ("data", "physics")
    },
    # Normalizers are stored on the coupled models but hold no parameters.
    **{
        ("pfr_heat", f"fno_{variant}"): lambda c, p, d: _script("pfr_heat.fno").model_from_config(
            c, None, None, d)
        for variant in ("data", "physics")
    },
    **{
        ("pfr_heat", f"deeponet_fno_{variant}"): lambda c, p, d: _script(
            "pfr_heat.deeponet_fno").model_from_config(c, None, None, d)
        for variant in ("data", "physics")
    },
    **{
        ("pfr_heat", f"pod_deeponet_fno_{variant}"): lambda c, p, d: _script(
            "pfr_heat.pod_deeponet_fno").model_from_config(c, _checkpoint_pod(p), None, None, d)
        for variant in ("data", "physics")
    },
}


def search_configurations(space: dict[str, SearchValue], base: dict) -> list[dict]:
    """Every combination of the architecture choices in a search space.

    Constants keep their value and ranges (optimizer and loss weights) take
    their upper bound; neither changes the parameter count.
    """
    fixed = {name: value[1] if value[0] == "constant" else value[2]
             for name, value in space.items() if value[0] != "choice"}
    choices = {name: value[1] for name, value in space.items()
               if value[0] == "choice" and name not in NON_ARCHITECTURE_KEYS}
    fixed.update({name: value[1][0] for name, value in space.items()
                  if value[0] == "choice" and name in NON_ARCHITECTURE_KEYS})
    return [{**base, **fixed, **dict(zip(choices, combination))}
            for combination in itertools.product(*choices.values())]


def max_search_parameters(
    problem: str, model: str, space: dict[str, SearchValue], manifest_path: Path | None
) -> float:
    """Largest parameter count over a search space's architecture choices.

    Models are built on PyTorch's meta device, so no weights are allocated,
    except PhysicsNeMo models, whose constructors read tensor values and are
    built on the CPU.
    Data-dependent sizes come from the selected run's checkpoint, so a row
    without a run, or without a builder, gives NaN. The trained configuration
    is rebuilt first and a warning is issued if it does not reproduce the
    run's recorded ``parameter_count``.
    """
    builder = MODEL_BUILDERS.get((problem, model))
    if builder is None or manifest_path is None:
        return math.nan
    import torch

    member = run_member_dirs(manifest_path.parent)[0]
    payload = torch.load(member / "checkpoint.pt", map_location="cpu", weights_only=True)
    trained = json.loads((member / "best_config.json").read_text(encoding="utf-8"))
    device = torch.device("meta")
    try:
        with device:
            builder(trained, payload, device)
    except RuntimeError:  # e.g. Tensor.item() inside a PhysicsNeMo constructor
        device = torch.device("cpu")

    def count(config: dict) -> int:
        with device:
            network = builder(config, payload, device)
        return sum(parameter.numel() for parameter in network.parameters() if parameter.requires_grad)

    expected = json.loads((member / "manifest.json").read_text(encoding="utf-8"))["parameter_count"]
    if count(trained) != expected:
        warnings.warn(
            f"{problem}/{model}: rebuilding {member} gives {count(trained):,} parameters, "
            f"not the recorded {expected:,}; the script may have changed since the run.",
            stacklevel=2,
        )
    return float(max(count(config) for config in search_configurations(space, trained)))


_ESCAPES = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
            "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}", "\\": r"\textbackslash{}"}


def latex_text(value: str) -> str:
    return "".join(_ESCAPES.get(char, char) for char in value)


def test_metric(path: Path, metric: str, *, required: bool = True) -> float:
    """Read exactly one aggregate test value of ``metric`` from a run's metrics.csv.

    With ``required=False`` a metric the run does not record gives NaN.
    """
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not {"split", "metric", "value"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path}: expected split, metric, value columns")
        values = [row["value"] for row in reader
                  if row["split"] == "test" and row["metric"] == metric]
    if not values and not required:
        return math.nan
    if len(values) != 1:
        raise ValueError(f"{path}: expected one test {metric} metric, found {len(values)}")
    value = float(values[0])
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{path}: invalid {metric} value {value!r}")
    return value


def run_member_dirs(run_dir: Path) -> list[Path]:
    """Return the seed members of a run: the root if it holds metrics, plus children."""
    members = [run_dir] if (run_dir / "metrics.csv").is_file() else []
    seeds_dir = run_dir / "seeds"
    if seeds_dir.is_dir():
        for child in sorted(seeds_dir.iterdir(), key=lambda path: int(path.name) if path.name.isdigit() else -1):
            manifest_path = child / "manifest.json"
            if not child.is_dir() or not child.name.isdigit() or not manifest_path.is_file():
                continue
            if json.loads(manifest_path.read_text(encoding="utf-8")).get("status") == "completed":
                members.append(child)
    if not members:
        raise ValueError(f"{run_dir}: no completed seed members")
    return members


def latest_run_paths(runs_dir: Path = DEFAULT_RUNS) -> list[tuple[str, str, Path]]:
    """Select the newest completed run for each problem/model.

    The glob is depth-anchored, so ``seeds/<seed>/manifest.json`` children are
    never selected on their own. Test runs on a few cases (``--max-cases``)
    and reduced-data ablation runs (``--train-fraction`` below 1) are skipped.
    """
    from chem_operator.experiments import manifest_train_fraction

    selected: dict[tuple[str, str], tuple[datetime, Path]] = {}
    for manifest_path in runs_dir.glob("*/*/*/manifest.json"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "completed":
            continue
        if (manifest.get("provenance") or {}).get("max_cases") is not None:
            continue
        if manifest_train_fraction(manifest) < 1:
            continue
        problem, model = manifest_path.relative_to(runs_dir).parts[:2]
        if manifest.get("problem_id") != problem or manifest.get("model_id") != model:
            raise ValueError(f"{manifest_path}: problem/model does not match its directory")
        created_at = datetime.fromisoformat(manifest["created_at"])
        key = (problem, model)
        if key not in selected or (created_at, str(manifest_path)) > (
            selected[key][0], str(selected[key][1])
        ):
            selected[key] = (created_at, manifest_path)
    problem_order = {name: index for index, name in enumerate(PROBLEM_NAMES)}
    keys = sorted(selected, key=lambda key: (problem_order.get(key[0], len(problem_order)), *key))
    return [(problem, model, selected[(problem, model)][1]) for problem, model in keys]


DATA_TIME = r"$T_{\mathrm{data}}$ (s)"
PREP_TIME = r"$T_{\mathrm{prep}}$ (s)"
TUNE_TIME = r"$T_{\mathrm{tune}}$ (s)"
TRAIN_TIME = r"$T_{\mathrm{train}}$ (s)"
TUNE_TRAIN_TIME = r"$T_{\mathrm{tune}} + T_{\mathrm{train}}$ (s)"
PREP_TUNE_TRAIN_TIME = r"$T_{\mathrm{prep}} + T_{\mathrm{tune}} + T_{\mathrm{train}}$ (s)"
OFFLINE_TIME = r"$T_{\mathrm{offline}}$ (s)"
INFERENCE_TIME = r"$T_{\mathrm{inf}}$ (s)"
REFERENCE_TIME = r"$T_{\mathrm{ref}}$ (s)"
BREAKEVEN = "N"
EPOCH_TIME = "Training time per epoch (s)"
TUNE_EPOCHS = r"$E_{\mathrm{tune}}$"
TRAIN_EPOCHS = r"$E_{\mathrm{train}}$"
EPOCH_COUNT_COLUMNS = {TUNE_EPOCHS, TRAIN_EPOCHS}
ERROR = "Relative L2 Error"
ERROR_STD = "Relative L2 Error (std)"
NORMALIZED_ERROR = "Normalized Relative L2 Error"
NORMALIZED_ERROR_STD = "Normalized Relative L2 Error (std)"
ONE_STEP_ERROR = "One-step Relative L2 Error"
ONE_STEP_ERROR_STD = "One-step Relative L2 Error (std)"
# Each test error column, its standard-deviation column and its metrics.csv name.
ERROR_COLUMNS = {
    ERROR: (ERROR_STD, "relative_l2"),
    NORMALIZED_ERROR: (NORMALIZED_ERROR_STD, "normalized_relative_l2"),
    ONE_STEP_ERROR: (ONE_STEP_ERROR_STD, "one_step_relative_l2"),
}
ERROR_STDS = {error: std for error, (std, _) in ERROR_COLUMNS.items()}
SEEDS = "Seeds"
PARAMETERS = "Model parameters"
MAX_PARAMETERS = "max " + PARAMETERS
PARAMETER_COLUMNS = {PARAMETERS, MAX_PARAMETERS}
IDENTITY_COLUMNS = ["Problem", "Dimension", "Model", "Model Library"]
MODEL_COLUMNS = ["Problem", "Dimension", "Task", "Model", "Model Library"]
STATS_COLUMNS = [*IDENTITY_COLUMNS, PARAMETERS, EPOCH_TIME,
                 DATA_TIME, PREP_TIME, TUNE_TIME, TRAIN_TIME, INFERENCE_TIME,
                 ERROR, NORMALIZED_ERROR, SEEDS]
EPOCH_COLUMNS = [*MODEL_COLUMNS, TUNE_EPOCHS, TRAIN_EPOCHS]
SECOND_COLUMNS = (DATA_TIME, PREP_TIME, TUNE_TIME, TRAIN_TIME, TUNE_TRAIN_TIME, PREP_TUNE_TRAIN_TIME,
                  OFFLINE_TIME, REFERENCE_TIME, INFERENCE_TIME)
# Each seconds column also has a minutes twin, exported as its own comparison table.
MINUTE_COLUMNS = {column: column.replace("(s)", "(min)") for column in SECOND_COLUMNS}
TIME_COLUMNS = {*SECOND_COLUMNS, *MINUTE_COLUMNS.values()}
# Headers already written in LaTeX, so render_table must not escape them.
LATEX_HEADERS = {*TIME_COLUMNS, *EPOCH_COUNT_COLUMNS}
NUMERIC_COLUMNS = {*ERROR_COLUMNS, *ERROR_STDS.values(), EPOCH_TIME, BREAKEVEN, *TIME_COLUMNS}
RIGHT_ALIGNED_COLUMNS = {*NUMERIC_COLUMNS, *PARAMETER_COLUMNS, *EPOCH_COUNT_COLUMNS}
COMPARISON_MODELS = ["DeepONet", "POD-DeepONet", "FNO"]
COMPARISON_MODEL_SELECTIONS = {
    "pipe_flow": {
        "physics_deeponet_data": "DeepONet",
        "physics_pod_deeponet_data": "POD-DeepONet",
        "physics_fno_data": "FNO",
    },
    "pipe_flow_transient": {
        "field_physics_deeponet_data": "DeepONet",
        "field_physics_pod_deeponet_data": "POD-DeepONet",
        "field_physics_fno_data": "FNO",
    },
    "pfr_heat": {
        "deeponet_fno_data": "DeepONet",
        "pod_deeponet_fno_data": "POD-DeepONet",
        "fno_data": "FNO",
    },
}
RESIDUAL = "Residual on test set"
PFR_HEAT_RESIDUALS = ("species_pde_loss", "gas_energy_pde_loss", "wall_energy_pde_loss", "boundary_loss")
# Problem, model ID stem (+ "_data" / "_physics"), row label, and the test
# metrics summed as the residual. Every pipe row sums the PDE and boundary
# residuals of one shared stencil for its problem, whatever the model trained
# on; the rollouts are scored on their recursive trajectories.
SHARED_RESIDUALS = ("shared_pde_residual_mse", "shared_bc_residual_mse")
# The steady equation changed scale; older measurements must remain blank.
STEADY_SHARED_RESIDUALS = ("shared_pde_residual_mse_v2", "shared_bc_residual_mse")
RECURSIVE_SHARED_RESIDUALS = ("recursive_shared_pde_residual_mse", "recursive_shared_bc_residual_mse")
PHYSICS_COMPARISONS = (
    ("pipe_flow", "physics_fno", "FNO", STEADY_SHARED_RESIDUALS),
    ("pipe_flow", "physics_deeponet", "DeepONet", STEADY_SHARED_RESIDUALS),
    ("pipe_flow", "physics_pod_deeponet", "POD-DeepONet", STEADY_SHARED_RESIDUALS),
    ("pipe_flow_transient", "field_physics_fno", "FNO", SHARED_RESIDUALS),
    ("pipe_flow_transient", "field_physics_deeponet", "DeepONet", SHARED_RESIDUALS),
    ("pipe_flow_transient", "field_physics_pod_deeponet", "POD-DeepONet", SHARED_RESIDUALS),
    ("pipe_flow_transient", "rollout_physics_deeponet", "DeepONet (rollout)", RECURSIVE_SHARED_RESIDUALS),
    ("pipe_flow_transient", "rollout_physics_pod_deeponet", "POD-DeepONet (rollout)", RECURSIVE_SHARED_RESIDUALS),
    ("pipe_flow_transient", "rollout_physics_fno", "FNO (rollout)", RECURSIVE_SHARED_RESIDUALS),
    ("pfr_heat", "fno", "FNO--FNO", PFR_HEAT_RESIDUALS),
    ("pfr_heat", "deeponet_fno", "DeepONet--FNO", PFR_HEAT_RESIDUALS),
    ("pfr_heat", "pod_deeponet_fno", "POD-DeepONet--FNO", PFR_HEAT_RESIDUALS),
)
# Decimal exponent shared by every error in the physics comparison table.
PHYSICS_ERROR_EXPONENT = -2
RESIDUAL_METRICS = {
    (problem, f"{stem}_{variant}"): metrics
    for problem, stem, _, metrics in PHYSICS_COMPARISONS
    for variant in ("data", "physics")
}
REFERENCE_RESIDUAL = "Reference residual on test set"
# Row label of a residual group, used when a problem has more than one. The
# transient field models and rollouts don't score the same time steps, so
# their reference residuals differ slightly.
RESIDUAL_GROUP_LABELS = {SHARED_RESIDUALS: "Field models", RECURSIVE_SHARED_RESIDUALS: "Rollouts"}
# Runs of one problem and group score the same reference solution; they may
# differ only by float32 summation order.
REFERENCE_RESIDUAL_RTOL = 1e-4


def reference_metric(metric: str) -> str:
    """Name the reference solution's counterpart of a model residual metric.

    Rollouts score their recursive trajectories, but the reference has only one
    trajectory, so ``recursive_shared_*`` maps to ``reference_shared_*``.
    """
    return "reference_" + metric.removeprefix("recursive_")


def _case_wall_times(path: Path) -> list[float]:
    """Read every case's generation wall time without loading solution arrays."""
    times = []
    with h5py.File(path, "r") as handle:
        for case in handle["cases"].values():
            try:
                seconds = float(json.loads(case.attrs["metadata"])["wall_time"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}: missing or invalid case wall_time") from exc
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"{path}: invalid case wall_time {seconds!r}")
            times.append(seconds)
    return times


def _split_path(problem: str, split: str, datasets_dir: Path) -> Path:
    directory, stem = PROBLEM_DATASETS[problem]
    return datasets_dir / directory / f"{stem}_{split}.h5"


def dataset_generation_seconds(problem: str, datasets_dir: Path = DEFAULT_DATASETS) -> float:
    """Sum generation wall times over the train, valid, and test splits."""
    return sum(sum(_case_wall_times(_split_path(problem, split, datasets_dir)))
               for split in ("train", "valid", "test"))


def reference_case_seconds(problem: str, datasets_dir: Path = DEFAULT_DATASETS) -> tuple[float, int]:
    """Return the mean reference solver time per test case and the test case count."""
    path = _split_path(problem, "test", datasets_dir)
    times = _case_wall_times(path)
    if not times:
        raise ValueError(f"{path}: no test cases")
    return statistics.fmean(times), len(times)


def _valid_seconds(manifest_path: Path, timings: dict, name: str) -> float:
    value = timings[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{manifest_path}: invalid {name} {value!r}")
    return float(value)


def _config_chain(manifest_path: Path):
    """Yield a run's manifest, then that of each run its hyperparameters came from.

    Follows ``provenance["train_config_source"]`` (``--no-tune --train-config
    <run>``) back to the run that tuned. Yields ``(path, None)`` last when the
    hyperparameters came from a JSON file, whose tuning is unknown.
    """
    seen = {manifest_path.resolve()}
    path = manifest_path
    manifest = json.loads(path.read_text(encoding="utf-8"))
    while True:
        yield path, manifest
        source = (manifest.get("provenance") or {}).get("train_config_source")
        if not source or source in {"tuning", "best"} or source.startswith("best:"):
            return
        if Path(source).is_file():
            yield Path(source), None
            return
        source_path = Path(source) / "manifest.json"
        if not source_path.is_file():
            raise ValueError(f"{path}: train_config_source {source!r} is not a run directory")
        if source_path.resolve() in seen:
            raise ValueError(f"{manifest_path}: train_config_source cycle through {source}")
        seen.add(source_path.resolve())
        source_manifest = json.loads(source_path.read_text(encoding="utf-8"))
        for key in ("problem_id", "model_id"):
            if source_manifest.get(key) != manifest.get(key):
                raise ValueError(f"{path}: train_config_source {source} has a different {key}")
        path, manifest = source_path, source_manifest


def tuning_seconds(manifest_path: Path) -> float:
    """Return a run's tuning time, following ``train_config_source`` when it is 0.

    Runs trained with ``--no-tune --train-config <run>`` before the runner
    recorded inherited tuning time report 0, so the chain is followed back to
    the run that tuned. Hyperparameters from a JSON file have an unknown tuning
    cost and give NaN.
    """
    for path, manifest in _config_chain(manifest_path):
        if manifest is None:
            return math.nan
        seconds = _valid_seconds(path, manifest["timings"], "tuning_seconds")
        if seconds:
            break
    return seconds


def tuning_epochs(manifest_path: Path) -> float:
    """Return the epochs per tuning trial of the run that tuned a run's hyperparameters.

    Gives NaN for hyperparameters from a JSON file and for runs that predate
    the ``tuning_budget`` record.
    """
    *_, (path, manifest) = _config_chain(manifest_path)
    epochs = None if manifest is None else (manifest.get("tuning_budget") or {}).get("epochs")
    if epochs is None:
        return math.nan
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
        raise ValueError(f"{path}: invalid tuning epoch count {epochs!r}")
    return epochs


def preprocessing_seconds(manifest_path: Path) -> float:
    """Return a run's one-time preprocessing time, T_prep.

    It is recorded once per run, on the parent of a multi-seed run. Runs that
    record ``evaluation_seconds`` but no ``preprocessing_seconds`` had nothing
    to preprocess and give 0; runs from before either was recorded give NaN.
    """
    timings = json.loads(manifest_path.read_text(encoding="utf-8"))["timings"]
    if "preprocessing_seconds" in timings:
        return _valid_seconds(manifest_path, timings, "preprocessing_seconds")
    return 0.0 if "evaluation_seconds" in timings else math.nan


def _member_metrics(manifest_path: Path) -> dict[str, object]:
    """Read parameters, epochs, train/inference seconds, and test errors of one member.

    ``executed_epochs`` is None for runs from before it was recorded, and an
    error the run does not record is NaN; the relative L2 error is required.
    """
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metadata = manifest["training_metadata"]
    epochs = metadata["config"]["epochs"]
    executed = metadata.get("executed_epochs")
    parameters = manifest["parameter_count"]
    for name, count in (("training epoch", epochs), ("executed epoch", executed), ("parameter", parameters)):
        if count is None and name == "executed epoch":
            continue
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            raise ValueError(f"{manifest_path}: invalid {name} count {count!r}")
    timings = manifest["timings"]
    metrics_path = manifest_path.with_name("metrics.csv")
    return {
        "parameters": parameters,
        "configured_epochs": epochs,
        "executed_epochs": executed,
        "train_seconds": _valid_seconds(manifest_path, timings, "final_training_seconds"),
        "inference_seconds": _valid_seconds(manifest_path, timings, "inference_seconds"),
        **{error: test_metric(metrics_path, metric, required=error == ERROR)
           for error, (_, metric) in ERROR_COLUMNS.items()},
    }


def executed_epoch_range(counts: list[int | None]) -> int | str | float:
    """Members' executed epochs: one count, ``min--max``, or NaN if any is unrecorded."""
    if any(count is None for count in counts):
        return math.nan
    low, high = min(counts), max(counts)
    return low if low == high else f"{low}--{high}"


def run_metrics(manifest_path: Path) -> dict[str, float | int | str]:
    """Read the metrics used in all table views from one selected run.

    Tuning time and epochs come from the parent manifest once (or the run its
    hyperparameters came from, see :func:`tuning_seconds`), and so does the
    preprocessing time. Training time, inference time, and each test error are
    averaged over the run's seed members, and each error's sample standard
    deviation is reported alongside the member count. An error that any member
    does not record is NaN. Training time per epoch divides by the executed
    epochs, or by the configured epochs for members that did not record them.
    """
    members = [_member_metrics(member / "manifest.json")
               for member in run_member_dirs(manifest_path.parent)]
    parameters = {member["parameters"] for member in members}
    if len(parameters) != 1:
        raise ValueError(f"{manifest_path}: seed members disagree on parameter_count {sorted(parameters)}")
    record = {
        PARAMETERS: parameters.pop(),
        TUNE_EPOCHS: tuning_epochs(manifest_path),
        TRAIN_EPOCHS: executed_epoch_range([member["executed_epochs"] for member in members]),
        EPOCH_TIME: statistics.fmean(
            member["train_seconds"] / (member["executed_epochs"] or member["configured_epochs"])
            for member in members
        ),
        PREP_TIME: preprocessing_seconds(manifest_path),
        TUNE_TIME: tuning_seconds(manifest_path),
        TRAIN_TIME: statistics.fmean(member["train_seconds"] for member in members),
        INFERENCE_TIME: statistics.fmean(member["inference_seconds"] for member in members),
        SEEDS: len(members),
    }
    for error, std in ERROR_STDS.items():
        values = [member[error] for member in members]
        if any(math.isnan(value) for value in values):
            record[error] = record[std] = math.nan
        else:
            record[error] = statistics.fmean(values)
            record[std] = statistics.stdev(values) if len(values) > 1 else 0.0
    return record


def run_residual(manifest_path: Path, metrics: tuple[str, ...]) -> float:
    """Average the sum of a run's test physics losses over its seed members.

    NaN when a member does not record one of them, as in older runs that
    record the physics losses under other names (``physics_loss``,
    ``constraint_loss``).
    """
    return statistics.fmean(
        sum(test_metric(member / "metrics.csv", metric, required=False) for metric in metrics)
        for member in run_member_dirs(manifest_path.parent)
    )


BEST_CONFIG_PREFIX = "best_config:"


def best_config_column(name: str) -> str:
    """Frame column for a trained hyperparameter, kept apart from search-space columns."""
    return BEST_CONFIG_PREFIX + name


def display_name(column: str) -> str:
    return column.removeprefix(BEST_CONFIG_PREFIX)


def format_config_value(value: object) -> str:
    """Format a trained hyperparameter like a search-space constant (3 s.f. floats)."""
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def run_best_config(manifest_path: Path) -> dict[str, str]:
    """Read the trained hyperparameters shared by a run's seed members.

    Members must agree on every key both configs name except ``seed``; the seed column lists each
    member's seed when the run has more than one.
    """
    run_dir = manifest_path.parent
    config = json.loads((run_dir / "best_config.json").read_text(encoding="utf-8"))
    members = run_member_dirs(run_dir)
    seeds = []
    for member in members:
        member_config = json.loads((member / "best_config.json").read_text(encoding="utf-8"))
        # Members store the trainer's full config (e.g. display_every), so only
        # keys named by both sides are compared, as in config_differences.
        differing = sorted(key for key in config.keys() & member_config.keys()
                           if key != "seed" and config[key] != member_config[key])
        if differing:
            raise ValueError(f"{member}: best_config differs from {run_dir} in {differing}")
        if "seed" in member_config:
            seeds.append(member_config["seed"])
    formatted = {name: format_config_value(value) for name, value in config.items() if name != "seed"}
    if seeds:
        formatted["seed"] = ",".join(str(seed) for seed in seeds)
    return formatted


def format_error_cell(mean: object, std: object, count: object) -> str:
    """Format an error as ``mean`` or ``mean $\\pm$ std`` for multi-seed runs."""
    if pd.isna(mean):
        return "-"
    if pd.isna(count) or int(count) <= 1 or pd.isna(std):
        return f"{mean:.3g}"
    return rf"{mean:.3g} $\pm$ {std:.2g}"


def row_exponent(means: pd.Series) -> int:
    """Pick the smallest decimal exponent among a row's means so each keeps three digits."""
    valid = [float(value) for value in means if not pd.isna(value) and float(value) != 0]
    if not valid:
        return 0
    return min(math.floor(math.log10(abs(value))) for value in valid)


def _scaled_number(value: float) -> str:
    """Two decimals, or ``m.mm\\times10^{n}`` from 1000 up (e.g. a diverged run).

    Neither form uses ``e`` notation, which LaTeX would print literally.
    """
    if abs(value) < 1000:
        return f"{value:.2f}"
    mantissa, exponent = f"{value:.2e}".split("e")
    return rf"{mantissa}\times10^{{{int(exponent)}}}"


def format_scaled_error_cell(
    mean: object, std: object, count: object, exponent: int, *, bold: bool = False
) -> str:
    """Format an error as ``$m.mm(s.ss)$`` scaled by a row-wide power of ten.

    The standard deviation sits in parentheses after the mean and shares its
    scale. Single-seed runs omit it; the lowest error in a row is set in bold.
    """
    if pd.isna(mean):
        return "-"
    scale = 10 ** exponent
    body = _scaled_number(float(mean) / scale)
    if not (pd.isna(count) or int(count) <= 1 or pd.isna(std)):
        body += f"({_scaled_number(float(std) / scale)})"
    if bold:
        body = rf"\mathbf{{{body}}}"
    return f"${body}$"


def format_search_value(value: SearchValue) -> str:
    """Format a search-space value using the paper's compact notation."""
    kind = value[0]
    if kind == "constant":
        item = value[1]
        return f"{item:g}" if isinstance(item, float) else str(item)
    if kind == "choice":
        return "(" + ",".join(f"{item:g}" if isinstance(item, float) else str(item)
                              for item in value[1]) + ")"
    lower, upper = value[1:]
    prefix = "L" if kind == "loguniform" else ""
    return f"{prefix}[{lower:g},{upper:g}]"


def build_model_dataframe(
    runs_dir: Path = DEFAULT_RUNS,
    datasets_dir: Path = DEFAULT_DATASETS,
    search_spaces: list[SearchSpaceRow] | None = None,
) -> pd.DataFrame:
    """Build one wide row per search-space problem/model, including models without runs.

    Runs of models with no ``SEARCH_SPACE_SPECS`` entry are ignored.
    """
    spaces = search_space_rows() if search_spaces is None else search_spaces
    variables = list(dict.fromkeys(name for _, _, space in spaces for name in space))
    space_by_key = {(problem, model): space for problem, model, space in spaces}
    if len(space_by_key) != len(spaces):
        raise ValueError("Duplicate problem/model in search spaces")
    runs = {(problem, model): path for problem, model, path in latest_run_paths(runs_dir)}
    keys = list(space_by_key)
    problems = list(dict.fromkeys(problem for problem, _ in keys))
    data_times = {problem: dataset_generation_seconds(problem, datasets_dir) for problem in problems}
    test_cases = {problem: reference_case_seconds(problem, datasets_dir) for problem in problems}
    records = []
    config_variables: dict[str, None] = {}
    for problem, model in keys:
        record = {
            "problem_id": problem,
            "model_id": model,
            "Problem": PROBLEM_NAMES[problem],
            "Dimension": PROBLEM_DIMENSIONS[problem],
            "Task": ROW_TASKS.get((problem, model), "Unknown"),
            "Model": ROW_MODEL_NAMES.get(
                (problem, model), MODEL_NAMES.get(model, model.replace("_", " "))
            ),
            "Model Library": MODEL_LIBRARIES.get(model, "Unknown"),
            DATA_TIME: data_times[problem],
            REFERENCE_TIME: test_cases[problem][0],
        }
        if (problem, model) in space_by_key:
            record[MAX_PARAMETERS] = max_search_parameters(
                problem, model, space_by_key[(problem, model)], runs.get((problem, model))
            )
        if (problem, model) in runs:
            record.update(run_metrics(runs[(problem, model)]))
            if (problem, model) in RESIDUAL_METRICS:
                metrics = RESIDUAL_METRICS[(problem, model)]
                record[RESIDUAL] = run_residual(runs[(problem, model)], metrics)
                record[REFERENCE_RESIDUAL] = run_residual(
                    runs[(problem, model)], tuple(map(reference_metric, metrics))
                )
            for name, value in run_best_config(runs[(problem, model)]).items():
                config_variables.setdefault(best_config_column(name))
                record[best_config_column(name)] = value
        space = space_by_key.get((problem, model), {})
        record.update({name: format_search_value(value) for name, value in space.items()})
        if space.get("latent_width") == POD_RANK_PLACEHOLDER:
            record["latent_width"] = pod_rank_label(problem, model)
        records.append(record)
    # Search-space and trained-hyperparameter columns must stay after INFERENCE_TIME.
    columns = ["problem_id", "model_id", "Problem", "Dimension", "Task", "Model",
               "Model Library", ERROR, ERROR_STD, NORMALIZED_ERROR, NORMALIZED_ERROR_STD,
               ONE_STEP_ERROR, ONE_STEP_ERROR_STD, SEEDS, PARAMETERS, MAX_PARAMETERS,
               TUNE_EPOCHS, TRAIN_EPOCHS, EPOCH_TIME, RESIDUAL, REFERENCE_RESIDUAL,
               DATA_TIME, PREP_TIME,
               TUNE_TIME, TRAIN_TIME, TUNE_TRAIN_TIME, PREP_TUNE_TRAIN_TIME, OFFLINE_TIME,
               REFERENCE_TIME, BREAKEVEN, INFERENCE_TIME, *variables, *config_variables]
    frame = pd.DataFrame.from_records(records, columns=columns)
    frame[INFERENCE_TIME] = frame[INFERENCE_TIME] / frame["problem_id"].map(
        {problem: count for problem, (_, count) in test_cases.items()}
    )
    frame[TUNE_TRAIN_TIME] = frame[TUNE_TIME] + frame[TRAIN_TIME]
    # Runs from before T_prep was recorded count it as 0.
    frame[PREP_TUNE_TRAIN_TIME] = frame[PREP_TIME].fillna(0) + frame[TUNE_TRAIN_TIME]
    frame[OFFLINE_TIME] = frame[DATA_TIME] + frame[PREP_TUNE_TRAIN_TIME]
    frame[BREAKEVEN] = [
        breakeven_evaluations(offline, reference, inference)
        for offline, reference, inference in zip(
            frame[OFFLINE_TIME], frame[REFERENCE_TIME], frame[INFERENCE_TIME]
        )
    ]
    return frame


def breakeven_evaluations(offline: float, reference: float, inference: float) -> float:
    """Solve T_offline + N T_inf = N T_ref for whole evaluations N.

    Gives ``inf`` when the surrogate is not faster than the reference solver
    (N undefined) and NaN when an input is missing.
    """
    if any(pd.isna(value) for value in (offline, reference, inference)):
        return math.nan
    saving = float(reference) - float(inference)
    if saving <= 0:
        return math.inf
    return float(math.ceil(float(offline) / saving))


def format_time(value: float) -> str:
    """Format seconds as plain digits: 3 significant figures, whole seconds from 1000 s."""
    value = float(value)
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return f"{value:.0f}"
    decimals = max(0, 2 - math.floor(math.log10(abs(value))))
    text = f"{value:.{decimals}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def format_table_value(value: object, column: str) -> str:
    """Share value formatting between long and model-comparison tables."""
    if pd.isna(value):
        return "-"
    if column == "Dimension":
        return f"{value}D"
    if column == BREAKEVEN:
        return "--" if math.isinf(value) else f"{int(value):,}"
    if column in PARAMETER_COLUMNS or column == SEEDS:
        return f"{int(value):,}"
    if column in EPOCH_COUNT_COLUMNS:
        return value if isinstance(value, str) else str(int(value))
    if column in TIME_COLUMNS or column == EPOCH_TIME:
        return format_time(value)
    if column in NUMERIC_COLUMNS:
        return f"{value:.3g}"
    return latex_text(str(value))


def _error_cells(frame: pd.DataFrame, column: str = ERROR) -> pd.Series:
    """Render an error column as mean ± std using the frame's std/seed columns."""
    std = ERROR_STDS[column]
    if std not in frame or SEEDS not in frame:
        return frame[column].map(lambda value: format_table_value(value, column))
    return pd.Series(
        [format_error_cell(mean, deviation, count)
         for mean, deviation, count in zip(frame[column], frame[std], frame[SEEDS])],
        index=frame.index,
    )


def render_table(frame: pd.DataFrame, columns: list[str]) -> str:
    """Format a selected DataFrame view as a booktabs LaTeX tabular."""
    rendered = frame.loc[:, columns].copy()
    for column in rendered:
        rendered[column] = rendered[column].map(
            lambda value: format_table_value(value, column)
        )
    for column in ERROR_STDS:
        if column in columns:
            rendered[column] = _error_cells(frame, column)
    rendered = rendered.rename(columns={column: latex_text(display_name(column))
                                       for column in columns if column not in LATEX_HEADERS})
    alignment = "".join(
        "r" if column in RIGHT_ALIGNED_COLUMNS
        else "c" if column == "Dimension" or column not in MODEL_COLUMNS + STATS_COLUMNS
        else "l"
        for column in columns
    )
    return rendered.to_latex(index=False, escape=False,
                             column_format=alignment)


def _comparison_rows(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Select one row per problem and comparison model, preferring plain FNO."""
    candidates = frame.copy()
    candidates["priority"] = candidates["Model"].eq("FNO (data)").astype(int)
    candidates["Model"] = candidates["Model"].where(
        candidates["Model"].isin([*COMPARISON_MODELS, "FNO (data)"])
    ).replace({"FNO (data)": "FNO"})
    for problem, models in COMPARISON_MODEL_SELECTIONS.items():
        mask = candidates["problem_id"].eq(problem)
        candidates.loc[mask, "Model"] = candidates.loc[mask, "model_id"].map(models)
    selected = candidates.loc[candidates["Model"].notna(), ["Problem", "Model", *columns, "priority"]]
    return selected.sort_values("priority", kind="stable").drop_duplicates(
        ["Problem", "Model"], keep="first"
    )


def render_comparison_table(frame: pd.DataFrame, column: str) -> str:
    """Render selected variants, with plain FNO preferred for other problems."""
    is_error = column in ERROR_STDS
    extra = [name for name in (ERROR_STDS.get(column), SEEDS) if is_error and name in frame]
    selected = _comparison_rows(frame, [column, *extra])
    comparison = selected.pivot(index="Problem", columns="Model", values=column)
    comparison = comparison.reindex(index=list(PROBLEM_NAMES.values()), columns=COMPARISON_MODELS)
    # Bold only rows with a real comparison; a row with a lone entry stays plain.
    lowest_errors = (
        comparison.eq(comparison.min(axis=1), axis=0)
        & comparison.notna()
        & comparison.notna().sum(axis=1).ge(2).to_numpy()[:, None]
        if is_error else None
    )
    pivots = {name: selected.pivot(index="Problem", columns="Model", values=name)
              .reindex(index=comparison.index, columns=COMPARISON_MODELS)
              for name in extra}
    exponents = comparison.apply(row_exponent, axis=1) if is_error else None
    for model in COMPARISON_MODELS:
        if is_error:
            stds = pivots[ERROR_STDS[column]][model] if extra else [float("nan")] * len(comparison)
            counts = pivots[SEEDS][model] if extra else [1] * len(comparison)
            comparison[model] = [
                format_scaled_error_cell(mean, std, count, exponent, bold=bold)
                for mean, std, count, exponent, bold in zip(
                    comparison[model], stds, counts, exponents, lowest_errors[model]
                )
            ]
        else:
            comparison[model] = comparison[model].map(lambda value: format_table_value(value, column))
    comparison = comparison.reset_index()
    if is_error:
        comparison["Problem"] = [
            rf"{latex_text(problem)} ($\times 10^{{{exponent}}}$)"
            for problem, exponent in zip(comparison["Problem"], exponents)
        ]
    else:
        comparison["Problem"] = comparison["Problem"].map(latex_text)
    comparison.columns.name = None
    alignment = "@{}l" + ("r" if column in RIGHT_ALIGNED_COLUMNS else "c") * 3 + "@{}"
    return comparison.to_latex(index=False, escape=False, column_format=alignment)


def format_scientific(value: object, *, bold: bool = False) -> str:
    """Format seconds as ``$m.mm\\times10^{e}$`` (3 s.f.), or ``-`` when missing."""
    if pd.isna(value):
        return "-"
    mantissa, exponent = f"{float(value):.2e}".split("e")
    body = mantissa if int(exponent) == 0 else rf"{mantissa}\times10^{{{int(exponent)}}}"
    if bold:
        body = rf"\mathbf{{{body}}}"
    return f"${body}$"


def render_latency_table(frame: pd.DataFrame) -> str:
    """Render T_ref beside each comparison model's T_inf, both per test case.

    A T_inf cell is bold when it beats T_ref; the T_ref cell is bold when it
    beats every surrogate in its row.
    """
    problems = list(PROBLEM_NAMES.values())
    inference = (_comparison_rows(frame, [INFERENCE_TIME])
                 .pivot(index="Problem", columns="Model", values=INFERENCE_TIME)
                 .reindex(index=problems, columns=COMPARISON_MODELS))
    reference = frame.groupby("Problem")[REFERENCE_TIME].first().reindex(problems)
    lines = [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        rf" &  & \multicolumn{{{len(COMPARISON_MODELS)}}}{{c}}{{{INFERENCE_TIME}}} \\",
        rf"\cmidrule(lr){{3-{2 + len(COMPARISON_MODELS)}}}",
        " & ".join(["Problem", REFERENCE_TIME, *map(latex_text, COMPARISON_MODELS)]) + r" \\",
        r"\midrule",
    ]
    for problem in problems:
        ref = reference[problem]
        surrogates = inference.loc[problem].dropna()
        ref_bold = not pd.isna(ref) and not surrogates.empty and bool((ref < surrogates).all())
        cells = [latex_text(problem), format_scientific(ref, bold=ref_bold)]
        cells.extend(
            format_scientific(value, bold=not pd.isna(value) and not pd.isna(ref) and value < ref)
            for value in inference.loc[problem]
        )
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def _render_physics_pairs(frame: pd.DataFrame, alignment: str, headers: list[str], cells) -> str:
    """Render one row per data/physics model pair, grouped by problem.

    ``cells(data, physics)`` gives the cells after Problem and Model. Pairs
    without runs stay in the table with ``-`` cells.
    """
    keys = [(problem, f"{stem}_{variant}")
            for problem, stem, _, _ in PHYSICS_COMPARISONS for variant in ("data", "physics")]
    rows = frame.set_index(["problem_id", "model_id"]).reindex(keys)
    lines = [
        rf"\begin{{tabular}}{{@{{}}ll{alignment}@{{}}}}",
        r"\toprule",
        " & ".join(["Problem", "Model", *headers]) + r" \\",
    ]
    previous = None
    for problem, stem, label, _ in PHYSICS_COMPARISONS:
        data, physics = rows.loc[(problem, f"{stem}_data")], rows.loc[(problem, f"{stem}_physics")]
        if problem != previous:
            lines.append(r"\midrule")
        lines.append(" & ".join([
            latex_text(PROBLEM_NAMES[problem]) if problem != previous else "",
            latex_text(label),
            *cells(data, physics),
        ]) + r" \\")
        previous = problem
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def _lowest_physics_errors(frame: pd.DataFrame) -> set[tuple[str, str]]:
    """Keys of each problem's lowest data and lowest physics error.

    As in the model-comparison tables, a problem/variant with fewer than two
    errors has no comparison, so nothing in it is marked.
    """
    errors = frame.set_index(["problem_id", "model_id"])[ERROR]
    lowest: set[tuple[str, str]] = set()
    for problem in dict.fromkeys(problem for problem, *_ in PHYSICS_COMPARISONS):
        for variant in ("data", "physics"):
            keys = [(problem, f"{stem}_{variant}")
                    for other, stem, _, _ in PHYSICS_COMPARISONS if other == problem]
            values = errors.reindex(keys).dropna()
            if len(values) >= 2:
                lowest.update(values.index[values.eq(values.min())])
    return lowest


def render_physics_table(frame: pd.DataFrame) -> str:
    """Render each data/physics model pair's test error and epoch time.

    Errors share the ``PHYSICS_ERROR_EXPONENT`` scale named in their headers,
    and each problem's lowest data and lowest physics error are bold.
    """
    lowest = _lowest_physics_errors(frame)
    scale = rf"($\times 10^{{{PHYSICS_ERROR_EXPONENT}}}$)"
    return _render_physics_pairs(
        frame, "rrc",
        [f"Rel. L2 (data) {scale}", f"Rel. L2 (physics) {scale}",
         "Time per epoch (s) (data / physics)"],
        lambda data, physics: [
            *(format_scaled_error_cell(row[ERROR], row[ERROR_STD], row[SEEDS],
                                       PHYSICS_ERROR_EXPONENT, bold=row.name in lowest)
              for row in (data, physics)),
            " / ".join(format_table_value(row[EPOCH_TIME], EPOCH_TIME) for row in (data, physics)),
        ],
    )


def render_physics_residual_table(frame: pd.DataFrame) -> str:
    """Render each data/physics model pair's test residual."""
    return _render_physics_pairs(
        frame, "rr",
        [f"{RESIDUAL} (data)", f"{RESIDUAL} (physics)"],
        lambda data, physics: [format_scientific(row[RESIDUAL]) for row in (data, physics)],
    )


def render_physics_reference_table(frame: pd.DataFrame) -> str:
    """Render the reference solution's test residual next to the models' range.

    The reference is summed over the same terms as the model residuals in
    ``physics_comparison_residual.tex``. It doesn't depend on the model, so
    there is one row per problem and residual group: the mean over the runs
    that record it, which must agree to ``REFERENCE_RESIDUAL_RTOL``. The range
    covers the data and physics variants of the group's models. Cells without
    runs show ``-``.
    """
    rows = frame.set_index(["problem_id", "model_id"])
    groups: dict[tuple[str, tuple[str, ...]], list[tuple[str, str]]] = {}
    for problem, stem, _, metrics in PHYSICS_COMPARISONS:
        groups.setdefault((problem, metrics), []).extend(
            (problem, f"{stem}_{variant}") for variant in ("data", "physics")
        )
    group_counts = collections.Counter(problem for problem, _ in groups)
    lines = [
        r"\begin{tabular}{@{}llrr@{}}",
        r"\toprule",
        r"Problem & Models & Reference residual & Model residual range \\",
    ]
    previous = None
    for (problem, metrics), keys in groups.items():
        selected = rows.reindex(keys)
        references = selected[REFERENCE_RESIDUAL].dropna()
        if len(references) and not math.isclose(
            references.min(), references.max(), rel_tol=REFERENCE_RESIDUAL_RTOL
        ):
            raise ValueError(
                f"{problem}: reference residuals {references.min()!r} to {references.max()!r} "
                "differ between runs; were they evaluated on different test data?"
            )
        low, high = selected[RESIDUAL].min(), selected[RESIDUAL].max()
        span = (format_scientific(low) if pd.isna(low) or low == high else
                f"{format_scientific(low)} -- {format_scientific(high)}")
        if problem != previous:
            lines.append(r"\midrule")
        lines.append(" & ".join([
            latex_text(PROBLEM_NAMES[problem]) if problem != previous else "",
            RESIDUAL_GROUP_LABELS[metrics] if group_counts[problem] > 1 else "All",
            format_scientific(references.mean() if len(references) else math.nan),
            span,
        ]) + r" \\")
        previous = problem
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


def render_rollout_table(frame: pd.DataFrame) -> str:
    """Render each rollout model's one-step and full-rollout test errors.

    One-step errors are teacher-forced: each step starts from the reference
    state. Rollout errors feed every prediction back in over the whole
    trajectory; the normalized one is the test counterpart of the rollouts'
    selection metric. Models without runs stay in the table with ``-`` cells.
    """
    lines = [
        r"\begin{tabular}{@{}llrrr@{}}",
        r"\toprule",
        " & ".join(["Problem", "Model", "One-step rel. L2", "Rollout rel. L2",
                    "Rollout normalized rel. L2"]) + r" \\",
        r"\midrule",
    ]
    previous = None
    for _, row in frame.loc[frame["Task"].eq("rollout")].iterrows():
        cells = [
            latex_text(row["Problem"]) if row["Problem"] != previous else "",
            latex_text(row["Model"]),
            *(format_error_cell(row[error], row[ERROR_STDS[error]], row[SEEDS])
              for error in (ONE_STEP_ERROR, ERROR, NORMALIZED_ERROR)),
        ]
        lines.append(" & ".join(cells) + r" \\")
        previous = row["Problem"]
    lines.extend([r"\bottomrule", r"\end{tabular}", ""])
    return "\n".join(lines)


# Architecture search tables. A model's data and physics variants share one
# architecture search space, so they share a row. A cell the search space does
# not set is ``---``.
NOT_SEARCHED = "---"
DEEPONET_ARCHITECTURE_COLUMNS = ["Problem", "Model", "Branch width", "Trunk width",
                                 "Branch depth", "Trunk depth", "Latent width"]
FNO_ARCHITECTURE_COLUMNS = ["Problem", "Model or component", "Fourier modes", "Channels",
                            "Fourier layers", "Decoder layers"]
# Transient pipe flow has a field model and a rollout model of each network.
ARCHITECTURE_PROBLEM_NAMES = {
    ("pipe_flow_transient", "operator_cartesian"): "Transient pipe, field",
    ("pipe_flow_transient", "rollout"): "Transient pipe, rollout",
}
ArchitectureCells = list[tuple[str, list[str]]]


def _architecture_value(value: SearchValue) -> str:
    """Format a choice as ``(64, 128)`` and a constant as ``64``."""
    if value[0] == "choice":
        return "(" + ", ".join(format_search_value(("constant", item)) for item in value[1]) + ")"
    return format_search_value(value)


def _architecture_model_name(problem: str, model: str) -> str:
    name = ROW_MODEL_NAMES.get((problem, model), MODEL_NAMES.get(model, model.replace("_", " ")))
    return re.sub(r" \((?:data|physics)\)$", "", name)


def _deeponet_cells(problem: str, task: str | None, model: str,
                    space: dict[str, SearchValue]) -> ArchitectureCells:
    """A DeepONet's branch, trunk, and latent sizes; a POD-DeepONet's trunk is its POD basis.

    Scripts without separate trunk settings use one width (and depth) for both
    networks.
    """
    if "deeponet" not in model:
        return []
    pod = "pod_deeponet" in model

    def first(*keys: str) -> str:
        return _architecture_value(space[next(key for key in keys if key in space)])

    def trunk(key: str, branch_value: str) -> str:
        if key in space:
            return _architecture_value(space[key])
        return NOT_SEARCHED if pod else branch_value

    branch_width = first("width", "branch_width")
    branch_depth = first("branch_hidden_layers", "depth")
    latent = space.get("latent_width")
    latent_cell = (
        NOT_SEARCHED if latent is None or latent == POD_RANK_PLACEHOLDER
        else _architecture_value(latent)
    )
    return [(_architecture_model_name(problem, model), [
        branch_width, trunk("trunk_width", branch_width),
        branch_depth, trunk("trunk_hidden_layers", branch_depth), latent_cell,
    ])]


def _fno_component(space: dict[str, SearchValue], prefix: str = "", *,
                   modes_key: str = "modes", per_axis: bool = False) -> list[str]:
    """One FNO's cells; a wall FNO without its own setting uses the reactor's."""
    def key(name: str) -> str:
        return prefix + name if prefix + name in space else name

    def value(name: str) -> str:
        return _architecture_value(space[key(name)])

    if prefix + "modes_z" in space:
        modes = (f"Axial {_architecture_value(space[prefix + 'modes_z'])}, "
                 f"radial {_architecture_value(space[prefix + 'modes_r'])}")
    else:
        modes = value(modes_key) + (" per axis, shared" if per_axis else "")
    if key("hidden_channels") in space:
        channels = value("hidden_channels")
    else:
        channels = value("latent_channels")
    decoder = value("decoder_layers") if key("decoder_layers") in space else NOT_SEARCHED
    return [modes, channels, value("n_layers"), decoder]


def _fno_cells(problem: str, task: str | None, model: str,
               space: dict[str, SearchValue]) -> ArchitectureCells:
    """FNO rows. The PFR-with-wall FNO--FNO has a reactor and a wall FNO, and
    both of its DeepONet hybrids share one wall FNO search space."""
    if "deeponet" in model:
        if "wall_modes_z" not in space:
            return []
        return [("Wall FNO in both DeepONet hybrids", _fno_component(space, "wall_"))]
    if "fno" not in model:
        return []
    name = _architecture_model_name(problem, model)
    if "pfr_modes" in space:
        return [(f"{name}, reactor", _fno_component(space, modes_key="pfr_modes")),
                (f"{name}, wall", _fno_component(space, "wall_"))]
    # A 2D field FNO keeps ``modes`` modes along both axes; a rollout FNO steps
    # 1D profiles.
    per_axis = PROBLEM_DIMENSIONS[problem] == 2 and task != "rollout"
    return [(name, _fno_component(space, per_axis=per_axis))]


def render_architecture_table(spaces: list[SearchSpaceRow], cells, columns: list[str]) -> str:
    """Render ``cells``' rows in the paper's problem order, merging identical rows.

    Rows that share a problem and model label must have the same cells.
    """
    problem_order = list(PROBLEM_NAMES)
    rows: dict[tuple[str, str], list[str]] = {}
    for problem, model, space in sorted(spaces, key=lambda row: problem_order.index(row[0])):
        task = ROW_TASKS.get((problem, model))
        problem_name = ARCHITECTURE_PROBLEM_NAMES.get((problem, task), PROBLEM_NAMES[problem])
        for label, values in cells(problem, task, model, space):
            if rows.setdefault((problem_name, label), values) != values:
                raise ValueError(f"{problem_name}/{label}: rows sharing a label have different "
                                 f"architecture search spaces ({model})")
    lines = [
        rf"\begin{{tabular}}{{@{{}}ll{'c' * (len(columns) - 2)}@{{}}}}",
        r"\toprule",
        " & ".join(latex_text(column) for column in columns) + r" \\",
        r"\midrule",
        *(" & ".join(latex_text(cell) for cell in (*key, *values)) + r" \\"
          for key, values in rows.items()),
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    return "\n".join(lines)


def training_variant(frame: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Rows of one training variant, without the " (variant)" suffix in Model.

    Models with no physics variant train on data only, so the data view keeps
    them too.
    """
    suffix = f" ({variant})"
    if variant == "data":
        selected = frame.loc[~frame["Model"].str.endswith(" (physics)")].copy()
    else:
        selected = frame.loc[frame["Model"].str.endswith(suffix)].copy()
    selected["Model"] = selected["Model"].str.removesuffix(suffix)
    return selected


def comparison_filename(column: str) -> str:
    """Convert a display column, including LaTeX timing labels, to a filename."""
    plain = re.sub(r"\\[A-Za-z]+", "", display_name(column))
    name = re.sub(r"[^A-Za-z0-9]+", "_", plain).strip("_")
    return f"{name}.tex"


def export_tables(
    frame: pd.DataFrame,
    model_dir: Path = DEFAULT_MODEL_DIR,
    search_dir: Path = DEFAULT_SEARCH_DIR,
    search_spaces: list[SearchSpaceRow] | None = None,
) -> list[Path]:
    """Write ordered long views and one model-comparison table per value column.

    Search-space variables, the largest parameter count each search space
    allows, and the DeepONet and FNO architecture search tables come from the
    experiment scripts (``search_spaces``, read from them when not given) and
    are written to ``search_dir``; everything else, including the trained
    hyperparameters from ``best_config.json``, is written to ``model_dir``.
    """
    problem_order = {name: index for index, name in enumerate(PROBLEM_NAMES.values())}
    frame = frame.iloc[
        frame["Problem"].map(problem_order).fillna(len(problem_order)).argsort(kind="stable")
    ]
    trailing = list(frame.columns[frame.columns.get_loc(INFERENCE_TIME) + 1:])
    config_variables = [column for column in trailing if column.startswith(BEST_CONFIG_PREFIX)]
    search_variables = [column for column in trailing if column not in config_variables]
    spaces = search_space_rows() if search_spaces is None else search_spaces
    one_d = frame.loc[frame["Dimension"] == 1]
    two_d = frame.loc[frame["Dimension"] == 2]
    views = (
        (model_dir / "model_configs.tex", frame, MODEL_COLUMNS),
        (model_dir / "model_configs_1d.tex", one_d, MODEL_COLUMNS),
        (model_dir / "model_configs_2d.tex", two_d, MODEL_COLUMNS),
        (model_dir / "model_configs_data.tex", training_variant(frame, "data"), MODEL_COLUMNS),
        (model_dir / "model_configs_physics.tex", training_variant(frame, "physics"), MODEL_COLUMNS),
        (model_dir / "stats.tex", frame, STATS_COLUMNS),
        (model_dir / "stats_1d.tex", one_d, STATS_COLUMNS),
        (model_dir / "stats_2d.tex", two_d, STATS_COLUMNS),
        # Not epochs.tex: that is the comparison table of the trained ``epochs``.
        (model_dir / "epoch_counts.tex", frame, EPOCH_COLUMNS),
        (model_dir / "best_config.tex", frame, [*IDENTITY_COLUMNS, *config_variables]),
        (search_dir / "search_space.tex", frame, [*IDENTITY_COLUMNS, *search_variables]),
    )
    paths = []
    for path, selected, columns in views:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_table(selected, columns), encoding="utf-8")
        paths.append(path)
    for path, text in (
        (model_dir / "inference_latency_comparison.tex", render_latency_table(frame)),
        (model_dir / "physics_comparison.tex", render_physics_table(frame)),
        (model_dir / "physics_comparison_residual.tex", render_physics_residual_table(frame)),
        (model_dir / "physics_reference_residual.tex", render_physics_reference_table(frame)),
        (model_dir / "rollout_errors.tex", render_rollout_table(frame)),
        (model_dir / "breakeven_evaluations.tex", render_comparison_table(frame, BREAKEVEN)),
        (search_dir / "deeponet_architecture_search.tex",
         render_architecture_table(spaces, _deeponet_cells, DEEPONET_ARCHITECTURE_COLUMNS)),
        (search_dir / "fno_architecture_search.tex",
         render_architecture_table(spaces, _fno_cells, FNO_ARCHITECTURE_COLUMNS)),
    ):
        path.write_text(text, encoding="utf-8")
        paths.append(path)
    # One-step errors exist only for rollouts, which the model comparison does not select.
    excluded = {"problem_id", "model_id", "Problem", "Dimension", "Model", *ERROR_STDS.values(),
                ONE_STEP_ERROR, SEEDS, REFERENCE_TIME, BREAKEVEN, RESIDUAL, REFERENCE_RESIDUAL}
    for column in frame.columns:
        if column in excluded:
            continue
        directory = search_dir if column in search_variables or column == MAX_PARAMETERS else model_dir
        path = directory / comparison_filename(column)
        path.write_text(render_comparison_table(frame, column), encoding="utf-8")
        paths.append(path)
        if column in MINUTE_COLUMNS:
            minutes = MINUTE_COLUMNS[column]
            path = directory / comparison_filename(minutes)
            path.write_text(
                render_comparison_table(frame.assign(**{minutes: frame[column] / 60}), minutes),
                encoding="utf-8",
            )
            paths.append(path)
    duplicates = sorted({str(path) for path in paths if paths.count(path) > 1})
    if duplicates:
        raise ValueError(f"Tables overwritten by another table of the same name: {duplicates}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--search-dir", type=Path, default=DEFAULT_SEARCH_DIR)
    args = parser.parse_args()
    spaces = search_space_rows()
    frame = build_model_dataframe(args.runs_dir, args.datasets_dir, spaces)
    for path in export_tables(frame, args.model_dir, args.search_dir, spaces):
        print(f"Exported {path}")


if __name__ == "__main__":
    main()

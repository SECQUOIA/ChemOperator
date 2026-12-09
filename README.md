# ChemOperator

ChemOperator is a research library for generating chemical-reactor simulation
datasets and preparing them for neural-operator models. It provides a common
record format for reactor simulations, reproducible parameter sampling, lazy
HDF5 datasets, tensor preprocessing, and adapters for neural-operator workflows.

The repository includes Cantera-based CSTR and plug-flow reactor models,
a heterogeneous 1D packed-bed model, analytical steady and transient pipe-flow
models, a wrapper around an external quasi-2D catalytic membrane reactor
solver, and more on the way.

> [!IMPORTANT]
> ChemOperator is currently a research codebase, not a stable public release.
> APIs and the HDF5 schema may change. The Python import package is
> `chem_operator`.

## Features

- A shared `CaseSimulator` interface and `SimulationRecord` output schema
- Reproducible random, categorical, constant, and Cartesian-grid sampling
- Train/validation/test generation with one HDF5 file per split
- Lazy, worker-safe PyTorch dataset access with temporal or spatial windowing
- Field packing, state/delta targets, and reversible normalization
- DeepXDE, NeuralOperator, FNO, autoencoder, and POD utilities
- Headless direct and POD-DeepONet comparison and artifact helpers
- PhysicsNeMo PDE definitions for steady and transient Hagen–Poiseuille flow
- Packaged Cantera example mechanisms

## Supported simulators

| System | Simulator | Coordinates | Main fields | Solver |
| --- | --- | --- | --- | --- |
| Continuous stirred-tank reactor | `CSTRSim` | `t` | `T`, `P`, `X` | Cantera reactor network |
| Non-isothermal CSTR | `NonIsothermalCSTRSim` | `t` | `T`, `P`, `X` | Cantera with optional wall heat transfer |
| Lagrangian plug-flow reactor | `PFRLagrangianParticleSim` | `t` | `z`, `T`, `P`, `X`, `velocity` | Cantera constant-pressure reactor |
| Chain-of-reactors PFR | `PFRChainOfReactorsSim` | `z` | `t`, `T`, `P`, `X`, `velocity`, `residence_time` | Cantera steady reactor chain |
| Non-isothermal reactor-chain PFR | `PFRNonIsothermalChainOfReactorsSim` | `z` | Same as reactor-chain PFR | Cantera with optional wall heat transfer |
| Heterogeneous packed bed | `PackedBed1DSim` | `z` | `rhou`, `P`, `T`, `Y`, `X`, `Z`, `velocity` | IDA DAE solver and Cantera surface kinetics |
| Steady circular-pipe flow | `HagenPoiseuillePipeFlowSim` | `r` | `velocity` | Analytical |
| Startup circular-pipe flow | `TransientHagenPoiseuillePipeFlowSim` | `t`, `r` | `velocity`, `flow_rate` | Analytical Fourier–Bessel series |
| Quasi-2D catalytic membrane reactor | `CMRSim` | `z`, `r` | Thermochemical and flow fields | External Q2D executable or bundled tutorial output |

## Installation

### Requirements

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/) for the locked development environment
- A platform supported by the scientific and NVIDIA packages in
  [`pyproject.toml`](pyproject.toml)
- System SUNDIALS/IDA support may be needed when building `scikits-odes`

### Linux

Install [uv](https://docs.astral.sh/uv/) and clone the repository:
```bash
sudo apt update
sudo apt install -y git curl
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
git clone https://github.com/SECQUOIA/ChemOperator.git
cd ChemOperator
```

To use `packed_bed_1d`, install its native dependencies and the optional Python extra:
```bash
sudo apt install -y build-essential gfortran libsundials-dev libopenblas-dev liblapack-dev
test -f /usr/include/sundials/sundials_errors.h
uv sync --extra sundials
```

If apt is not available but module (ex: on an HPC cluster) is:
```bash
module load conda
conda create -y -p "$HOME/sundials-7" -c conda-forge "sundials=7.*"
export SUNDIALS_INST="$HOME/sundials-7"
test -f "$SUNDIALS_INST/include/sundials/sundials_errors.h"
export LD_LIBRARY_PATH="$SUNDIALS_INST/lib:${LD_LIBRARY_PATH:-}"
uv sync --extra sundials
```

### Windows (still in development)

```bash
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
$env:Path = "C:\Users\{put user here}\.local\bin;$env:Path"
git clone https://github.com/SECQUOIA/ChemOperator.git
cd ChemOperator
uv sync
```

Run commands inside the environment with `uv run`:

```bash
uv run python -c "import chem_operator; print(chem_operator.__file__)"
uv run pytest -v
```

The project uses a `src/` package layout. `uv sync` installs the working tree
and the unpublished `experiments` workspace member in editable form. Library
imports resolve to `src/chem_operator`; simulator and model examples resolve to
`experiments/src/experiments`. Keep the default development dependency group
enabled when running the examples. See [DEVELOPMENT.md](DEVELOPMENT.md) for both test suites.

### Cantera mechanisms

Importing `chem_operator` registers the packaged mechanism directory with
Cantera. Repository simulators can therefore use mechanism names such as
`ammonia-Ru-Ba-YSZ-CSM-2019.yaml` without an absolute path:

```python
import cantera as ct
import chem_operator  # Registers ChemOperator's packaged Cantera data.

gas = ct.Solution("ammonia-CO-H2-Alzueta-2023.yaml")
```

## Quick start

This example generates a small analytical pipe-flow dataset, saves it as HDF5,
and reads one complete radial profile.

```python
from pathlib import Path

import torch

from chem_operator.datasets import (
    ChemOperatorDataset,
    SimulationDatasetGenerator,
)
from experiments.pipe_flow.dataset_generator import (
    HagenPoiseuillePipeFlowSim,
)
from chem_operator.sampling import Constant, Uniform

output_dir = Path("datasets/quickstart")

simulator = HagenPoiseuillePipeFlowSim(
    parameter_space={
        "radius": Uniform(0.8e-3, 1.2e-3),
        "length": Uniform(0.8, 1.2),
        "dynamic_viscosity": Uniform(0.9e-3, 1.1e-3),
        "pressure_drop": Uniform(40.0, 80.0),
        "density": Constant(1000.0),
        "n_radial_points": Constant(64),
    }
)

generator = SimulationDatasetGenerator(simulator, output_dir, seed=7)
splits = generator.generate_splits(n_cases=10)
generator.save_splits(splits)

dataset = ChemOperatorDataset(
    output_dir / "pipe_flow_train.h5",
    task="field_map",
    coordinate_name="r",
    input_fields=("velocity",),
    output_fields=("velocity",),
    constant_inputs=(
        "radius",
        "length",
        "dynamic_viscosity",
        "density",
        "pressure_drop",
        "pressure_gradient",
    ),
    dtype=torch.float32,
)

try:
    sample = dataset[0]
    print(sample["input_fields"]["velocity"].shape)   # torch.Size([1])
    print(sample["output_fields"]["velocity"].shape)  # torch.Size([63])
    print(sample["output_coordinates"]["r"].shape)    # torch.Size([63])
    print(sample["metadata"]["reynolds_number"])
finally:
    dataset.close()
```

`save_splits` refuses to replace existing files by default. Pass
`overwrite=True` when replacement is intentional.

## Data pipeline

The main workflow separates simulation, storage, data selection, and
model-specific transformations:

```text
parameter specs
      │
      ▼
CaseSimulator.make_case(params)       ──► CaseParameters
      │
      ▼
CaseSimulator.run_case(case)          ──► SimulationRecord
      │
      ▼
SimulationDatasetGenerator            ──► <simulator>_{train,valid,test}.h5
      │
      ▼
ChemOperatorDataset / dataset adapter ──► raw dictionaries of PyTorch tensors
      │
      ▼
DataProcessor / model adapter         ──► model-ready x, y, constants, coordinates
```

### Parameter sampling

Parameter spaces map parameter names to specifications from
`chem_operator.sampling`:

| Specification | Behavior |
| --- | --- |
| `Constant(value)` | Returns the same value for every base case |
| `Uniform(low, high)` | Samples uniformly on the linear interval |
| `LogUniform(low, high)` | Samples uniformly in log space |
| `Normal(mean, std, clip=None)` | Samples a normal distribution with optional clipping |
| `Choice(values)` | Samples one discrete value |
| `CallableSample(fn)` | Calls `fn(rng)` for custom sampling |
| `Grid(values)` | Expands every base case over every Cartesian grid combination |

Random parameters use NumPy generators seeded independently for the three
splits (`seed`, `seed + 1`, and `seed + 2`). Grid parameters do not consume a
random draw. If a parameter space contains multiple `Grid` values, every
sampled base case produces their Cartesian product.

`generate_splits` defaults to fractions `0.8 / 0.1 / 0.1`. Fractions must sum
to one; integer rounding is assigned to train and validation first, with the
remainder placed in test.

### Simulation records

Every simulator returns:

```python
SimulationRecord(
    coordinates={"t": ...},
    fields={"T": ..., "P": ..., "X": ...},
    constants={"residence_time": ...},
    metadata={"mechanism": ..., "units": ...},
)
```

- `coordinates` contains independent axes such as time, axial distance, or
  radius.
- `fields` contains arrays defined on one or more coordinate axes.
- `constants` contains scalar or array-valued values fixed for the record.
  Nested dictionaries are supported.
- `metadata` contains JSON-serializable provenance and descriptive data.

For time-dependent Cantera records with `T`, `P`, and either `X` or `Y`,
`SimulationRecord.to_SolutionArray()` reconstructs a Cantera
`SolutionArray`.

### HDF5 layout

Each split uses schema `simulation-record-split-v0`:

```text
<simulator>_<split>.h5
├── field_names
├── constant_names
└── cases
    └── 000000
        ├── coordinates
        ├── fields
        ├── constants
        └── metadata (JSON attribute)
```

The generator adds the simulator name, split, seed, sampled parameters, and
case/grid indices to each record's metadata. Failed simulation cases are
reported and skipped.

## Loading datasets

`ChemOperatorDataset` scans the file once to build a sample index, then opens
the HDF5 handle lazily. Its state drops the open handle during serialization,
so each PyTorch `DataLoader` worker opens its own handle.

Every item has this structure:

```python
{
    "input_fields": {"T": tensor, "X": tensor},
    "output_fields": {"T": tensor, "X": tensor},
    "constant_inputs": {"residence_time": tensor},
    "input_coordinates": {"t": tensor},
    "output_coordinates": {"t": tensor},
    "metadata": {...},
}
```

The `task` controls how a record becomes samples:

| Task | Selection |
| --- | --- |
| `next_step` | Sliding input/output windows; typically one output step |
| `rollout` | Sliding windows intended for multi-step targets |
| `operator_pointwise` | First input window paired separately with each later output window |
| `operator_cartesian` | One sample per case: first input window to all later points |
| `steady_map` | First input window to the final requested output window |
| `field_map` | One sample per case: first grid point to the rest of a steady field |

Useful windowing options are:

- `n_steps_input` and `n_steps_output` for input and fixed output lengths
- `index_stride` for subsampling the selected coordinate
- `prediction_horizon` to choose the first output by coordinate distance
  instead of index distance
- `full_trajectory_mode=True` to return the remaining trajectory
- `dtype` to cast all numeric tensors

For `operator_cartesian` and `field_map`, the reader returns the complete
remaining trajectory regardless of `n_steps_output`. Coordinates unrelated
to `coordinate_name` are returned whole instead of being sliced. This is what
preserves the radial grid in a transient `(t, r)` velocity field.

Close datasets explicitly after use, especially before replacing an HDF5
file:

```python
dataset.close()
```

The reader also exposes lightweight discovery metadata without loading field
arrays. `inspect_fields()`, `inspect_constants()`, and
`inspect_coordinates()` return JSON-safe descriptors. Field, species, and
channel references can be resolved with `resolve_field()`,
`resolve_species()`, `resolve_channel()`, and
`resolve_channel_reference()`. Use `manifest()` or `fingerprint()` to record
the dataset view used by a checkpoint.

## Preprocessing

`DataProcessor` converts raw dictionaries into packed tensors while preserving
coordinates and metadata:

```python
import torch

from chem_operator.dataset_processing import (
    DataProcessor,
    FieldPacker,
    NormalizationConfig,
    ProcessedDataset,
    TargetTransformConfig,
)
from chem_operator.datasets import ChemOperatorDataset
from chem_operator.models import fit_zscore_normalizer

fields = ("velocity",)
constants = (
    "radius",
    "length",
    "dynamic_viscosity",
    "pressure_drop",
)

raw = ChemOperatorDataset(
    "datasets/pipe_flow_transient/"
    "pipe_flow_transient_train.h5",
    task="operator_cartesian",
    coordinate_name="t",
    input_fields=fields,
    output_fields=fields,
    constant_inputs=constants,
    dtype=torch.float32,
)

normalizer = fit_zscore_normalizer(raw, fields, constants)
processor = DataProcessor(
    field_packer=FieldPacker(
        channel_axis="last",
        variable_field_order=fields,
        constant_field_order=constants,
    ),
    normalizer=normalizer,
    normalization_config=NormalizationConfig(enabled=True),
    target_transform=TargetTransformConfig(mode="state"),
)
processed = ProcessedDataset(raw, processor)

item = processed[0]
print(item["x"].shape, item["y"].shape, item["constants"].shape)
processed.close()
```

### Packing and targets

`FieldPacker` flattens each field's feature dimensions into channels and
concatenates fields in the configured order. It supports channel-last and
channel-first tensors and can unpack predictions using its recorded layout.

`TargetTransformConfig` supports:

- `mode="state"` for absolute future states (`"absolute"` and `"identity"`
  are equivalent aliases)
- `mode="delta", multi_step_delta="direct"` for every future state minus the
  final input state
- `mode="delta", multi_step_delta="incremental"` for sequential increments
  (`"sequential"` is an alias)

Use `processor.inverse_reconstruct(prediction, model_input)` to denormalize a
prediction and, for delta targets, add it back to the appropriate reference
state.

### Normalization

The normalization module provides:

- `IdentityNormalizer`
- `ZScoreNormalizer`
- `RMSNormalizer`
- `MinMaxNormalizer`

Each supports field-wise and already-packed tensors, plus separate statistics
for state deltas. `fit_zscore_normalizer` streams trajectories rather than
loading an entire HDF5 split into memory. Fit statistics on the training split
only, then reuse them for validation, testing, and inference.

Every normalizer provides a versioned, JSON-safe `state_dict()`. Restore it
with `normalizer_from_state_dict()`; the same representation is also safe to
store with `torch.save` and load with `weights_only=True`.

## Model adapters

Adapters in `chem_operator.models` keep framework-specific shapes separate
from HDF5 ingestion:

| Adapter or utility | Purpose |
| --- | --- |
| `DeepXDEAdapter` | Builds DeepXDE pointwise or Cartesian-product operator arrays |
| `NeuralOperatorAdapter` | Applies channel conventions and optionally broadcasts constants |
| `FNOAdapter` | Builds complete channel-first 2D grids for NeuralOperator FNOs |
| `AutoencoderAdapter` | Concatenates complete trajectories into reconstruction pairs |

`FNOAdapter` channels can come from:

- sampled parameters in `sample["metadata"]["params"]`
- stored constants
- complete scalar fields
- one named species from a grouped field such as `X` or `Y`

For example:

```python
from chem_operator.models import FNOChannel

input_channels = (
    FNOChannel("T0", "parameter", "T0", unit="K"),
    FNOChannel("pressure_drop", "constant", "pressure_drop", unit="Pa"),
)
output_channels = (
    FNOChannel("velocity", "field", "velocity", unit="m/s"),
    FNOChannel("X_H2", "species", "X", species="H2"),
)
```

Use `fit_fno_zscore_normalizer` for this configurable interface. It computes
one scalar mean and standard deviation per channel, so the same statistics
broadcast to a different grid resolution. Only configure a solution field as
an input when it is available at inference time; otherwise it leaks target
information.

## PhysicsNeMo DeepONets

PhysicsNeMo has no DeepONet class, so `chem_operator.models` provides two built
from its `FullyConnected` MLP. PhysicsNeMo is imported only when one is
constructed.

| Network | Forward |
| --- | --- |
| `PhysicsNeMoDeepONet(branch_features, trunk_features, latent_width=, branch_width=, trunk_width=, num_layers=, activation=, num_outputs=1)` | `(branch [B, F], trunk [P, d] or [B, P, d]) -> [B, num_outputs, P]`; a shared trunk is evaluated once per batch |
| `PhysicsNeMoPODDeepONet(branch_features, pod, branch_width=, num_layers=, activation=)` | `branch [B, F] -> [B, *pod.output_shape]`; the branch predicts coefficients of a fixed `PODTransform` basis |

## Included experiments

The `experiments` package contains research simulators and model entry points.
Run them from the repository root, for example
`uv run python experiments/src/experiments/pipe_flow/deeponet.py --help`.
Model scripts share the budget and resource options documented in
[Model Usage](USAGE.md).
Direct and POD-DeepONets have separate entry points and write canonical run directories.

New model entry points use `OperatorProblem`, `OperatorExperiment`,
`parse_operator_args`, and `run_operator` from `chem_operator.experiments`.
`OperatorProblem` holds shared problem metadata, paths, and budget defaults;
`OperatorExperiment` supplies a model's split opener, trainer factory, search
space, evaluator, and tuning metric. `run_operator(args, problem, experiment)`
owns tuning, final training, seeds, caching, and run artifacts. See
[`experiments.pfr.deeponet`](experiments/src/experiments/pfr/deeponet.py) for an
entry point and its [`common` module](experiments/src/experiments/pfr/common.py)
for the shared problem and dataset setup.

Split openers return context managers built with `reader_split`, apply
`max_cases` at the underlying reader, and pass through the workflow's `cache`
choice. The public facade exposes these building blocks; orchestration helpers
such as `Tuner`, `build_tuning_config`, and `resolve_data_cache` are internal to
`chem_operator._experiments`.

| Script | Workflow |
| --- | --- |
| `experiments.{cstr,packed_bed_1d,pfr,pipe_flow}.deeponet` | Tune and train one direct DeepONet |
| `experiments.{cstr,packed_bed_1d,pfr,pipe_flow}.pod_deeponet` | Tune and train one POD-DeepONet |
| `experiments.{cstr,packed_bed_1d,pfr,pipe_flow}.plot` | Compare explicit canonical direct and POD run directories |
| [`experiments.pipe_flow.physics_deeponet`](experiments/src/experiments/pipe_flow/physics_deeponet.py) | PhysicsNeMo DeepONet data/physics-loss study |
| [`experiments.pipe_flow_transient.field_fno`](experiments/src/experiments/pipe_flow_transient/field_fno.py) | Neuraloperator FNO tuning, training, evaluation, checkpointing, and plots |
| [`experiments.pipe_flow_transient.field_physics_fno`](experiments/src/experiments/pipe_flow_transient/field_physics_fno.py) | PhysicsNeMo transient pipe-flow FNO workflow |
| [`experiments.pipe_flow_transient.field_physics_deeponet`](experiments/src/experiments/pipe_flow_transient/field_physics_deeponet.py) | PhysicsNeMo DeepONet for whole transient pipe-flow velocity fields |
| [`experiments.pipe_flow_transient.field_physics_pod_deeponet`](experiments/src/experiments/pipe_flow_transient/field_physics_pod_deeponet.py) | PhysicsNeMo POD-DeepONet for whole transient pipe-flow velocity fields |
| [`experiments.pfr_heat.fno`](experiments/src/experiments/pfr_heat/fno.py) | Coupled PhysicsNeMo reactor/wall FNO workflow |
| [`experiments.pfr_heat.deeponet_fno`](experiments/src/experiments/pfr_heat/deeponet_fno.py) | Coupled PhysicsNeMo-MLP reactor DeepONet and wall FNO workflow |
| [`experiments.pfr_heat.pod_deeponet_fno`](experiments/src/experiments/pfr_heat/pod_deeponet_fno.py) | Coupled reactor POD-DeepONet (training-only joint basis) and wall FNO workflow |
| [`experiments.pipe_flow_transient.rollout_deeponet`](experiments/src/experiments/pipe_flow_transient/rollout_deeponet.py) | DeepXDE DeepONet for one-step velocity prediction and recursive rollout |
| [`experiments.pipe_flow_transient.rollout_pod_deeponet`](experiments/src/experiments/pipe_flow_transient/rollout_pod_deeponet.py) | DeepXDE POD-DeepONet for one-step velocity prediction and recursive rollout |
| [`experiments.pipe_flow_transient.rollout_fno`](experiments/src/experiments/pipe_flow_transient/rollout_fno.py) | Neuraloperator 1D FNO for one-step velocity prediction and recursive rollout |
| [`experiments.pipe_flow_transient.rollout_physics_deeponet`](experiments/src/experiments/pipe_flow_transient/rollout_physics_deeponet.py) | PhysicsNeMo DeepONet for one-step velocity prediction and recursive rollout |
| [`experiments.pipe_flow_transient.rollout_physics_pod_deeponet`](experiments/src/experiments/pipe_flow_transient/rollout_physics_pod_deeponet.py) | PhysicsNeMo POD-DeepONet for one-step velocity prediction and recursive rollout |
| [`experiments.pipe_flow_transient.rollout_physics_fno`](experiments/src/experiments/pipe_flow_transient/rollout_physics_fno.py) | PhysicsNeMo 1D FNO for one-step velocity prediction and recursive rollout |
| [`experiments.q2d.generate_dataset`](experiments/src/experiments/q2d/generate_dataset.py) | Quasi-2D CMR base datasets, mesh-resolution sweeps, and tolerance sweeps |
| [`experiments.q2d.validate_solver`](experiments/src/experiments/q2d/validate_solver.py) | Bundled-reference and Docker-backed Q2D validation plots |
| [`experiments.q2d.fno`](experiments/src/experiments/q2d/fno.py) | Quasi-2D FNO training, superresolution, and break-even analysis |
| [`experiments.q2d.tfno`](experiments/src/experiments/q2d/tfno.py) | Quasi-2D tensorized FNO tuning, training, and evaluation |
| [`experiments.q2d.uno`](experiments/src/experiments/q2d/uno.py) | Quasi-2D U-shaped neural operator tuning, training, and evaluation |
| [`experiments.q2d.deeponet`](experiments/src/experiments/q2d/deeponet.py) | Fixed-mesh Q2D Cartesian DeepONet tuning, training, and evaluation |
| [`experiments.q2d.pod_deeponet`](experiments/src/experiments/q2d/pod_deeponet.py) | Fixed-mesh Q2D POD-DeepONet with a training-only joint field basis |
| [`experiments.diagnostics.processing`](experiments/src/experiments/diagnostics/processing.py) | Visual smoke test for preprocessing and inverse reconstruction |

The physics-informed model entry points accept
`--variant {data,physics,both}` (default `both`). The `physics` variant combines
supervised data loss with PDE and constraint losses; it is not physics-only training. The
`both` option runs independent data-only and physics-informed searches, writing
artifacts under model IDs suffixed with `_data` and `_physics`, respectively.

The DeepONet trainers do not import plotting code. Each model writes a
versioned canonical run containing its manifest, best configuration, history,
metrics, checkpoint, tuning trials, and bounded reconstructions. Run the
corresponding `plot.py` with the two run paths afterward to generate loss and
reconstruction figures.

The CSTR plotter reads saved run artifacts by default. Add `--co-histories`
to plot raw training-set CO histories, with optional `--dataset` and
`--co-output` paths; this diagnostic can also run without `--run`. Publication
plots use Matplotlib's built-in text rendering unless `--use-tex` is selected
(which requires an external LaTeX installation). CSTR validation comparisons
plot `normalized_relative_l2` for both FNO and DeepONet: the mean per-case error
on normalized outputs.

`chem_operator.models.relative_l2_loss` averages per-case norm ratios by
default; `reduction="none"` returns the individual ratios, and `eps` controls
the denominator floor. The `relative_l2` metric returned by
`StreamingRegressionMetrics.compute()` instead pools the squared errors and
reference values across all observations. These are
different statistics and should be compared using the same reduction.

POD checkpoints use `PODTransform.state_dict()` and
`PODTransform.from_state_dict()`. The tensor-based state retains the existing
checkpoint fields and supports `torch.load(..., weights_only=True)`.

Review each script's data paths, run-mode flags, trajectory limits, and compute
settings before launching it. The tuning scripts can be long-running and use a
GPU when PyTorch reports one as available. Examples are grouped by physical
case, with configuration beside their runners. Training runners write below
`artifacts/runs/<problem>/<model>/<run-id>` by default, and plotters write below
`artifacts/plots/<problem>/<model>/<run-id>` so the two trees mirror each other.
Project-level Ray state is written below `.ray/`.

The experiment tuning layer defaults `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0` when
starting a local Ray cluster, so local workers reuse the installed environment under
`uv run` instead of copying the project and reinstalling dependencies into
Ray's temporary directory. Set this variable to `1` before launching if you
need Ray's automatic uv environment replication for a distributed deployment.

## Quasi-2D packed-bed solver

`CMRSim` is a file-based wrapper for the separately maintained solver vendored
under [`Quasi-2D-packbed-experiement/`](Quasi-2D-packbed-experiement). Without
a solver command, its default tutorial cases parse the bundled reference CSV
files. New parameterized cases require a compiled executable or the provided
Docker image.

Build the image from the repository root:

```bash
docker build \
  -f Quasi-2D-packbed-experiement/docker/quasi2d-packbed/Dockerfile \
  -t chem-operator-q2d \
  Quasi-2D-packbed-experiement
```

Then configure the simulator:

```python
from experiments.q2d.dataset_generator import (
    CMRSim,
    default_docker_solver_command,
)

simulator = CMRSim(
    solver_command=default_docker_solver_command(),
    use_reference_if_no_solver=False,
    keep_case_dirs=True,
)
```

Generate the canonical Q2D train/validation/test splits, matched resolution
sweeps, and paired tolerance sweeps with the FNO simulator configuration:

```bash
uv run python experiments/src/experiments/q2d/generate_dataset.py
```

Use `--suite base`, `--suite resolution`, or `--suite tolerance` to generate
only that suite. `--n-cases` controls the canonical case count (default: 80).
The resolution sweep uses the six meshes formed by axial sizes 14, 16, 18
and radial sizes 6, 8. All generation suites require the Docker image. Bundled
tutorial outputs can be checked without Docker; pass `--radial-grid` to run
the Docker-backed validation cases instead:

```bash
uv run python experiments/src/experiments/q2d/validate_solver.py
uv run python experiments/src/experiments/q2d/validate_solver.py --radial-grid --lumen-points 3
```

Alternatively, set `CHEM_OPERATOR_Q2D_SOLVER_COMMAND`. The command may contain
`{case_dir}`, which is replaced with the absolute generated case directory.
See the [vendored solver README](Quasi-2D-packbed-experiement/external/Quasi-2D-packbed/README.md)
for its compilation, citation, and license information.

## Creating a simulator

Custom simulators implement the `CaseSimulator` protocol:

```python
from collections.abc import Mapping
from typing import Any

from chem_operator.datasets import CaseParameters, SimulationRecord
from chem_operator.sampling import ParameterSpec


class MySimulator:
    name = "my_simulator"

    def __init__(self, parameter_space):
        self._parameter_space = dict(parameter_space)

    @property
    def parameter_space(self) -> Mapping[str, ParameterSpec]:
        return self._parameter_space

    def make_case(self, params: Mapping[str, Any]) -> CaseParameters:
        return CaseParameters(
            initial_conditions={"state": params["initial_state"]},
            solver_parameters={"n_steps": params["n_steps"]},
        )

    def run_case(self, case: CaseParameters) -> SimulationRecord:
        # Run the physical or numerical model here.
        return SimulationRecord(
            coordinates={"t": ...},
            fields={"state": ...},
            constants={"control": ...},
            metadata={"solver": "my solver", "units": {"t": "s"}},
        )
```

Choose fields so that arrays varying along the selected coordinate use that
coordinate as their first dimension. Record constant values in `constants`,
not by repeating them along a field axis.

## Repository layout

```text
.
├── src/chem_operator/
│   ├── datasets.py              # Public dataset compatibility facade
│   ├── dataset_processing.py    # Public preprocessing compatibility facade
│   ├── normalization.py         # Public normalization compatibility facade
│   ├── models.py                # Public model compatibility facade
│   ├── _datasets/               # Dataset records, generation, and HDF5 reader
│   ├── _dataset_processing/     # Packing and reversible target transforms
│   ├── _normalization/          # Tensor normalizer implementations
│   ├── _models/                 # Adapters, POD, and training implementations
│   ├── sampling.py              # Parameter specifications
│   └── external/example_data/   # Packaged Cantera mechanisms
├── tests/                       # Library unit and integration tests
├── experiments/                 # Unpublished uv workspace member
│   ├── src/experiments/          # Simulators, dataset/model/plot entry points
│   └── tests/                    # Experiment tests, run in a separate session
├── nemo-examples/               # PhysicsNeMo prototypes
├── datasets/                    # Local generated datasets
├── artifacts/                   # Benchmark artifacts
└── Quasi-2D-packbed-experiement/ # External Q2D solver integration
```

Generated datasets, checkpoints, plots, and benchmark artifacts can be large.
Treat the checked-in examples as research outputs rather than package data
required to import `chem_operator`.

## Development

Test, static-analysis, and code-style instructions are in
[DEVELOPMENT.md](DEVELOPMENT.md).

## Current limitations and roadmap

- Dataset generation currently holds all records for a split in memory before
  writing them.
- The HDF5 schema is versioned as `v0` and has no migration layer.
- Scientific model presets remain in their experiment modules; shared CLI
  options are documented in [Model Usage](USAGE.md).
- FNO physics-informed loss and superresolution comparisons remain active
  research areas.
- Accuracy-constrained break-even analysis still needs matched tutorial cases
  solved at multiple resolutions.

Q2D-specific work is tracked in
[`experiments/src/experiments/q2d/TODO_fno.md`](experiments/src/experiments/q2d/TODO_fno.md).

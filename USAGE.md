# Usage

The first sections cover the experiment scripts: generating data, training,
plotting, and what each run records. [Using the library](#using-the-library)
covers the `chem_operator` API.

[Install the environment](README.md#installation) first, then run commands from
the repository root with `uv run`:

```bash
uv run python experiments/src/experiments/pfr/deeponet.py --help
```

## Generate, train, plot

Each problem uses the same command pattern. Replace `<problem>` and `<model>`
with entries from the table below:

```bash
uv run python experiments/src/experiments/<problem>/generate_dataset.py
uv run python experiments/src/experiments/<problem>/<model>.py [options]
uv run python experiments/src/experiments/<problem>/plot.py --recent
```

Dataset generators overwrite their existing splits. Check the linked generator
for its case count and parameter ranges before running it.

| Problem / generator | Model entry points | Run problem ID |
| --- | --- | --- |
| [cstr](experiments/src/experiments/cstr/generate_dataset.py) | `deeponet`, `pod_deeponet`, `fno` | `cstr_non_isothermal` |
| [pfr](experiments/src/experiments/pfr/generate_dataset.py) | `deeponet`, `pod_deeponet`, `fno` | `pfr_chain` |
| [packed_bed_1d](experiments/src/experiments/packed_bed_1d/generate_dataset.py) | `deeponet`, `pod_deeponet`, `fno` | `packed_bed_1d` |
| [pipe_flow](experiments/src/experiments/pipe_flow/generate_dataset.py) | `deeponet`, `pod_deeponet`, `fno`, `physics_deeponet`, `physics_pod_deeponet`, `physics_fno` | `pipe_flow` |
| [pipe_flow_transient](experiments/src/experiments/pipe_flow_transient/generate_dataset.py) | `field_fno`, `field_physics_fno`, `field_physics_deeponet`, `field_physics_pod_deeponet`, `rollout_deeponet`, `rollout_pod_deeponet`, `rollout_fno`, `rollout_physics_deeponet`, `rollout_physics_pod_deeponet`, `rollout_physics_fno` | `pipe_flow_transient` |
| [pfr_heat](experiments/src/experiments/pfr_heat/generate_dataset.py) | `fno`, `deeponet_fno`, `pod_deeponet_fno` | `pfr_heat` |
| [cmr](experiments/src/experiments/cmr/generate_dataset.py) | `fno`, `tfno`, `uno`, `deeponet`, `pod_deeponet` | `q2d_cmr` |

Defaults put data under `datasets/`, runs under
`artifacts/runs/<problem_id>/<model_id>/<run-id>/`, and plots under
`artifacts/plots/<problem_id>/`. Model IDs can differ from entry-point names;
use the run path printed by training. Set `EXPERIMENTS_PROJECT_ROOT` to an
existing directory to relocate the project data and artifacts, or use the
path options below. Ray temporary files live under the project root's `.ray/`.

The experiment tuning layer defaults `RAY_ENABLE_UV_RUN_RUNTIME_ENV=0` when
starting a local Ray cluster, so workers reuse the installed environment under
`uv run`. Set it to `1` before launching if a distributed deployment needs Ray's
automatic uv environment replication.

## Model options

Tuning and final training are both enabled by default; at least one must remain
enabled. Models share these options. Model-specific search spaces and budget
defaults live in their modules and `common.py`. Review these settings before
launching; tuning can be long-running and uses a GPU when PyTorch reports one
available.

| Option | Meaning / default |
| --- | --- |
| `--no-tune`, `--no-train` | Skip tuning or final training/evaluation. |
| `--data-dir PATH`, `--runs-root PATH` | Override dataset or run directory. |
| `--run-id ID` | Run name; defaults to a UTC timestamp. |
| `--device DEVICE` | `auto` (default), `cpu`, `cuda`, or another PyTorch device. |
| `--samples N`, `--tune-epochs N` | Number of tuning trials and epochs per trial. |
| `--epochs N` | Final-training epochs; defaults to twice `--tune-epochs`. |
| `--max-cases N` | First N physical cases per split, before adaptation; retain all rollout windows from those cases. |
| `--train-fraction F` | Train on the first ceil(F x N) of the N training cases, 0 < F <= 1; validation and test stay whole. Not with `--max-cases`. |
| `--train-config CONFIG` | `best` (default), `recent`, a completed run directory, or a JSON file. |
| `--seeds N [N ...]` | Final-training seeds; omitted means one flat run. Requires training. |
| `--tune-seed N` | Tuning seed; also the flat-run seed. Default: 42. |
| `--plot-cases N` | Test reconstructions to save; default: 2. |
| `--data-cache {auto,on,off}` | Cache adapted samples in CPU memory; default: `auto`. |
| `--num-workers N` | DataLoader workers; default: 0. |
| `--cpus-per-trial N` | Ray CPUs per trial; default: 1. |
| `--gpus-per-trial N` | Ray GPUs per trial; default: 1 for CUDA, otherwise 0. |
| `--concurrent-trials N` | Concurrent trials; default: 1. |
| `--time-budget SECONDS` | Tuning time limit; default: unlimited. |

`--data-cache auto` caches when the estimated samples, accounting for workers
and concurrent trials, fit within 50% of available RAM. Caching follows
resampling, normalization, and adaptation; readers close before cached splits
are used. With `off`, samples are computed on demand. The decision is recorded
under `provenance.data_loading` in the manifest. Start with zero loader workers
for cached data.

On one GPU, whole-GPU trials queue; fractional `--gpus-per-trial` permits sharing.
Concurrency can change tuning results even with a fixed seed, and a time budget
makes the completed trial count depend on machine speed. In model code,
`tune_metric` ranks trials and `checkpoint_metric` selects the saved epoch;
test metrics affect neither selection.

```bash
# Small CPU smoke run (generate the dataset first).
uv run python experiments/src/experiments/pipe_flow_transient/field_fno.py \
  --device cpu --max-cases 8 --samples 1 --tune-epochs 1 --epochs 1 --plot-cases 1

# Tune now, train later using the same run ID and runs root.
uv run python experiments/src/experiments/pfr/deeponet.py --run-id pfr_01 --no-train
uv run python experiments/src/experiments/pfr/deeponet.py --run-id pfr_01 --no-tune
```

With `--no-tune`, `--train-config best` reads the current run's saved config.
Use a run directory or JSON path to train under a new ID. `recent` selects the
newest completed tuned run of the same problem/model, excluding `--max-cases`
smoke runs, `--train-fraction` runs below 1, and runs trained only from saved
configurations.

### Multiple seeds and resuming

```bash
uv run python experiments/src/experiments/cstr/deeponet.py --run-id cstr_01 --seeds 42 43 44
uv run python experiments/src/experiments/cstr/deeponet.py --run-id cstr_01 --no-tune --seeds 45 46
```

Tuning artifacts stay at the run root; each seed writes a complete run under
`seeds/<seed>/`. Completed children are skipped on resume. A completed flat run
can also be extended with seeds. Extensions must preserve all saved
hyperparameter keys and values except `seed` and `epochs`; use
`--no-tune --train-config best`, or a new run ID for a different configuration.

Plotters aggregate completed members as mean ± standard deviation and write
reconstructions per seed. Pass the parent run to plot the aggregate or a
`seeds/<seed>` path to plot one member. `paper/export_model_tables.py` also
reports aggregate test errors and seed counts.

### Paper tables

```bash
uv run python paper/export_model_tables.py
```

writes the manuscript's LaTeX tables: run results to `paper/Tables/model`
and search spaces to `paper/Tables/search` (`--model-dir`, `--search-dir`).
Each model with a search space gets its newest completed run in
`artifacts/runs` (`--runs-dir`), skipping `--max-cases` and
`--train-fraction` runs. Dataset generation and reference solver times come
from the case wall times in `datasets/` (`--datasets-dir`). Values a run
does not record are left blank.

The other scripts in `paper/` write the remaining manuscript inputs:

- `export_dataset_summary_table.py`: case counts, sizes and solver times
  per dataset, to `paper/Tables`.
- `export_data_generation_tables.py`: each simulator's sampled and full
  parameter tables, to `paper/Tables/data_generation`, with notation and
  units from `paper/variable_latex_map.tsv`. It also warns when saved
  datasets fall outside the configured parameter ranges.
- `export_nemo_pdes.py`: the PhysicsNeMo PDE residuals from the dataset
  generators, as text and LaTeX, to `paper/Eqs`.
- `export_plots.py`: copies the plots in `artifacts/plots` to
  `paper/Figures` (`--include-seeds` adds per-seed plots).

### Reduced training data

`--train-fraction F` trains on the first ceil(F x N) training cases. Cases are
independent random draws named in draw order, so this subset is unbiased and
smaller fractions are nested in larger ones. Tuning trials, normalizer and POD
fits, and physics losses see only those cases. Validation and test use every
case, so test metrics stay comparable across fractions. Epoch flags still count
passes over the reduced set; scale `--tune-epochs`/`--epochs` by hand to equalize
optimizer steps.

```bash
for f in 0.05 0.1 0.25 1; do
  uv run python experiments/src/experiments/pfr_heat/fno.py \
    --train-fraction "$f" --run-id "frac_$f" --seeds 42 43 44
done
```

To reuse the full-data hyperparameters instead of tuning each fraction, add
`--no-tune --train-config <full-data run directory>`. Manifests record
`provenance.train_fraction` and `provenance.train_cases`.
Each record from `comparison_records(...)` carries the fraction as
`train_fraction`, for fraction x model tables. Model comparisons
(`validate_model_comparison` and plot overlays) only group runs with the same
fraction. Plot `--recent`, `--train-config recent`, and the paper tables skip
runs below 1, so pass ablation runs explicitly.

### Timings

A run's `manifest.json` records these under `timings`, besides tuning and final
training time:

- `preprocessing_seconds`: one-time work before tuning, such as fitting the
  normalizer and POD bases, itemized in `provenance.preprocessing_timings`. A
  multi-seed run records it once, on the parent.
- `inference_seconds`: time spent in model calls on the test set, synchronized
  on GPUs, at a fixed evaluation batch size (16; pfr_heat and CMR use their own
  smaller size). Rollouts count only their recursive rollouts. Older runs also
  timed data loading and metrics, so their values aren't comparable.
- `evaluation_seconds`: the whole test evaluation, including data loading,
  metrics and physics diagnostics.

Each generated case keeps `wall_time` as before: the solver alone, or the whole
solver wrapper for Q2D. Newly generated cases also record `solver_wall_time` (the
solver alone) and `case_wall_time` (the whole case). The CMR cost model adds
`preprocessing_seconds` to the offline cost.

## Plotting

Use repeated `--run` paths to compare compatible runs, or `--recent` to select
the latest completed full-data run per model. These selectors are mutually exclusive.

```bash
uv run python experiments/src/experiments/pfr/plot.py \
  --run artifacts/runs/pfr_chain/deeponet/pfr_01 \
  --run artifacts/runs/pfr_chain/fno/fno_01 --cases 2

# Plot recent runs across all problems; extra options go to each plotter.
uv run bash experiments/src/experiments/plot_all.sh
```

`--runs-root` changes discovery, `--output-dir` changes the plot root, and
`--cases N` selects a positive number of reconstructions. Individual outputs
use `<model_id>/<run-id>/`; overlays of comparable runs use
`comparisons/group_N/`, and `comparisons/all/` compares every selected model
(validation history and tuning; overlay only when all runs are comparable).
Matplotlib renders text by default; `--use-tex` requires an external LaTeX installation.
Field plots use `manifest.json["units"]` on 1D y-axes and 2D colorbars
(e.g., `velocity [m/s]` and `|Error| [m/s]`). Missing or dimensionless units
leave labels without unit brackets.

## Problem-specific behavior

- **CSTR:** the generator currently writes only non-isothermal splits. Models
  use a shared log-time grid. Saved-run plots need no training archive; raw CO
  histories require it and are an optional standalone diagnostic:
  `uv run python experiments/src/experiments/cstr/plot.py --co-histories`.
  Override its input and output with `--dataset` and `--co-output`.
  Validation comparisons plot `normalized_relative_l2` for FNO and DeepONet:
  the mean per-case error on normalized outputs.
- **PFR:** the generator writes Lagrangian, chain, and non-isothermal chain
  datasets; the listed models train on the chain dataset.
- **Packed bed:** FNO uses fixed physical positions up to `0.05 m`; DeepONets
  use relative positions through each recorded endpoint. Grid resolution is
  defined in [common.py](experiments/src/experiments/packed_bed_1d/common.py).
- **Steady pipe flow:** `deeponet` and `pod_deeponet` use DeepXDE, `fno` uses
  NeuralOperator, and `physics_deeponet`, `physics_pod_deeponet` and
  `physics_fno` use PhysicsNeMo. All four of these share one trainer and
  PhysicsInformer's finite-difference residual, as the transient models do.
- **Transient pipe flow:** field models predict a time/radius field; rollout
  models predict the next radial profile and report both one-step and recursive
  errors. Pipe length is an input; checkpoints trained without it require
  retraining for the restored input dimensions. `field_fno` and `rollout_fno`
  use NeuralOperator; `rollout_deeponet` and `rollout_pod_deeponet` use DeepXDE.
  The `field_physics_*` and `rollout_physics_*` models use PhysicsNeMo.
- **PFR heat:** reactor FNO, DeepONet, or POD-DeepONet predictions feed the wall
  FNO. The POD basis is fitted on training reactor fields only.

The following entry points accept `--variant {data,physics,both}` (default:
`both`): `pipe_flow.fno`, `pipe_flow.physics_deeponet`,
`pipe_flow.physics_pod_deeponet`, `pipe_flow.physics_fno`, the six
`pipe_flow_transient` `field_physics_*` and `rollout_physics_*` scripts, and all
three PFR-heat models. `physics` combines supervised data and physics losses;
`both` runs separate searches with `_data` and `_physics` model IDs.

The three `pipe_flow_transient` `rollout_physics_*` scripts also tune the
one-step `target`: `state` predicts the next profile and `delta` predicts the
normalized change from the current profile, which is added back during
rollouts. Trials are ranked on the next profile's error either way, and
`best_config.json` records the chosen target. The POD-DeepONet fits a basis
for each target before tuning.

### Shared physics residual diagnostics

The `pipe_flow`, `pipe_flow_transient`, and `pfr_heat` evaluators report
held-out PDE and boundary residuals alongside the discrete residuals of the
analytical or BVP reference solution (`reference_shared_*`). These reference
values show the discretization floor on the same held-out grid; they need not
be zero. Residual calculations are excluded from model inference timing.

Steady-pipe predictions are scored on the dimensionless equation
`-x u'' - u' - 4x = 0` (`x = r / R`, velocity divided by its centerline value),
the transient equation at steady state. PhysicsInformer's meshless radial
differences give the PDE residual, and a second-order one-sided derivative
gives the centerline condition. The same stencil is the training loss of every
steady physics model, so `pde_loss` and `boundary_loss` equal
`shared_pde_residual_mse_v2` and `shared_bc_residual_mse`. The versioned PDE
key distinguishes the new scale from historical steady runs; the paper exporter
leaves their residual cells blank until rerun. Transient residual keys are unchanged.
Uniform-grid validation happens in the CPU data adapter, outside the
differentiable training loss.

Transient-pipe field predictions and recursive trajectories use centered time
differences and meshless radial differences for the shared PDE residual.
Rollout `teacher_forced_physics_loss` and `teacher_forced_constraint_loss`
evaluate one-step predictions from reference inputs, using a backward time
difference. The `recursive_shared_*` metrics evaluate predictions fed back
through the complete trajectory, using centered time differences; the two
sets differ in both inputs and stencil.

Field `shared_bc_residual_mse` averages initial-condition, wall, and centerline
terms. Rollout `recursive_shared_bc_residual_mse` averages only wall and
centerline terms, since the initial state is supplied. The corresponding
rollout `reference_shared_bc_residual_mse` uses the same two-term average.

### CMR

Generating datasets requires the solver's Docker image; build it as described in
the [installation steps](README.md#docker-cmr-data-generation-only). Training and
plotting don't use it.

The generator defaults to all three suites. `--n-cases` affects the base suite
only (default: 100, including within `all`); resolution and tolerance suites have
their own configured counts.
The resolution sweep uses the six meshes formed by axial sizes 14, 16, 18 and
radial sizes 6, 8.

```bash
uv run python experiments/src/experiments/cmr/generate_dataset.py --suite base --n-cases 100
uv run python experiments/src/experiments/cmr/generate_dataset.py --suite resolution
uv run python experiments/src/experiments/cmr/generate_dataset.py --suite tolerance
uv run python experiments/src/experiments/cmr/fno.py --no-benchmark
```

Only FNO offers `--benchmark` / `--no-benchmark` (enabled by default), producing
mesh timing, cost, break-even, and superresolution artifacts after training.
TFNO, UNO, and DeepONets save training/evaluation artifacts without that stage.
The plotter's `--tolerance-comparison` also supports FNO runs only.

TFNO is the tensorized FNO variant; UNO is a U-shaped neural operator.
CMR DeepONets predict methane, hydrogen, and surface carbon from `T0` and
`SCCM`; selected cases must share geometry and coordinates. POD requires at
least two training cases and retains 99.9% of normalized output variance.

#### Validating and calling the solver

`validate_solver.py` checks the bundled tutorial outputs without Docker; pass
`--radial-grid` to run the Docker-backed validation cases instead:

```bash
uv run python experiments/src/experiments/cmr/validate_solver.py
uv run python experiments/src/experiments/cmr/validate_solver.py --radial-grid --lumen-points 3
```

`CMRSim` is a file-based wrapper for the solver. To run your own cases, give it a
solver command:

```python
from experiments.cmr.dataset_generator import (
    CMRSim,
    default_docker_solver_command,
)

simulator = CMRSim(
    solver_command=default_docker_solver_command(),
    use_reference_if_no_solver=False,
    keep_case_dirs=True,
)
```

If `solver_command` is omitted, `CMRSim` uses the
`CHEM_OPERATOR_Q2D_SOLVER_COMMAND` environment variable, for example to run a
locally compiled executable. Either command runs in the generated case directory
and may contain `{case_dir}`, which is replaced with that directory's absolute
path. `generate_dataset.py` and `validate_solver.py --radial-grid` always use the
Docker image and ignore the variable.

With neither set, `CMRSim` returns the bundled tutorial output whatever parameters
it is given. Pass `use_reference_if_no_solver=False` to raise an error instead.

### Preprocessing diagnostic

For a preprocessing diagnostic on configured reactor datasets, run
`uv run python experiments/src/experiments/diagnostics/processing.py`. It takes
no options, checks a processed batch and reconstruction round trip, and writes
`experiments/src/experiments/diagnostics/processing.png`.

## Run provenance

Each model writes a versioned canonical run containing its manifest, best
configuration, history, metrics, checkpoint, tuning trials, and bounded
reconstructions. DeepONet trainers do not import plotting code; use the
corresponding `plot.py` afterward as described under [Plotting](#plotting).

Every canonical run writes a validated `manifest.json` recording the Git commit,
worktree state, dependency lock hash, and hardware. Hardware includes the CPU
model (`cpu_model`), logical CPU count, total system RAM (`total_ram_bytes`),
and GPU details when CUDA is active.

`training_metadata.executed_epochs` records the number of epochs actually run,
including early stopping; `training_metadata.best_epoch` identifies the selected
checkpoint. For multi-seed runs, read these fields from each `seeds/<seed>/manifest.json`.
The existing `random_seed`, `tuning_seed`, and `seeds` fields identify the runs;
`provenance.data_loading` and `provenance.tuning_resources` describe their resources.

## Using the library

These sections follow the [data pipeline](README.md#data-pipeline) from
simulation to model-ready tensors. The README's
[quick start](README.md#quick-start) is a complete small example.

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

### Loading datasets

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

### Preprocessing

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

#### Packing and targets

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

#### Normalization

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

### Model adapters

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

### PhysicsNeMo DeepONets

PhysicsNeMo has no DeepONet class, so `chem_operator.models` provides two built
from its `FullyConnected` MLP. PhysicsNeMo is imported only when one is
constructed.

| Network | Forward |
| --- | --- |
| `PhysicsNeMoDeepONet(branch_features, trunk_features, latent_width=, branch_width=, trunk_width=, num_layers=, activation=, num_outputs=1)` | `(branch [B, F], trunk [P, d] or [B, P, d]) -> [B, num_outputs, P]`; a shared trunk is evaluated once per batch |
| `PhysicsNeMoPODDeepONet(branch_features, pod, branch_width=, num_layers=, activation=)` | `branch [B, F] -> [B, *pod.output_shape]`; the branch predicts coefficients of a fixed `PODTransform` basis |

### Losses and POD checkpoints

`chem_operator.models.relative_l2_loss` averages per-case norm ratios by
default; `reduction="none"` returns the individual ratios, and `eps` controls
the denominator floor (default: `1e-8`). Float16 and bfloat16 inputs use float32
loss arithmetic; float32 and float64 inputs retain their precision.
The `relative_l2` metric returned by
`StreamingRegressionMetrics.compute()` instead pools the squared errors and
reference values across all observations. These are
different statistics and should be compared using the same reduction.

POD checkpoints use `PODTransform.state_dict()` and
`PODTransform.from_state_dict()`. The tensor-based state retains the existing
checkpoint fields and supports `torch.load(..., weights_only=True)`.

### Creating a simulator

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

### Cantera mechanisms

Importing `chem_operator` registers the packaged mechanism directory with
Cantera. Repository simulators can therefore use mechanism names such as
`ammonia-Ru-Ba-YSZ-CSM-2019.yaml` without an absolute path:

```python
import cantera as ct
import chem_operator  # Registers ChemOperator's packaged Cantera data.

gas = ct.Solution("ammonia-CO-H2-Alzueta-2023.yaml")
```

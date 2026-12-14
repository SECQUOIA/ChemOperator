# Model usage

Run commands from the repository root. `uv sync` installs the library and the
editable `experiments` workspace package; `uv run` selects that environment.

```bash
uv sync
uv run python experiments/src/experiments/pfr/deeponet.py --help
```

For library APIs and model architecture details, see the [README](README.md).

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
| [q2d](experiments/src/experiments/q2d/generate_dataset.py) | `fno`, `tfno`, `uno`, `deeponet`, `pod_deeponet` | `q2d_cmr` |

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
and concurrent trials, fit within 25% of available RAM. Caching follows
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
  on GPUs, at a fixed evaluation batch size (16; pfr_heat and Q2D use their own
  smaller size). Rollouts count only their recursive rollouts. Older runs also
  timed data loading and metrics, so their values aren't comparable.
- `evaluation_seconds`: the whole test evaluation, including data loading,
  metrics and physics diagnostics.

Each generated case keeps `wall_time` as before: the solver alone, or the whole
solver wrapper for Q2D. Newly generated cases also record `solver_wall_time` (the
solver alone) and `case_wall_time` (the whole case). The Q2D cost model adds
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
`-x u'' - u' - 4x = 0` (`x = r / R`, velocity divided by its centreline value),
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

Full five-seed benchmark execution and publication figures remain tracked in
Issue #49.

### Q2D

New datasets require the external/Docker solver; see the
[solver setup](README.md#quasi-2d-packed-bed-solver). The generator defaults to
all three suites. `--n-cases` affects the base suite only (default: 100, including
within `all`); resolution and tolerance suites have their own configured counts.
The resolution sweep uses the six meshes formed by axial sizes 14, 16, 18 and
radial sizes 6, 8.

```bash
uv run python experiments/src/experiments/q2d/generate_dataset.py --suite base --n-cases 100
uv run python experiments/src/experiments/q2d/generate_dataset.py --suite resolution
uv run python experiments/src/experiments/q2d/generate_dataset.py --suite tolerance
uv run python experiments/src/experiments/q2d/fno.py --no-benchmark
```

Only FNO offers `--benchmark` / `--no-benchmark` (enabled by default), producing
mesh timing, cost, break-even, and superresolution artifacts after training.
TFNO, UNO, and DeepONets save training/evaluation artifacts without that stage.
The plotter's `--tolerance-comparison` also supports FNO runs only.

TFNO is the tensorized FNO variant; UNO is a U-shaped neural operator.
Q2D DeepONets predict methane, hydrogen, and surface carbon from `T0` and
`SCCM`; selected cases must share geometry and coordinates. POD requires at
least two training cases and retains 99.9% of normalized output variance.

For bundled-reference and Docker-backed validation commands, see
[solver setup and validation](README.md#quasi-2d-packed-bed-solver).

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

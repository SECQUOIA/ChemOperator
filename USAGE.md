# Model Usage

Be sure to run all commands from the repository root directory.

## Environment Setup

Run `uv sync` from the repository root to install the library and its unpublished
`experiments` workspace member, including the default development group.
The commands below use `uv run python -m experiments.<problem>.<entrypoint>`.
Alternatively, activate the environment and omit `uv run`:
* **Bash / Zsh:**
```bash
source .venv/bin/activate
```

* **PowerShell:**
```PowerShell
.venv\Scripts\Activate.ps1
```

`uv run python` selects the workspace environment automatically.

## Running Scripts

Execute your scripts using the following standard format:
```bash
uv run python -m experiments.<folder>.<script> [options]
```

Pass `--help` to a model or plotting entry point to see its effective CLI.
Generated datasets are written below `datasets/`; canonical model runs are
written below `artifacts/runs/` unless `--runs-root` is supplied, and plots are
written below `artifacts/plots/<problem_id>/` unless `--output-dir` is supplied.
The project root defaults to the uv workspace containing the editable package.
Set `EXPERIMENTS_PROJECT_ROOT` to an existing directory to place datasets and
artifacts elsewhere.

Each workflow keeps separate entry points for dataset generation, model runs,
and artifact plotting:

| Task | Command |
| --- | --- |
| Generate data | `uv run python -m experiments.<folder>.generate_dataset` |
| Tune and train | `uv run python -m experiments.<folder>.<model>` |
| Plot saved runs | `uv run python -m experiments.<folder>.plot --run PATH [--run PATH ...]` |

Plotters require `--run` or `--recent`, which are mutually exclusive. Repeat
`--run` to compare compatible runs. Use `--recent` instead of `--run` to plot
the newest completed run for every model, or `uv run bash experiments/src/experiments/plot_all.sh` to do
so across workflows; any extra arguments (e.g. `--use-tex`) are forwarded to
every plotter. Every plotter shares the same output options:

| Option | Default | Purpose |
| --- | --- | --- |
| `--output-dir PATH` | `artifacts/plots/<problem_id>` | Plot directory; mirrors `artifacts/runs/<problem_id>`. |
| `--cases N` | per workflow (1 to 3) | Number of test cases to plot; must be positive. |

Within the plot directory, each run is written to `<model_id>/<run-id>/` and
compatible runs are overlaid under `comparisons/group_N/`.

## Common model options

All model entry points share these options:

| Option | Default | Purpose |
| --- | --- | --- |
| `--tune`, `--no-tune` | tune | Enable or skip hyperparameter tuning. |
| `--train`, `--no-train` | train | Enable or skip final training and evaluation. |
| `--runs-root PATH` | `artifacts/runs` | Select the parent directory for run artifacts. |
| `--run-id ID` | UTC timestamp | Select the final run-directory component. |
| `--device DEVICE` | `auto` | Select `auto`, `cpu`, `cuda`, or another PyTorch device. |
| `--data-cache MODE` | `auto` | Precompute and keep model-ready samples in CPU memory: `auto`, `on`, or `off`. |
| `--num-workers N` | `0` | DataLoader worker processes per loader. Workers are only worth it for datasets too big to cache. More workers increases overhead and can very easily slow down training. |
| `--plot-cases N` | `2` | Number of test reconstructions to store. |
| `--train-config CONFIG` | `best` | Hyperparameters for final training: `best` (this run's `best_config.json`), `recent` (the newest tuned run of this model), a completed run directory, or a JSON file. |
| `--seeds SEED [SEED ...]` | unset | Train the final model once per seed under `<run>/seeds/<seed>/`; requires `--train`. |
| `--tune-seed N` | problem `SEED` | Seed for the Optuna study (and for training when `--seeds` is omitted). |

`--data-cache` and `--num-workers` change only speed and memory, not results.

- **`--data-cache auto`** estimates the memory of every split a run opens and
  caches when that fits in 25% of the RAM available at start-up. Caching happens
  after resampling, normalization, and model adaptation; the HDF5 reader closes
  before the cached split is used. With caching off, samples are computed on
  demand. Each run prints the decision and records it
  under `provenance.data_loading` in its manifest.
- **`--num-workers`**: cached data is fastest with `0`, because each worker
  fills its own cache and batches must be copied between processes. Workers
  help only with `--data-cache off` on data too large to cache. Keep them at or
  below the CPUs Ray reserves per trial.

All models also accept the following budget and resource options:

| Option | Purpose |
| --- | --- |
| `--data-dir PATH` | Override the dataset directory. |
| `--epochs N` | Override final-training epochs; otherwise twice `--tune-epochs`. |
| `--tune-epochs N` | Set epochs per tuning trial. |
| `--samples N` | Set the number of hyperparameter trials. |
| `--max-cases N` | Select the first N physical cases per split before resampling or adaptation; rollout models retain all windows from those cases. |
| `--cpus-per-trial N` | CPUs reserved per tuning trial (default: 1). |
| `--gpus-per-trial N` | GPUs per trial (default: 1 for CUDA, otherwise 0); fractions allow sharing. |
| `--concurrent-trials N` | Maximum concurrent tuning trials (default: 1), subject to available resources. |
| `--time-budget SECONDS` | Stop tuning after a wall-time budget (default: no limit). |

Ray detects visible GPUs independently of the requested trial concurrency.
On one GPU, whole-GPU trials queue; use `--gpus-per-trial 0.5` to allow two
trials to share it. Concurrent trials can change Optuna's proposal order even
with a fixed seed, and time budgets make completed trial counts machine-dependent.
Automatic cache sizing accounts for both loader workers and concurrent trials.

Models configure two validation metrics separately: `tune_metric` selects
hyperparameters across trials, while the trainer's `checkpoint_metric` selects
the saved epoch within a run. Test-set metrics are used only for final evaluation.

At least one of tuning or training must remain enabled. When training with
`--no-tune --train-config best`, use the same `--run-id` and `--runs-root` as a
completed tuning run so the workflow can read its saved best configuration;
pass another run's directory to `--train-config` to reuse its hyperparameters
under a new `--run-id`. `--train-config recent` does the same with the newest
completed run of the same problem and model that ran a tuning study (a
non-empty `tuning_trials.csv`, not a `--max-cases` smoke run); runs trained
from a saved configuration are never chosen.

For example:

```bash
# Tune and train.
uv run python -m experiments.pfr.deeponet --run-id pfr_direct_01

# Tune only, then train that run in a later invocation.
uv run python -m experiments.pfr.deeponet --run-id pfr_direct_02 --no-train
uv run python -m experiments.pfr.deeponet --run-id pfr_direct_02 --no-tune

# Small FNO smoke run.
uv run python -m experiments.pipe_flow_transient.field_fno \
  --device cpu --max-cases 8 --samples 1 --tune-epochs 1 --epochs 1 \
  --plot-cases 1
```

### Multi-seed runs

Without `--seeds` a run directory holds one trained model (the "flat"
layout). With `--seeds`, tuning artifacts stay in the run directory and each
seed is trained from the same best configuration into a complete child run at
`<run>/seeds/<seed>/`:

```
artifacts/runs/<problem>/<model>/<run-id>/
  manifest.json          seeds: [42, 43, 44], tuning_seed, status
  best_config.json       tuning_trials.csv   ray_results/
  seeds/42/              manifest.json history.csv metrics.csv checkpoint.pt reconstructions.npz
  seeds/43/  seeds/44/
```

A run's *members* are the root directory when it holds `metrics.csv` (every
flat run) plus every completed `seeds/*` child, so a completed flat run can be
extended with more seeds under the same `--run-id`, and completed children are
skipped when a run is resumed. Plotters and the paper tables average over
members at read time; nothing aggregated is stored.

Once a run has completed members, extending it requires the saved configuration's
hyperparameter keys and values, except for `seed` and `epochs`. Added or removed
keys are rejected before artifacts change, since omission can select a different
trainer default. This also applies to a flat root after an interrupted extension.
Use `--no-tune --train-config best` to reuse the saved configuration (including
trainer defaults stored by flat runs), or choose a new `--run-id` for a different
configuration. A partial JSON override is not sufficient when it omits saved keys.

```bash
# Tune once, then train seeds 42-44 into the same run.
uv run python -m experiments.cstr.deeponet --run-id cstr_do_01 --seeds 42 43 44

# Add two more seeds to that run later.
uv run python -m experiments.cstr.deeponet --run-id cstr_do_01 --no-tune --seeds 45 46

# Train five seeds from whichever run of this model was tuned most recently.
uv run python -m experiments.cstr.deeponet --no-tune --train-config recent --seeds 1 2 3 4 5

# Reuse a specific completed run's hyperparameters under a new run id.
uv run python -m experiments.cstr.deeponet --run-id cstr_do_02 --no-tune \
  --train-config artifacts/runs/cstr_non_isothermal/deeponet/cstr_do_01 \
  --seeds 1 2 3 4 5

# Plot the aggregate (mean ± std bands) or one seed.
uv run python -m experiments.cstr.plot --run artifacts/runs/cstr_non_isothermal/deeponet/cstr_do_02
uv run python -m experiments.cstr.plot --run artifacts/runs/cstr_non_isothermal/deeponet/cstr_do_02/seeds/3
```

For a multi-seed run, `training_validation_loss.png` and the comparison
`validation_history.png` show the mean curve with a ±1 standard-deviation
band over the epochs all seeds reached. Reconstruction plots are written per
seed under `<plots>/<model>/<run-id>/seeds/<seed>/`, with the first member's
copies kept at the usual top-level paths. `paper/export_model_tables.py`
reports the test error as mean ± std with a `Seeds` column.

## `experiments.cstr`

Generate the isothermal and non-isothermal CSTR splits. This generates 100
cases for each simulator and overwrites existing splits:

```bash
uv run python -m experiments.cstr.generate_dataset
```

Tune and train the direct DeepONet for non-isothermal CSTR temperature,
pressure, and composition trajectories:

```bash
uv run python -m experiments.cstr.deeponet
```

Tune and train the NeuralOperator FNO on the same log-time grid,
initial state, and full output state:

```bash
uv run python -m experiments.cstr.fno
```
Use `--no-train` and `--no-tune`
with the same `--run-id` to split the two stages across invocations.

Fit the training-only POD basis, then tune and train POD-DeepONet:

```bash
uv run python -m experiments.cstr.pod_deeponet
```

Compare saved direct DeepONet, POD-DeepONet, and FNO runs:

```bash
uv run python -m experiments.cstr.plot \
  --run artifacts/runs/cstr_non_isothermal/deeponet/<run-id> \
  --run artifacts/runs/cstr_non_isothermal/pod_deeponet/<run-id> \
  --run artifacts/runs/cstr_non_isothermal/fno/<run-id> \
  --cases 2
```

This comparison uses saved artifacts and mean per-case validation errors;
the original training archive is not required. Raw CO histories are a separate
opt-in diagnostic:

```bash
uv run python -m experiments.cstr.plot --co-histories \
  --dataset datasets/cstr/cstr_non_isothermal_train.h5 \
  --co-output artifacts/plots/cstr_non_isothermal/diagnostics/train_set_CO.png
```

The diagnostic may also be combined with `--run`. Text rendering uses
Matplotlib by default; add `--use-tex` only when an external LaTeX installation
is available.

`common.py` is support code for dataset loading, normalization, experiment
metadata, tuning resources, and the shared CLI; it is not an entry point.

## `experiments.pfr`

Generate the PFR datasets. The script generates 1,000 Lagrangian cases, 300
chain-of-reactors cases, and 300 non-isothermal chain cases, overwriting the
corresponding splits:

```bash
uv run python -m experiments.pfr.generate_dataset
```

Tune and train the direct DeepONet, POD-DeepONet, or supervised FNO on the
chain-of-reactors dataset:

```bash
uv run python -m experiments.pfr.deeponet
uv run python -m experiments.pfr.pod_deeponet
uv run python -m experiments.pfr.fno
```

All three predict temperature, pressure, composition, and velocity along `z`.
Compare their saved runs with:

```bash
uv run python -m experiments.pfr.plot \
  --run artifacts/runs/pfr_chain/deeponet/<run-id> \
  --run artifacts/runs/pfr_chain/pod_deeponet/<run-id> \
  --run artifacts/runs/pfr_chain/fno/<run-id> \
  --cases 2
```

`common.py` contains the shared PFR data and experiment configuration.

## `experiments.packed_bed_1d`

Generate 1,000 one-dimensional ammonia packed-bed/membrane cases, overwriting
existing splits:

```bash
uv run python -m experiments.packed_bed_1d.generate_dataset
```

Tune and train the direct DeepONet, POD-compressed DeepONet, or supervised FNO:

```bash
uv run python -m experiments.packed_bed_1d.deeponet
uv run python -m experiments.packed_bed_1d.pod_deeponet
uv run python -m experiments.packed_bed_1d.fno
```

Compare saved runs:

```bash
uv run python -m experiments.packed_bed_1d.plot \
  --run artifacts/runs/packed_bed_1d/deeponet/<run-id> \
  --run artifacts/runs/packed_bed_1d/pod_deeponet/<run-id> \
  --run artifacts/runs/packed_bed_1d/fno/<run-id> \
  --cases 2
```

`common.py` contains the shared packed-bed data and experiment configuration.
The FNO resamples every profile to 128 fixed physical positions from `0` to
`0.05 m`. The DeepONet adapters instead resample to 128 relative positions
through each case's recorded endpoint, which may extend slightly beyond
`0.05 m` because the solver overshoots the nominal bed length.

## `experiments.pipe_flow`

Generate 10,000 steady Hagen--Poiseuille pipe-flow cases, overwriting existing
splits:

```bash
uv run python -m experiments.pipe_flow.generate_dataset
```

Tune and train the standard direct or POD DeepONet:

```bash
uv run python -m experiments.pipe_flow.deeponet
uv run python -m experiments.pipe_flow.pod_deeponet
```

Run the PhysicsNeMo DeepONet comparison:

```bash
# Tune a data-only baseline and then its physics-informed counterpart.
uv run python -m experiments.pipe_flow.physics_deeponet --variant both

# Run only one variant.
uv run python -m experiments.pipe_flow.physics_deeponet --variant data
uv run python -m experiments.pipe_flow.physics_deeponet --variant physics
```

Its additional options are:

| Option | Default | Purpose |
| --- | --- | --- |
| `--variant {both,data,physics}` | `both` | Select the data-only baseline, physics-informed model, or sequential comparison. |

The search space, seed, and physics-weight range are module constants in the
script, as in `fno.py`. Both variants search the same architecture and
optimizer space; the physics variant additionally tunes the physics-loss weight.

Plot one or more canonical physics/operator runs:

```bash
uv run python -m experiments.pipe_flow.plot \
  --run artifacts/runs/pipe_flow/physics_deeponet_data/<run-id> \
  --run artifacts/runs/pipe_flow/physics_deeponet_physics/<run-id> \
  --cases 3
```

Or compare the standard direct/POD pair:

```bash
uv run python -m experiments.pipe_flow.plot \
  --run artifacts/runs/pipe_flow/deeponet/<run-id> \
  --run artifacts/runs/pipe_flow/pod_deeponet/<run-id> \
  --cases 3
```

`common.py` provides the standard data contract; `physics_data.py` provides
the in-memory data contract shared by the physics models and steady FNO.

## `experiments.pipe_flow_transient`

Generate 10,000 transient Hagen--Poiseuille cases on time/radius grids,
overwriting existing splits:

```bash
uv run python -m experiments.pipe_flow_transient.generate_dataset
```

Tune and train the data-only NeuralOperator FNO:

```bash
uv run python -m experiments.pipe_flow_transient.field_fno
```

Tune and train the PhysicsNeMo FNO with data, PDE-residual, and constraint losses:

```bash
uv run python -m experiments.pipe_flow_transient.field_nemo_fno
```

Both models predict the velocity field over time and radius and accept all common model options listed above.

Field and rollout models retain pipe length as an input so custom datasets can
vary it. Checkpoints trained on this branch while length was omitted require
retraining with the restored input dimensions.

Tune and train data-only models that predict one radial profile at a time
(DeepXDE DeepONet and POD-DeepONet, and a 1D neuraloperator FNO over the radial grid):

```bash
uv run python -m experiments.pipe_flow_transient.rollout_deeponet
uv run python -m experiments.pipe_flow_transient.rollout_pod_deeponet
uv run python -m experiments.pipe_flow_transient.rollout_fno
```

The POD basis is fitted on training next-step profiles. All three runs report
teacher-forced one-step and recursive rollout metrics and can be compared with
the existing PhysicsNeMo rollout DeepONet using `plot.py` and repeated `--run`.

Compare any number of saved runs by repeating `--run`:

```bash
uv run python -m experiments.pipe_flow_transient.plot \
  --run artifacts/runs/pipe_flow_transient/transient_fno/<run-id> \
  --run artifacts/runs/pipe_flow_transient/transient_nemo_fno_data/<run-id> \
  --run artifacts/runs/pipe_flow_transient/transient_nemo_fno_physics/<run-id> \
  --cases 2
```

`common.py` owns the shared FNO channels, normalization, PDE provenance, and
dataset adapters.

## `experiments.pfr_heat`

Generate 1,000 coupled three-species PFR/cylindrical-wall cases, overwriting
existing splits:

```bash
uv run python -m experiments.pfr_heat.generate_dataset
```

Tune and train the coupled PhysicsNeMo model:

```bash
uv run python -m experiments.pfr_heat.fno
```

The model uses a 1-D FNO for species flows and gas temperature, then feeds the
predicted wall-side gas temperature into a 2-D cylindrical-wall FNO. Its
defaults are 10 trials, 50 tuning epochs, and 100 final epochs. It accepts all
common model options.

Tune and train the coupled reactor-DeepONet/wall-FNO model:

```bash
uv run python -m experiments.pfr_heat.deeponet_fno
```

This variant uses PhysicsNeMo MLPs for a four-output DeepONet over the axial
reactor coordinate and feeds its predicted gas temperature into the same
PhysicsNeMo wall FNO. Both components train end to end with the data, reactor,
wall, and boundary losses.

Tune and train the coupled reactor-POD-DeepONet/wall-FNO model:

```bash
uv run python -m experiments.pfr_heat.pod_deeponet_fno
```

This variant replaces the learned trunk with a fixed POD basis fitted once on
the normalized training reactor fields (`F_A`, `F_B`, `F_C`, `T_gas` over z,
joint basis, 99.9% variance). A PhysicsNeMo MLP branch predicts the POD
coefficients, and the decoded gas temperature feeds the same wall FNO. The
basis is stored in the checkpoint. Losses and variants match `deeponet_fno.py`.

Plot one or more saved runs:

```bash
uv run python -m experiments.pfr_heat.plot \
  --run artifacts/runs/pfr_heat/fno_physics/<run-id> \
  --run artifacts/runs/pfr_heat/deeponet_fno_physics/<run-id> \
  --run artifacts/runs/pfr_heat/pod_deeponet_fno_physics/<run-id> \
  --cases 2
```

`common.py` validates the coupled grid and PDE metadata and supplies adapters,
normalizers, and experiment configuration.

## `experiments.q2d`

Generate 80 canonical quasi-two-dimensional catalytic membrane reactor cases,
matched resolution-sweep test cases, and paired tolerance-sweep test cases:

```bash
uv run python -m experiments.q2d.generate_dataset
```

This invokes the configured external/Docker solver and overwrites all three
dataset suites. The six resolution meshes combine axial sizes 14, 16, 18
with radial sizes 6, 8. Select an individual suite explicitly when needed:

```bash
uv run python -m experiments.q2d.generate_dataset --suite base --n-cases 80
uv run python -m experiments.q2d.generate_dataset --suite resolution
uv run python -m experiments.q2d.generate_dataset --suite tolerance
```

`--n-cases` controls the canonical case count for `--suite all` (the default)
and `--suite base`; the resolution and tolerance suites retain their own
configured sample counts.

Tune, train, and benchmark the axial/radial NeuralOperator FNO:

```bash
uv run python -m experiments.q2d.fno
```

It accepts the common model options and one additional Boolean option:

| Option | Default | Purpose |
| --- | --- | --- |
| `--benchmark`, `--no-benchmark` | benchmark | Enable or skip mesh-sweep timing, cost, break-even, and super-resolution artifacts. |

For example, train without the post-training benchmark:

```bash
uv run python -m experiments.q2d.fno --no-benchmark
```

Tune and train fixed-mesh direct and POD-DeepONets on the same Q2D channels:

```bash
uv run python -m experiments.q2d.deeponet
uv run python -m experiments.q2d.pod_deeponet
```

Both use `T0` and `SCCM` to predict methane, hydrogen, and surface carbon fields.
They accept the common run, tuning, and training options, including `--data-dir`,
`--epochs`, `--tune-epochs`, `--samples`, `--max-cases`, and `--plot-cases`.
They require the same geometry and coordinate grid across selected cases and do
not expose `--benchmark`. POD is fitted only on selected training cases, requires
at least two cases, and retains 99.9% of normalized output variance.

Train directly from a JSON configuration, or reuse a run's saved best configuration:

```bash
uv run python -m experiments.q2d.deeponet --no-tune --train-config config.json --epochs 100
uv run python -m experiments.q2d.pod_deeponet --run-id q2d_pod_01 --no-train
uv run python -m experiments.q2d.pod_deeponet --run-id q2d_pod_01 --no-tune
```

The JSON configuration uses `width`, `latent_width`, `branch_hidden_layers`,
`trunk_hidden_layers`, `activation`, `learning_rate`, `weight_decay`, and
`batch_size`. For POD, the fitted basis determines `latent_width` and disables the
learned trunk. Epochs and seed follow the Q2D CLI and shared defaults.

Compare their saved fields and metrics with another Q2D model:

```bash
uv run python -m experiments.q2d.plot \
  --run artifacts/runs/q2d_cmr/deeponet/<run-id> \
  --run artifacts/runs/q2d_cmr/pod_deeponet/<run-id> \
  --run artifacts/runs/q2d_cmr/fno/<run-id>
```

Plot a saved run and, when present, its benchmark artifacts:

```bash
uv run python -m experiments.q2d.plot \
  --run artifacts/runs/q2d_cmr/fno/<run-id> \
  --cases 1
```

Validate the bundled tutorial/reference cases and create field plots:

```bash
uv run python -m experiments.q2d.validate_solver
```

Run Docker-backed radial-grid validation instead:

```bash
uv run python -m experiments.q2d.validate_solver \
  --radial-grid --lumen-points 4
```

`--lumen-points` defaults to `3` and is used only with `--radial-grid`.
`common.py` supplies Q2D channels, geometry handling, normalization, mesh-file
discovery, and experiment configuration. `diagnostics/fields.py` inspects fields,
and `TODO_fno.md` contains development notes.

Compare completed Q2D FNO, TFNO, and UNO runs with:

```bash
uv run python -m experiments.q2d.plot \
  --run artifacts/runs/q2d_cmr/fno/<fno-run-id> \
  --run artifacts/runs/q2d_cmr/tfno/<tfno-run-id> \
  --run artifacts/runs/q2d_cmr/uno/<uno-run-id>
```

The TFNO and UNO entry points save training, evaluation, and checkpoint artifacts.
Mesh benchmarks, superresolution artifacts, and cost models are produced by the FNO
entry point only. The Q2D plotter's `--tolerance-comparison` option supports FNO runs only.


## `experiments.diagnostics`

Smoke-test one processed batch and target-reconstruction round trip for the
configured reactor datasets, then write `experiments/src/experiments/diagnostics/processing.png`:

```bash
uv run python -m experiments.diagnostics.processing
```

This script has no command-line options and does not train a model.

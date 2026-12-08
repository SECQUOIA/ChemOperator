# Model usage

Run commands from the repository root. `uv sync` installs the library and the
editable `experiments` workspace package; `uv run` selects that environment.

```bash
uv sync
uv run python -m experiments.pfr.deeponet --help
```

For library APIs and model architecture details, see the [README](README.md).

## Generate, train, plot

Each problem uses the same command pattern. Replace `<problem>` and `<model>`
with entries from the table below:

```bash
uv run python -m experiments.<problem>.generate_dataset
uv run python -m experiments.<problem>.<model> [options]
uv run python -m experiments.<problem>.plot --recent
```

Dataset generators overwrite their existing splits. Check the linked generator
for its case count and parameter ranges before running it.

| Problem / generator | Model entry points | Run problem ID |
| --- | --- | --- |
| [cstr](experiments/src/experiments/cstr/generate_dataset.py) | `deeponet`, `pod_deeponet`, `fno` | `cstr_non_isothermal` |
| [pfr](experiments/src/experiments/pfr/generate_dataset.py) | `deeponet`, `pod_deeponet`, `fno` | `pfr_chain` |
| [packed_bed_1d](experiments/src/experiments/packed_bed_1d/generate_dataset.py) | `deeponet`, `pod_deeponet`, `fno` | `packed_bed_1d` |
| [pipe_flow](experiments/src/experiments/pipe_flow/generate_dataset.py) | `deeponet`, `pod_deeponet`, `fno`, `physics_deeponet` | `pipe_flow` |
| [pipe_flow_transient](experiments/src/experiments/pipe_flow_transient/generate_dataset.py) | `field_fno`, `field_nemo_fno`, `rollout_deeponet`, `rollout_pod_deeponet`, `rollout_fno`, `rollout_nemo_deeponet` | `pipe_flow_transient` |
| [pfr_heat](experiments/src/experiments/pfr_heat/generate_dataset.py) | `fno`, `deeponet_fno`, `pod_deeponet_fno` | `pfr_heat` |
| [q2d](experiments/src/experiments/q2d/generate_dataset.py) | `fno`, `tfno`, `uno`, `deeponet`, `pod_deeponet` | `q2d_cmr` |

Defaults put data under `datasets/`, runs under
`artifacts/runs/<problem_id>/<model_id>/<run-id>/`, and plots under
`artifacts/plots/<problem_id>/`. Model IDs can differ from entry-point names;
use the run path printed by training. Set `EXPERIMENTS_PROJECT_ROOT` to an
existing directory to relocate the project data and artifacts, or use the
path options below. Ray temporary files live under the project root's `.ray/`.

## Model options

Tuning and final training are both enabled by default; at least one must remain
enabled. Models share these options. Model-specific search spaces and budget
defaults live in their modules and `common.py`.

| Option | Meaning / default |
| --- | --- |
| `--no-tune`, `--no-train` | Skip tuning or final training/evaluation. |
| `--data-dir PATH`, `--runs-root PATH` | Override dataset or run directory. |
| `--run-id ID` | Run name; defaults to a UTC timestamp. |
| `--device DEVICE` | `auto` (default), `cpu`, `cuda`, or another PyTorch device. |
| `--samples N`, `--tune-epochs N` | Number of tuning trials and epochs per trial. |
| `--epochs N` | Final-training epochs; defaults to twice `--tune-epochs`. |
| `--max-cases N` | First N physical cases per split, before adaptation; retain all rollout windows from those cases. |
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
uv run python -m experiments.pipe_flow_transient.field_fno \
  --device cpu --max-cases 8 --samples 1 --tune-epochs 1 --epochs 1 --plot-cases 1

# Tune now, train later using the same run ID and runs root.
uv run python -m experiments.pfr.deeponet --run-id pfr_01 --no-train
uv run python -m experiments.pfr.deeponet --run-id pfr_01 --no-tune
```

With `--no-tune`, `--train-config best` reads the current run's saved config.
Use a run directory or JSON path to train under a new ID. `recent` selects the
newest completed tuned run of the same problem/model, excluding `--max-cases`
smoke runs and runs trained only from saved configurations.

### Multiple seeds and resuming

```bash
uv run python -m experiments.cstr.deeponet --run-id cstr_01 --seeds 42 43 44
uv run python -m experiments.cstr.deeponet --run-id cstr_01 --no-tune --seeds 45 46
```

Tuning artifacts stay at the run root; each seed writes a complete run under
`seeds/<seed>/`. Completed children are skipped on resume. A completed flat run
can also be extended with seeds. Extensions must preserve all saved
hyperparameter keys and values except `seed` and `epochs`; use
`--no-tune --train-config best`, or a new run ID for a different configuration.

Plotters aggregate completed members as mean ± standard deviation and write
reconstructions per seed. Pass the parent run to plot the aggregate or a
`seeds/<seed>` path to plot one member.

### Exporting benchmark LaTeX tables

Export publication-ready `booktabs` summary, epoch, timing, break-even,
search-space, sampled-parameter, and configuration tables directly from
canonical run directories:

```bash
uv run python paper/export_model_tables.py \
  --runs-root artifacts/runs \
  --datasets-root datasets \
  --output-dir paper/tables
```

By default, primary tables require at least 2 completed seeds (`--min-seeds 2`)
and route single-seed exploratory runs to `model_configs_exploratory.tex`; pass
`--include-exploratory` (or `--min-seeds 1`) to include single-seed runs in
primary tables. Pass `--datasets-root` to populate `breakeven_evaluations.tex`
with reference per-case solve times and fallback test-split sizes from dataset
HDF5 metadata. Pass `--no-sampled-tables` or `--no-search-space` to omit the
dynamically introspected `data_generation/sampled/*.tex` or `search_space.tex`
tables. Every exported table includes an explicit `Task` column (separating
`rollout` and `operator_cartesian`, plus `data` and `physics` variants), reports
tuning epochs (`E_tune`) separately from executed final epochs (`E_train`), and
includes `preprocessing_seconds` (`T_prep`) in offline cost and break-even
tables.

## Plotting

Use repeated `--run` paths to compare compatible runs, or `--recent` to select
the latest completed run per model. These selectors are mutually exclusive.

```bash
uv run python -m experiments.pfr.plot \
  --run artifacts/runs/pfr_chain/deeponet/pfr_01 \
  --run artifacts/runs/pfr_chain/fno/fno_01 --cases 2

# Plot recent runs across all problems; extra options go to each plotter.
uv run bash experiments/src/experiments/plot_all.sh
```

`--runs-root` changes discovery, `--output-dir` changes the plot root, and
`--cases N` selects a positive number of reconstructions. Individual outputs
use `<model_id>/<run-id>/`; overlays use `comparisons/group_N/`. Matplotlib
renders text by default; `--use-tex` requires an external LaTeX installation.

## Problem-specific behavior

- **CSTR:** the generator currently writes only non-isothermal splits. Models
  use a shared log-time grid. Saved-run plots need no training archive; raw CO
  histories require it and are an optional standalone diagnostic:
  `uv run python -m experiments.cstr.plot --co-histories`. Override its input
  and output with `--dataset` and `--co-output`.
- **PFR:** the generator writes Lagrangian, chain, and non-isothermal chain
  datasets; the listed models train on the chain dataset.
- **Packed bed:** FNO uses fixed physical positions up to `0.05 m`; DeepONets
  use relative positions through each recorded endpoint. Grid resolution is
  defined in [common.py](experiments/src/experiments/packed_bed_1d/common.py).
- **Transient pipe flow:** field models predict a time/radius field; rollout
  models predict the next radial profile and report both one-step and recursive
  errors. Pipe length is an input; checkpoints trained without it require
  retraining for the restored input dimensions.
- **PFR heat:** reactor FNO, DeepONet, or POD-DeepONet predictions feed the wall
  FNO. The POD basis is fitted on training reactor fields only.

The following entry points accept `--variant {data,physics,both}` (default:
`both`): `pipe_flow.fno`, `pipe_flow.physics_deeponet`,
`pipe_flow_transient.field_nemo_fno`, `pipe_flow_transient.rollout_nemo_deeponet`,
and all three PFR-heat models. `physics` combines supervised data and physics
losses; `both` runs separate searches with `_data` and `_physics` model IDs.

### Q2D

New datasets require the external/Docker solver; see the
[solver setup](README.md#quasi-2d-packed-bed-solver). The generator defaults to
all three suites. `--n-cases` affects the base suite only (including within
`all`); resolution and tolerance suites have their own configured counts.

```bash
uv run python -m experiments.q2d.generate_dataset --suite base --n-cases 100
uv run python -m experiments.q2d.generate_dataset --suite resolution
uv run python -m experiments.q2d.generate_dataset --suite tolerance
uv run python -m experiments.q2d.fno --no-benchmark
```

Only FNO offers `--benchmark` / `--no-benchmark` (enabled by default), producing
mesh timing, cost, break-even, and superresolution artifacts after training.
TFNO, UNO, and DeepONets save training/evaluation artifacts without that stage.
The plotter's `--tolerance-comparison` also supports FNO runs only.

Q2D DeepONets predict methane, hydrogen, and surface carbon from `T0` and
`SCCM`; selected cases must share geometry and coordinates. POD requires at
least two training cases and retains 99.9% of normalized output variance.

```bash
# Bundled-reference validation, or Docker-backed radial-grid validation.
uv run python -m experiments.q2d.validate_solver
uv run python -m experiments.q2d.validate_solver --radial-grid --lumen-points 3
```

For a preprocessing diagnostic on configured reactor datasets, run
`uv run python -m experiments.diagnostics.processing`. It takes no options,
checks a processed batch and reconstruction round trip, and writes
`experiments/src/experiments/diagnostics/processing.png`.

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
| [pipe_flow](experiments/src/experiments/pipe_flow/generate_dataset.py) | `deeponet`, `pod_deeponet`, `fno`, `physics_deeponet` | `pipe_flow` |
| [pipe_flow_transient](experiments/src/experiments/pipe_flow_transient/generate_dataset.py) | `field_fno`, `field_physics_fno`, `field_physics_deeponet`, `field_physics_pod_deeponet`, `rollout_deeponet`, `rollout_pod_deeponet`, `rollout_fno`, `rollout_physics_deeponet`, `rollout_physics_pod_deeponet`, `rollout_physics_fno` | `pipe_flow_transient` |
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

## Problem-specific behavior

- **CSTR:** the generator currently writes only non-isothermal splits. Models
  use a shared log-time grid. Saved-run plots need no training archive; raw CO
  histories require it and are an optional standalone diagnostic:
  `uv run python experiments/src/experiments/cstr/plot.py --co-histories`.
  Override its input and output with `--dataset` and `--co-output`.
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
the six `pipe_flow_transient` `field_physics_*` and `rollout_physics_*` scripts,
and all three PFR-heat models. `physics` combines supervised data and physics
losses; `both` runs separate searches with `_data` and `_physics` model IDs.

The three `pipe_flow_transient` `rollout_physics_*` scripts also tune the
one-step `target`: `state` predicts the next profile and `delta` predicts the
normalized change from the current profile, which is added back during
rollouts. Trials are ranked on the next profile's error either way, and
`best_config.json` records the chosen target. The POD-DeepONet fits a basis
for each target before tuning.

### Q2D

New datasets require the external/Docker solver; see the
[solver setup](README.md#quasi-2d-packed-bed-solver). The generator defaults to
all three suites. `--n-cases` affects the base suite only (including within
`all`); resolution and tolerance suites have their own configured counts.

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

Q2D DeepONets predict methane, hydrogen, and surface carbon from `T0` and
`SCCM`; selected cases must share geometry and coordinates. POD requires at
least two training cases and retains 99.9% of normalized output variance.

```bash
# Bundled-reference validation, or Docker-backed radial-grid validation.
uv run python experiments/src/experiments/q2d/validate_solver.py
uv run python experiments/src/experiments/q2d/validate_solver.py --radial-grid --lumen-points 3
```

For a preprocessing diagnostic on configured reactor datasets, run
`uv run python experiments/src/experiments/diagnostics/processing.py`. It takes
no options, checks a processed batch and reconstruction round trip, and writes
`experiments/src/experiments/diagnostics/processing.png`.

## Timing boundaries and cost reconciliation

Canonical runs separate wall-clock durations into explicit manifest stages:

- `timings.preprocessing_seconds` (`T_prep`): one-time training-split normalizer
  fitting plus optional incremental POD basis construction (recorded once on
  multi-seed parents, with component breakdown in
  `provenance.preprocessing_timings`). Included in `offline_cost_seconds()` and
  Q2D break-even calculations (`T_data + T_prep + T_tune + T_final_train`).
- `timings.inference_seconds` (`T_inf`): synchronized pure model forward or
  recursive rollout forward execution (`evaluation_metadata.inference_scope` is
  `"model_forward"` or `"recursive_rollout_forward"`, or `"predict_wall"` when
  an external prediction callback omits forward-only instrumentation), using a
  fixed evaluation batch size (`evaluation_metadata.inference_batch_size`) so
  tuned training batch sizes do not confound latency comparisons. Custom
  prediction callbacks own their batch sizing and record `null` when it is not
  known to the evaluator. Recursive rollouts use the shared trajectory groups
  and record their sizes in `inference_batch_sizes`. These forward-only
  measurements are not comparable
  with legacy runs that included data loading, transfers, or metric computation;
  manuscript timing tables must use the planned common rerun.
- `timings.evaluation_seconds`: full held-out evaluation wall time including
  DataLoader I/O, host-device transfers, denormalization, streaming metrics, and
  optional physics-residual diagnostics.

### Controlled `pfr_heat` data vs. physics inference timing

`CoupledFNO`, `CoupledDeepONetFNO`, and `CoupledPODDeepONetFNO` execute the
same `forward()` graph for `data` and `physics` variants (physics loss weights
`lambda_*` are unused at inference). Controlled CPU and CUDA benchmarks with
identical inputs, batch size, device, dtype, `model.eval()`, and device
synchronization show comparable forward-only `T_inf` for `data` and `physics`
variants (0.91-1.07x on CPU and 0.57-0.84x on CUDA on the archived `best_config`
architectures), whereas bundling uncached lazy HDF5 reads (`preload=False`)
inside the legacy `DataLoader` timer adds roughly 3-4 ms/case on top of a
~1-2 ms/case forward pass. Because historical manifests did not record
`data_cache` flags directly, data-loading and caching differences (or host I/O
contention) are the primary mechanism supported by this benchmark to explain
the archived 3.4-4.1x gap; isolating synchronized forward execution eliminates
that confounder going forward.

### Reference solver timing (`T_ref` vs. `T_data / N_retained`)

`wall_time` retains its historical meaning: solver/analytical execution for
CSTR, PFR, packed-bed, PFR-heat, and pipe-flow generators, and end-to-end wrapper
time for Q2D solver runs. New records add `case_wall_time` / `case_wall_time_scope`
for end-to-end case duration and `solver_wall_time` / `solver_wall_time_scope`
for isolated solver/analytical execution. Q2D tutorial-reference records have no
new solver measurement. Existing datasets are not rewritten. Primary Q2D
break-even calculations match end-to-end
`case_wall_time_s` against end-to-end `data_generation_seconds` (`T_data`),
while emitting parallel `solver_only_*` metrics only when `solver_wall_time` is
present across all records (never falling back silently to end-to-end times).
Differences between historical `T_data / N_retained` and split-level `T_ref`
reflect end-to-end wrapper overhead (input preparation, subprocess launch, CSV
parsing), split composition, and mean-versus-median skew on stiff cases.

# Development

## Repository layout

The project uses a `src/` package layout. `uv sync` installs the working tree
and the unpublished `experiments` workspace member in editable form. Library
imports resolve to `src/chem_operator`; simulator and model examples resolve to
`experiments/src/experiments`. Keep the default development dependency group
enabled when running the examples.

```text
.
├── src/chem_operator/
│   ├── datasets.py              # Public dataset compatibility facade
│   ├── dataset_processing.py    # Public preprocessing compatibility facade
│   ├── normalization.py         # Public normalization compatibility facade
│   ├── models.py                # Public model compatibility facade
│   ├── experiments.py           # Public experiment workflow facade
│   ├── plotting.py              # Public plotting facade
│   ├── _datasets/               # Dataset records, generation, and HDF5 reader
│   ├── _dataset_processing/     # Packing and reversible target transforms
│   ├── _normalization/          # Tensor normalizer implementations
│   ├── _models/                 # Adapters, POD, and training implementations
│   ├── _experiments/            # Tuning, training, seeds, metrics, and run artifacts
│   ├── _plotting/               # Plot functions, run loading, and styles
│   ├── sampling.py              # Parameter specifications
│   └── external/example_data/   # Packaged Cantera mechanisms
├── tests/                       # Library unit and integration tests
├── experiments/                 # Unpublished uv workspace member
│   ├── src/experiments/          # Simulators, dataset/model/plot entry points
│   └── tests/                    # Experiment tests, run in a separate session
├── datasets/                    # Local generated datasets
├── artifacts/                   # Benchmark artifacts
└── Quasi-2D-packbed-experiement/ # External Q2D solver integration
```

## Tests

Run the library and experiment suites in separate sessions. The library suite
blocks imports of `experiments` to enforce its dependency boundary; root pytest
discovery selects only `tests/`.

```bash
uv run pytest -v
uv run pytest --cov=chem_operator
uv run --extra sundials pytest -c experiments/pyproject.toml experiments/tests -v
```

The complete experiment suite includes the packed-bed tutorial and requires
the SUNDIALS native libraries and `sundials` extra described under
[Linux](README.md#linux).

Run one module or one test:

```bash
uv run pytest -c experiments/pyproject.toml experiments/tests/test_pipe_flow.py -v
uv run pytest tests/test_fno_adapter.py::test_normalizer_broadcasts_on_a_different_resolution -v
```

Tests cover the analytical solutions, HDF5 round trips, Cantera tutorial
comparisons, non-isothermal reactor behavior, PhysicsNeMo residuals, FNO
normalization across resolutions, and a CPU FNO training smoke test.

Small test runs:
```
 uv run python experiments/src/experiments/<problem>/<script>.py \
   --data-dir datasets/<problem> \
   --max-cases 4 --tune-epochs 1 --samples 1 --epochs 1 \
   --runs-root <scratchpad>/runs
```

## Static analysis

```bash
uv run pylint src/chem_operator tests
```

## Class diagrams

Generate package class diagrams (requires the Graphviz executable in addition
to the Python package):

```bash
uv run pyreverse -o png -p ChemOperator src/chem_operator
```

## Python style

- Group imports into standard library, third-party packages, `chem_operator`, and `experiments`. Use public imports such as `chem_operator.datasets` in examples and experiment scripts.
- Put each argument on its own line once a call spans multiple lines. Use a trailing comma so individual entries are easy to edit.
- Use descriptive names where data changes form, such as `normalized_prediction` and `prediction_physical`. Keep established field names such as `T`, `P`, and `X` when they match the dataset and equations.
- Document tensor axis order and units at the point where a function packs, reshapes, or rescales a field. For example, describe a tensor as `(batch, channels, axial_points)` and specify whether its temperatures are in kelvin or normalized.
- Run `uvx ruff check .` often. Do not run `uvx ruff check --fix`. Use it only intentionally with the `select` flag, and check what it changes before doing it.


## Experiment scripts

- Keep `main()` easy to scan. Keep problem-wide settings in the problem’s `common.py` and model-specific settings in the model script.
- Prefer named functions for callbacks in user-facing scripts. Use names that describe the action, such as `open_split` or `make_trainer`, and keep signatures simple.
- Use keyword-only separator `*` in function arguments only where needed in experiments. Use is not preferred.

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

## Commands in documentation

- Prefer repo-relative `.py` paths in the docs where direct execution has been verified. Keep `python -m` for commands that require package context.

## Roadmap

- FNO physics-informed loss and superresolution comparisons remain active
  research areas.
- Accuracy-constrained break-even analysis still needs matched tutorial cases
  solved at multiple resolutions.

CMR-specific work is tracked in
[`experiments/src/experiments/cmr/TODO_fno.md`](experiments/src/experiments/cmr/TODO_fno.md).

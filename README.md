<div align="center">

<h1 align="center">ChemOperator</h1>

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Data](https://img.shields.io/badge/data-Hugging%20Face-yellow)](https://huggingface.co/datasets/SECQUOIA/ChemOperator)

<img src="assets/banner.svg" width="100%" alt="Example problems: CSTR, PFR, packed bed, membrane reactor, PFR with conducting wall, steady pipe flow, and transient pipe flow, plus a slot for your own simulator">

</div>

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
- Only to generate `packed_bed_1d` data: the SUNDIALS native libraries
- Only to generate CMR data: [Docker](https://docs.docker.com/engine/install/)

### Linux

Install [uv](https://docs.astral.sh/uv/), clone the repository, and install the
locked environment:
```bash
sudo apt update
sudo apt install -y git curl
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env"
git clone https://github.com/SECQUOIA/ChemOperator.git
cd ChemOperator
uv sync
```

To generate `packed_bed_1d` data, also install its native dependencies and the
optional Python extra. A later plain `uv sync` removes the extra, so keep passing
`--extra sundials`:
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

### Docker (CMR data generation only)

The quasi-2D solver behind the `cmr` datasets runs in a Docker container. Skip
this step unless you run `cmr/generate_dataset.py` or
`cmr/validate_solver.py --radial-grid`; training and plotting on existing CMR
datasets don't use it.

[Install Docker](https://docs.docker.com/engine/install/) and make sure your user
can run `docker` [without `sudo`](https://docs.docker.com/engine/install/linux-postinstall/).
Then build the image (about 3 GB) from the repository root, keeping the tag, which
the scripts expect:

```bash
docker build \
  -f Quasi-2D-packbed-experiement/docker/quasi2d-packbed/Dockerfile \
  -t chem-operator-q2d \
  Quasi-2D-packbed-experiement
```

See [CMR usage](USAGE.md#cmr) for generating datasets and running the solver from
Python. The solver is maintained separately and vendored under
[`Quasi-2D-packbed-experiement/`](Quasi-2D-packbed-experiement); its
[README](Quasi-2D-packbed-experiement/external/Quasi-2D-packbed/README.md) has
compilation, citation, and license information.

### Check the installation

Run commands inside the environment with `uv run`:

```bash
uv run python -c "import chem_operator; print(chem_operator.__file__)"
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

[Using the library](USAGE.md#using-the-library) covers each stage: parameter
sampling, the record and HDF5 formats, dataset windowing, preprocessing, model
adapters, and writing your own simulator.

## Included experiments

The `experiments` package contains research simulators and model entry points for
`cstr`, `pfr`, `packed_bed_1d`, `pipe_flow`, `pipe_flow_transient`, `pfr_heat`, and
`cmr`. From the repository root, generate a dataset, tune and train a model, then
plot the run:

```bash
uv run python experiments/src/experiments/pfr/generate_dataset.py
uv run python experiments/src/experiments/pfr/deeponet.py
uv run python experiments/src/experiments/pfr/plot.py --recent
```

> [!WARNING]
> Dataset generators overwrite their existing splits. Tuning can be long-running
> and uses a GPU when one is available.

See [Usage](USAGE.md) for every problem and model, the command-line options,
physics variants, run artifacts, and plotting.

## Development

Tests, static analysis, the repository layout, code style, and the experiment
script structure are in [DEVELOPMENT.md](DEVELOPMENT.md).

## Current limitations

- The HDF5 schema is versioned as `v0` and has no migration layer.
- Generated datasets, checkpoints, plots, and benchmark artifacts can be large.

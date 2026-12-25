"""Generate transient Hagen--Poiseuille pipe-flow datasets."""

from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.sampling import Constant, Uniform
from experiments.paths import example_paths
from experiments.pipe_flow_transient.dataset_generator import (
    TransientHagenPoiseuillePipeFlowSim,
)

pipe_flow_transient_simulator = TransientHagenPoiseuillePipeFlowSim(
    parameter_space={
        "radius": Uniform(0.5e-3, 1.5e-3),
        "dynamic_viscosity": Uniform(0.8e-3, 1.2e-3),
        "pressure_drop": Uniform(10.0, 100.0),
        "length": Constant(1.0),
        "density": Constant(1000.0),
        "n_time_points": Constant(64),
        "n_radial_points": Constant(64),
        "max_fourier_number": Constant(2.0),
        "series_terms": Constant(16),
    },
)

def generate_dataset(n_cases: int = 500) -> None:
    """Generate and overwrite all dataset splits."""
    paths = example_paths(__file__)
    dataset_path = paths.datasets / "pipe_flow_transient"

    dataset_generator = SimulationDatasetGenerator(
        pipe_flow_transient_simulator, dataset_path
    )
    record_splits = dataset_generator.generate_splits(n_cases=n_cases)
    dataset_generator.save_splits(record_splits, overwrite=True)


if __name__ == "__main__":
    generate_dataset()

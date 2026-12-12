from chem_operator.datasets import SimulationDatasetGenerator
from chem_operator.sampling import Constant, Uniform
from experiments.packed_bed_1d.dataset_generator import PackedBed1DSim
from experiments.paths import example_paths

# This is run when imported so this can be accessed for simulations during testing
packed_bed_simulator = PackedBed1DSim(
    parameter_space={
        # sampled inlet and wall parameters, centered near the tutorial case
        "T0": Uniform(623.15, 723.15),
        "P0": Uniform(4e5, 6e5),
        "inlet_velocity": Uniform(5e-4, 3e-3),
        "inlet_nh3_mole_fraction": Uniform(0.975, 0.995),
        # constants from the tutorial
        "wall_temperature": Constant(723.0),
        "diluent_species": Constant("AR"),
        "length": Constant(5e-2),
        "radius": Constant(5e-3),
        "porosity": Constant(0.5),
        "tortuosity": Constant(2.0),
        "particle_diameter": Constant(3.37e-4),
        "specific_surface_area": Constant(3.5e6),
        "heat_transfer_coefficient": Constant(1e2),
        "solve_energy": Constant(True),
        # Active H2-permeable membrane. sweep_pressure=1e5 Pa is the H2 partial
        # pressure on the sweep side. The NH3/Ar feed has no H2, so H2 permeates
        # in only near the inlet (first ~1-9 mm of the 50 mm bed). Once NH3
        # decomposition raises the bed's H2 partial pressure above 1e5 Pa, H2
        # permeates out. At low inlet velocity the outflow stops partway down
        # the bed, when the H2 partial pressure falls back to 1e5 Pa. Set
        # membrane_present=Constant(False) for a closed non-membrane packed bed.
        "membrane_present": Constant(True),
        "membrane_permeability": Constant(1e-15),
        "membrane_thickness": Constant(3e-6),
        "membrane_species": Constant("H2"),
        "sweep_pressure": Constant(1e5),
        # solver controls
        "first_step_size": Constant(1e-15),
        "atol": Constant(1e-14),
        "rtol": Constant(1e-6),
        "max_steps": Constant(8000),
    }
)

if __name__ == "__main__":
    paths = example_paths(__file__)
    dataset_path = paths.datasets / "packed_bed_1D"

    packed_bed_dataset_generator = SimulationDatasetGenerator(
        packed_bed_simulator, dataset_path
    )
    records_splits = packed_bed_dataset_generator.generate_splits(
        n_cases=1000,
    )
    packed_bed_dataset_generator.save_splits(records_splits, overwrite=True)

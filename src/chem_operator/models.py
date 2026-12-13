"""Public compatibility facade for model adapters and training utilities."""

from chem_operator._experiments.trainers import (
                                            DeepONetTrainer,
                                            LossTerm,
                                            OperatorTrainer,
)
from chem_operator._models.adapters import AutoencoderAdapter, NeuralOperatorAdapter
from chem_operator._models.arrays import (
                                            FNOChannel,
                                            ModelDataAdapter,
                                            OperatorArrays,
                                            ReferenceSample,
)
from chem_operator._models.deeponet import (
                                            RELATIVE_L2_EPS,
                                            CheckpointCallback,
                                            CoordinateScaler,
                                            DeepONetTrainingConfig,
                                            DeepONetTrainingHistory,
                                            deeponet_parameter_counts,
                                            make_deeponet_dataloader,
                                            relative_l2_loss,
)
from chem_operator._models.deeponet import _network as make_deepxde_deeponet
from chem_operator._models.deeponet import _PODOnlyDeepONet as DeepXDEPODDeepONet
from chem_operator._models.deepxde import DeepONetAdapter, DeepXDEAdapter
from chem_operator._models.fno import FNOAdapter
from chem_operator._models.physicsnemo_deeponet import (
                                            PhysicsNeMoDeepONet,
                                            PhysicsNeMoPODDeepONet,
)
from chem_operator._models.pod import (
                                            PODTransform,
                                            fit_incremental_pod,
                                            fit_incremental_pod_dataset,
)
from chem_operator._models.statistics import (
                                            fit_fno_zscore_normalizer,
                                            fit_zscore_normalizer,
)
from chem_operator._models.training import (
                                            train_deeponet_lazy,
                                            tune_deeponet_hyperparameters,
)

__all__ = [
                                            "RELATIVE_L2_EPS",
                                            "AutoencoderAdapter",
                                            "CheckpointCallback",
                                            "CoordinateScaler",
                                            "DeepONetAdapter",
                                            "DeepONetTrainer",
                                            "DeepONetTrainingConfig",
                                            "DeepONetTrainingHistory",
                                            "DeepXDEAdapter",
                                            "DeepXDEPODDeepONet",
                                            "FNOAdapter",
                                            "FNOChannel",
                                            "LossTerm",
                                            "ModelDataAdapter",
                                            "NeuralOperatorAdapter",
                                            "OperatorArrays",
                                            "OperatorTrainer",
                                            "PODTransform",
                                            "PhysicsNeMoDeepONet",
                                            "PhysicsNeMoPODDeepONet",
                                            "ReferenceSample",
                                            "deeponet_parameter_counts",
                                            "fit_fno_zscore_normalizer",
                                            "fit_incremental_pod",
                                            "fit_incremental_pod_dataset",
                                            "fit_zscore_normalizer",
                                            "make_deeponet_dataloader",
                                            "make_deepxde_deeponet",
                                            "relative_l2_loss",
                                            "train_deeponet_lazy",
                                            "tune_deeponet_hyperparameters",
]

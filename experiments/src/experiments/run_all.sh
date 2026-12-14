#!/bin/bash

# Passing --device cuda explicitly will warn if no GPU avaliable.

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)

# tune and train all
set -- --tune --train --seeds 1 2 3 4 5 "$@"

# train all
# set -- --no-tune --train --seeds 1 2 3 4 5 --train-config recent "$@"

# python "$SCRIPT_DIR/cstr/deeponet.py" --data-cache off "$@"
# python "$SCRIPT_DIR/cstr/pod_deeponet.py" --data-cache off "$@"
# python "$SCRIPT_DIR/cstr/fno.py" --data-cache off "$@"

# needs to be reran. last run hit time budget
# python "$SCRIPT_DIR/cstr/deeponet.py" --data-cache on "$@"
python "$SCRIPT_DIR/cstr/pod_deeponet.py" --data-cache on "$@"
python "$SCRIPT_DIR/cstr/fno.py" --data-cache on "$@"

# python "$SCRIPT_DIR/packed_bed_1d/deeponet.py" "$@"
# python "$SCRIPT_DIR/packed_bed_1d/pod_deeponet.py" "$@"
# python "$SCRIPT_DIR/packed_bed_1d/fno.py" "$@"

# python "$SCRIPT_DIR/pfr/deeponet.py" "$@"
# python "$SCRIPT_DIR/pfr/pod_deeponet.py" "$@"
# python "$SCRIPT_DIR/pfr/fno.py" "$@"

# python "$SCRIPT_DIR/pfr_heat/deeponet_fno.py" --plot-cases 3 "$@"
# python "$SCRIPT_DIR/pfr_heat/pod_deeponet_fno.py" --plot-cases 3 "$@"
# python "$SCRIPT_DIR/pfr_heat/fno.py" --plot-cases 3 "$@"

# pipe flow, data only, not needed for paper results
# python "$SCRIPT_DIR/pipe_flow/deeponet.py" "$@"
# python "$SCRIPT_DIR/pipe_flow/pod_deeponet.py" "$@"

# neuralop pipe flow fno, not needed for paper results
# python "$SCRIPT_DIR/pipe_flow/fno.py" "$@"

# pipe flow variants
# python "$SCRIPT_DIR/pipe_flow/physics_deeponet.py" "$@"
# python "$SCRIPT_DIR/pipe_flow/physics_pod_deeponet.py" "$@"
# python "$SCRIPT_DIR/pipe_flow/physics_fno.py" "$@"

# rollout, not needed for paper results
# python "$SCRIPT_DIR/pipe_flow_transient/rollout_deeponet.py" "$@"
# python "$SCRIPT_DIR/pipe_flow_transient/rollout_pod_deeponet.py" "$@"
# python "$SCRIPT_DIR/pipe_flow_transient/rollout_fno.py" "$@"

# rollout variants
# python "$SCRIPT_DIR/pipe_flow_transient/rollout_physics_deeponet.py" "$@"
python "$SCRIPT_DIR/pipe_flow_transient/rollout_physics_pod_deeponet.py" "$@"
# python "$SCRIPT_DIR/pipe_flow_transient/rollout_physics_fno.py" "$@"

# neuralop field fno, not needed for paper results
# python "$SCRIPT_DIR/pipe_flow_transient/field_fno.py" "$@"

# field
# python "$SCRIPT_DIR/pipe_flow_transient/field_physics_deeponet.py" "$@"
# python "$SCRIPT_DIR/pipe_flow_transient/field_physics_pod_deeponet.py" "$@"
# python "$SCRIPT_DIR/pipe_flow_transient/field_physics_fno.py" "$@"

# python "$SCRIPT_DIR/q2d/deeponet.py" "$@"
# python "$SCRIPT_DIR/q2d/pod_deeponet.py" "$@"
# python "$SCRIPT_DIR/q2d/fno.py" "$@"
# python "$SCRIPT_DIR/q2d/tfno.py" "$@"
# python "$SCRIPT_DIR/q2d/uno.py" "$@"

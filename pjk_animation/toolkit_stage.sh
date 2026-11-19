#!/bin/bash
set -eo pipefail
export CSC_ENV_INIT_NON_INTERACTIVE=yes
source /etc/profile.d/zz-csc-env.sh
# Slurm runs a spooled copy of this script, so use the reviewed path argument.
run=$PWD
module load "$4"
cd -- "$3"
exec python3 -m pjk_animation.toolkit_artifacts stage "$run" "$1" "$2"

#!/bin/bash
# Build the Komondor environment for rl-unlearning on the login node (it has
# internet). The env lives on the project filesystem: $HOME is 20 GB.
#   bash slurm/setup_env.sh
# Versions follow the local environment (pip freeze, 2026-11-13) for the
# packages the Crafter experiments import. Box2D, MuJoCo and wandb are not
# needed there and are left out.
set -euo pipefail

PROJ=/project/nr_unlearn9
ENV=$PROJ/envs/rlu
export MAMBA_ROOT_PREFIX=$PROJ/micromamba
export PIP_CACHE_DIR=$PROJ/pip_cache

module load micromamba/2.0.5
eval "$(micromamba shell hook --shell bash)"

if [ ! -x "$ENV/bin/python" ]; then
    micromamba create -y -p "$ENV" -c conda-forge python=3.12 pip
fi
micromamba activate "$ENV"

# Driver 615 on the A100 nodes runs CUDA 12.8 wheels.
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install gymnasium==1.3.0 crafter==1.8.3 hydra-core==1.3.5 omegaconf==2.3.1 \
    minigrid==3.1.0 jsonschema==4.26.0 PyYAML==6.0.3 tqdm scipy pytest
pip freeze > slurm/env.lock
python -c "import torch, gymnasium, crafter; print('torch', torch.__version__, '| gymnasium', gymnasium.__version__, '| crafter ok')"

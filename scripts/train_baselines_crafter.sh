#!/bin/bash
# PPO baselines for Crafter (CrafterReward-v1), one per seed, for the
# label-scope experiment (Section 5).
#
# Recipe: the PPO baseline published with Crafter, danijar/crafter-baselines,
# ppo/main.py (read 2026-11-13): stable_baselines3.PPO('CnnPolicy', env) on a
# single crafter.Env() with every hyperparameter at its default. We train
# for 1M steps, the budget of the Crafter benchmark (Hafner, 2022); the
# script's own default is 5M.
#
# Stable-Baselines3 defaults, as set here or already in configs/agent/ppo.yaml:
# n_steps 2048, batch_size 64, n_epochs 10, learning rate 3e-4, gamma 0.99,
# gae_lambda 0.95, clip 0.2, no value clipping, ent_coef 0.0, vf_coef 0.5,
# max_grad_norm 0.5, Adam eps 1e-5, raw returns. CnnPolicy is NatureCNN with
# 512 features shared by both heads and images scaled to [0, 1]; see
# configs/env/crafter.yaml (use_conv, conv_features) and
# utils.env_wrappers.CrafterEnv (scaling).
#
# The online-unlearning runs on these baselines must pass the same $RECIPE.
# Finished seeds are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."

SEEDS=(${SEEDS:-42 43 44 45 46 47 48 49 50 51 52 53 54 55 56})
JOBS="${JOBS:-15}"
STEPS="${STEPS:-1000000}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src
export RECIPE="entropy_coef=0.0 clip_value=false"
export STEPS

mkdir -p experiments/logs/baselines_crafter
train_one() {  # seed
  local s="$1" ck log
  ck="experiments/checkpoints/crafter_ppo_seed${s}/final_model.pt"
  if [ -f "$ck" ]; then echo "  done  seed=${s}"; return 0; fi
  log="experiments/logs/baselines_crafter/seed${s}.log"
  echo "  start seed=${s}"
  # shellcheck disable=SC2086
  python src/train_vec.py env=crafter seed="${s}" device=cuda \
      +num_envs=1 n_steps=2048 +normalize_returns=false $RECIPE \
      training.total_timesteps="${STEPS}" training.eval_frequency=100000 \
      > "$log" 2>&1 \
    && echo "  ok    seed=${s}" || echo "  FAIL  seed=${s} (see ${log})"
}
export -f train_one

printf '%s\n' "${SEEDS[@]}" | xargs -n 1 -P "$JOBS" bash -c 'train_one "$@"' _

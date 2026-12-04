#!/bin/bash
# PPO baselines for LunarLander-v3, one per seed, for the label-scope
# experiment (Section 5).
#
# Recipe: RL Baselines3 Zoo, hyperparams/ppo.yml, entry "LunarLander-v3"
# (master, read 2026-11-13):
#   n_envs 16, n_timesteps 1e6, n_steps 1024, batch_size 64,
#   gae_lambda 0.98, gamma 0.999, n_epochs 4, ent_coef 0.01,
#   no observation or reward normalization.
# Everything else is the Stable-Baselines3 PPO default, which
# configs/agent/ppo.yaml already matches (learning rate 3e-4, clip 0.2,
# value coefficient 0.5, gradient-norm clip 0.5, 64x64 tanh MLPs with
# orthogonal init, Adam eps 1e-5). Two settings differ from our defaults
# and are set here or in configs/env/lunarlander.yaml: SB3 leaves value
# clipping off (clip_range_vf None), and its MlpPolicy uses separate policy
# and value networks with tanh after both hidden layers (sb3_mlp: true).
#
# The online-unlearning runs on these baselines must pass the same
# $RECIPE, so that unlearning continues PPO with the objective the baseline
# was trained on. Finished seeds are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."

SEEDS=(${SEEDS:-42 43 44 45 46 47 48 49 50 51 52 53 54 55 56})
JOBS="${JOBS:-8}"
STEPS="${STEPS:-1000000}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src
export RECIPE="gamma=0.999 gae_lambda=0.98 n_epochs=4 entropy_coef=0.01 batch_size=64 clip_value=false"
export STEPS

mkdir -p experiments/logs/baselines_lunarlander
train_one() {  # seed
  local s="$1" ck log
  ck="experiments/checkpoints/lunarlander_ppo_seed${s}/final_model.pt"
  if [ -f "$ck" ]; then echo "  done  seed=${s}"; return 0; fi
  log="experiments/logs/baselines_lunarlander/seed${s}.log"
  echo "  start seed=${s}"
  # shellcheck disable=SC2086
  python src/train_vec.py env=lunarlander seed="${s}" device=cpu \
      +num_envs=16 n_steps=1024 +normalize_returns=false $RECIPE \
      training.total_timesteps="${STEPS}" training.eval_frequency=50000 \
      > "$log" 2>&1 \
    && echo "  ok    seed=${s}" || echo "  FAIL  seed=${s} (see ${log})"
}
export -f train_one

printf '%s\n' "${SEEDS[@]}" | xargs -n 1 -P "$JOBS" bash -c 'train_one "$@"' _

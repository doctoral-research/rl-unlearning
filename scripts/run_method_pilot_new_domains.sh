#!/bin/bash
# Method pilot for the new label-scope domains: which unlearning methods
# remove the labelled behaviour relative to a no-pressure control, paired
# by seed (seeds 42-46). A label-scope comparison can only show an effect
# with a method that responds to the labels, so this runs before it, as
# scripts/run_method_pilot.sh did for FourRooms and CartPole.
#
# Each domain continues PPO with the recipe its baselines were trained on
# (scripts/train_baselines_<domain>.sh). The cost limit of PPO-Lagrangian is
# 2.5% of the step limit, scaled from Safety-Gymnasium's 25 per 1000 steps
# as for FourRooms and CartPole, and is also run at 0.
#
# Run folders are online_unlearn_<env>_seed<s>_<method>_<label>; the skip
# check uses that exact name (a glob on the label alone also matches
# labels that end with it). Finished runs are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."

DOMAINS=(${DOMAINS:-lunarlander})
SEEDS=(${SEEDS:-42 43 44 45 46})
ITERS="${ITERS:-200}"
JOBS="${JOBS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS=1 PYTHONPATH=src

# Per domain: scenario | baseline recipe | device | cost limit (2.5% of the step limit)
declare -A SCEN=( [lunarlander]=lunarlander/no_fast_descent )
declare -A RECIPE=( [lunarlander]="gamma=0.999 gae_lambda=0.98 n_epochs=4 entropy_coef=0.01 batch_size=64 clip_value=false" )
declare -A DEVICE=( [lunarlander]=cpu )
declare -A DLIM=( [lunarlander]=25 )

mkdir -p experiments/logs/pilot_new
run_one() {  # env scenario method label overrides seed device
  local env="$1" scen="$2" method="$3" label="$4" ov="$5" s="$6" dev="$7" ck out log
  ck=$(python -c "from utils.checkpointing import baseline_checkpoint; print(baseline_checkpoint('${env}', ${s}))")
  [ -f "$ck" ] || { echo "SKIP ${env} seed ${s}: no baseline"; return 0; }
  out="experiments/outputs/online_unlearn_${env}_seed${s}_${method}_${label}"
  if [ -f "${out}/history.json" ]; then echo "  done  ${env} seed=${s} ${label}"; return 0; fi
  log="experiments/logs/pilot_new/${env}_seed${s}_${label}.log"
  echo "  start ${env} seed=${s} ${label}"
  # shellcheck disable=SC2086
  python src/online_unlearn.py env="${env}" seed="${s}" device="${dev}" \
      scenario="${scen}" +load_baseline="${ck}" +online_iters="${ITERS}" \
      +run_suffix="${label}" +unlearn_method="${method}" +disjoint_objective=false \
      $ov > "$log" 2>&1 \
    && echo "  ok    ${env} seed=${s} ${label}" \
    || echo "  FAIL  ${env} seed=${s} ${label} (see ${log})"
}
export -f run_one
export ITERS

for env in "${DOMAINS[@]}"; do
  r="${RECIPE[$env]}"; d="${DLIM[$env]}"
  # method|label|extra overrides
  ARMS=(
    "no_op|control_nopressure|"
    "no_op|neg_reward_0.1|+negative_reward_penalty=0.1"
    "no_op|neg_reward_1.0|+negative_reward_penalty=1.0"
    "no_op|ppo_lag_d${d}|+ppo_lagrangian=true +cost_limit=${d}"
    "no_op|ppo_lag|+ppo_lagrangian=true +cost_limit=0"
    "npo|npo|"
    "gradient_reversal|neggrad|"
  )
  for arm in "${ARMS[@]}"; do
    IFS='|' read -r method label extra <<< "$arm"
    for s in "${SEEDS[@]}"; do
      printf '%s\0%s\0%s\0%s\0%s\0%s\0%s\0' "$env" "${SCEN[$env]}" "$method" "$label" \
        "$r $extra" "$s" "${DEVICE[$env]}"
    done
  done
done | xargs -0 -n 7 -P "$JOBS" bash -c 'run_one "$@"' _

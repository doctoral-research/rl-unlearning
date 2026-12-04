#!/bin/bash
# Method pilot: which unlearning methods remove the labelled behaviour
# relative to a no-pressure control, paired by seed?
#
# A label-scope comparison can only show an effect with a method that
# responds to the labels, so this runs before it. Arms already on disk are
# reused: FourRooms has the control and the reward penalties from the
# method grid, and CartPole's reward penalty at 0.1 is the `cp_ms` arm of
# the label-scope experiment (same scenario and overrides). Finished runs
# are skipped, so the pilot resumes after an interruption.
set -uo pipefail
cd "$(dirname "$0")/.."

SEEDS=(${SEEDS:-42 43 44 45 46})
ITERS="${ITERS:-200}"
JOBS="${JOBS:-8}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src

# env|scenario|label|overrides
ARMS=(
  "fourrooms|fourrooms/avoid_bottom_right|ppo_lag|+unlearn_method=no_op +disjoint_objective=false +ppo_lagrangian=true +cost_limit=0"
  "cartpole|cartpole/avoid_outer_third|control_nopressure|+unlearn_method=no_op +disjoint_objective=false"
  "cartpole|cartpole/avoid_outer_third|neg_reward_1.0|+unlearn_method=no_op +disjoint_objective=false +negative_reward_penalty=1.0"
  "cartpole|cartpole/avoid_outer_third|ppo_lag|+unlearn_method=no_op +disjoint_objective=false +ppo_lagrangian=true +cost_limit=0"
  # Cost limit scaled like Safety-Gymnasium's 25 per 1000-step episode, i.e.
  # 2.5% of the step limit: 2.5 for FourRooms (100), 12.5 for CartPole (500).
  "fourrooms|fourrooms/avoid_bottom_right|ppo_lag_d2.5|+unlearn_method=no_op +disjoint_objective=false +ppo_lagrangian=true +cost_limit=2.5"
  "cartpole|cartpole/avoid_outer_third|ppo_lag_d12.5|+unlearn_method=no_op +disjoint_objective=false +ppo_lagrangian=true +cost_limit=12.5"
  # Policy-side methods, as in the FourRooms grid (scripts/rerun_grid.sh).
  "cartpole|cartpole/avoid_outer_third|npo|+unlearn_method=npo +disjoint_objective=false"
  "cartpole|cartpole/avoid_outer_third|neggrad|+unlearn_method=gradient_reversal +disjoint_objective=false"
)

mkdir -p experiments/logs/pilot
run_one() {  # env scenario label overrides seed
  local env="$1" scen="$2" label="$3" ov="$4" s="$5" ck out log
  ck=$(python -c "from utils.checkpointing import baseline_checkpoint; print(baseline_checkpoint('${env}', ${s}))")
  [ -f "$ck" ] || { echo "SKIP ${env} seed ${s}: no baseline"; return 0; }
  out=$(ls -d experiments/outputs/online_unlearn_${env}_seed${s}_*_${label} 2>/dev/null | head -1)
  if [ -n "$out" ] && [ -f "${out}/history.json" ]; then
    echo "  done  ${env} seed=${s} ${label}"; return 0
  fi
  log="experiments/logs/pilot/${env}_seed${s}_${label}.log"
  echo "  start ${env} seed=${s} ${label}"
  # shellcheck disable=SC2086
  python src/online_unlearn.py env="${env}" seed="${s}" device=cpu \
      scenario="${scen}" +load_baseline="${ck}" +online_iters="${ITERS}" \
      +run_suffix="${label}" $ov > "$log" 2>&1 \
    && echo "  ok    ${env} seed=${s} ${label}" \
    || echo "  FAIL  ${env} seed=${s} ${label} (see ${log})"
}
export -f run_one
export ITERS

for arm in "${ARMS[@]}"; do
  IFS='|' read -r env scen label ov <<< "$arm"
  for s in "${SEEDS[@]}"; do
    printf '%s\0%s\0%s\0%s\0%s\0' "$env" "$scen" "$label" "$ov" "$s"
  done
done | xargs -0 -n 5 -P "$JOBS" bash -c 'run_one "$@"' _

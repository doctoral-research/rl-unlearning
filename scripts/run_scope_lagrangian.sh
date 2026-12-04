#!/bin/bash
# Label-scope experiment with PPO-Lagrangian.
#
# The same arms as the reward-penalty runs of Section 5 (ab_* in FourRooms,
# cp_* in CartPole, see experiments/hydra_logs), with the reward penalty
# replaced by PPO-Lagrangian (src/agents/lagrangian.py). The cost limit is
# 2.5% of the environment's step limit, scaled from Safety-Gymnasium's 25
# per 1000-step episode, and was fixed before these runs (method pilot,
# scripts/run_method_pilot.sh). Finished runs are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."

SEEDS=(${SEEDS:-42 43 44 45 46 47 48 49 50 51 52 53 54 55 56})
ITERS="${ITERS:-200}"
JOBS="${JOBS:-10}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src

LAG_FR="+unlearn_method=no_op +disjoint_objective=false +ppo_lagrangian=true +cost_limit=2.5"
LAG_CP="+unlearn_method=no_op +disjoint_objective=false +ppo_lagrangian=true +cost_limit=12.5"
# env|scenario|label|overrides
ARMS=(
  "fourrooms|fourrooms/avoid_bottom_right|lag_ab_ms|${LAG_FR}"
  "fourrooms|fourrooms/avoid_bottom_right_wholetraj|lag_ab_wt|${LAG_FR}"
  "fourrooms|fourrooms/avoid_bottom_right|lag_ab_n1|${LAG_FR} +label_noise=0.01"
  "fourrooms|fourrooms/avoid_bottom_right|lag_ab_n10|${LAG_FR} +label_noise=0.10"
  "cartpole|cartpole/avoid_outer_third|lag_cp_ms|${LAG_CP}"
  "cartpole|cartpole/avoid_outer_third_wholetraj|lag_cp_wt|${LAG_CP}"
  "cartpole|cartpole/avoid_outer_third|lag_cp_n1|${LAG_CP} +label_noise=0.01"
)

mkdir -p experiments/logs/scope_lag
run_one() {  # env scenario label overrides seed
  local env="$1" scen="$2" label="$3" ov="$4" s="$5" ck out log
  ck=$(python -c "from utils.checkpointing import baseline_checkpoint; print(baseline_checkpoint('${env}', ${s}))")
  [ -f "$ck" ] || { echo "SKIP ${env} seed ${s}: no baseline"; return 0; }
  out="experiments/outputs/online_unlearn_${env}_seed${s}_no_op_${label}"
  if [ -f "${out}/history.json" ]; then
    echo "  done  ${env} seed=${s} ${label}"; return 0
  fi
  log="experiments/logs/scope_lag/${env}_seed${s}_${label}.log"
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

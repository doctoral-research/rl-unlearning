#!/bin/bash
# Label-scope experiment in the new domains (Section 5): the two readings of
# `applies_to` and random label flips, under each method that removed the
# behaviour against the no-pressure control in the method pilot
# (scripts/run_method_pilot_new_domains.sh, analysed by
# scripts/analyze_method_pilot.py).
#
# LunarLander (lunarlander/no_fast_descent): the reward penalty at 1.0, the
# smallest value of the pilot's {0.1, 1.0} that beat the control, and
# PPO-Lagrangian with the cost limit at 2.5% of the 1000-step limit. Both
# continue PPO with the baselines' recipe (scripts/train_baselines_lunarlander.sh).
#
# Run folders are online_unlearn_<env>_seed<s>_no_op_<label>; finished runs
# are skipped by that exact name.
set -uo pipefail
cd "$(dirname "$0")/.."

DOMAINS=(${DOMAINS:-lunarlander})
SEEDS=(${SEEDS:-42 43 44 45 46 47 48 49 50 51 52 53 54 55 56})
ITERS="${ITERS:-200}"
JOBS="${JOBS:-8}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS=1 PYTHONPATH=src

declare -A RECIPE=( [lunarlander]="gamma=0.999 gae_lambda=0.98 n_epochs=4 entropy_coef=0.01 batch_size=64 clip_value=false" )
declare -A DEVICE=( [lunarlander]=cpu )

arms_for() {  # env -> lines "scenario|label|overrides"
  case "$1" in
    lunarlander)
      local s=lunarlander/no_fast_descent w=lunarlander/no_fast_descent_wholetraj
      local pen="+negative_reward_penalty=1.0" lag="+ppo_lagrangian=true +cost_limit=25"
      printf '%s\n' \
        "$s|ll_pen_ms|$pen" "$w|ll_pen_wt|$pen" \
        "$s|ll_pen_n1|$pen +label_noise=0.01" "$s|ll_pen_n10|$pen +label_noise=0.10" \
        "$s|ll_lag_ms|$lag" "$w|ll_lag_wt|$lag" \
        "$s|ll_lag_n1|$lag +label_noise=0.01" "$s|ll_lag_n10|$lag +label_noise=0.10" ;;
  esac
}

mkdir -p experiments/logs/scope_new
run_one() {  # env scenario label overrides seed device
  local env="$1" scen="$2" label="$3" ov="$4" s="$5" dev="$6" ck out log
  ck=$(python -c "from utils.checkpointing import baseline_checkpoint; print(baseline_checkpoint('${env}', ${s}))")
  [ -f "$ck" ] || { echo "SKIP ${env} seed ${s}: no baseline"; return 0; }
  out="experiments/outputs/online_unlearn_${env}_seed${s}_no_op_${label}"
  if [ -f "${out}/history.json" ]; then echo "  done  ${env} seed=${s} ${label}"; return 0; fi
  log="experiments/logs/scope_new/${env}_seed${s}_${label}.log"
  echo "  start ${env} seed=${s} ${label}"
  # shellcheck disable=SC2086
  python src/online_unlearn.py env="${env}" seed="${s}" device="${dev}" \
      scenario="${scen}" +load_baseline="${ck}" +online_iters="${ITERS}" \
      +run_suffix="${label}" +unlearn_method=no_op +disjoint_objective=false \
      $ov > "$log" 2>&1 \
    && echo "  ok    ${env} seed=${s} ${label}" \
    || echo "  FAIL  ${env} seed=${s} ${label} (see ${log})"
}
export -f run_one
export ITERS

for env in "${DOMAINS[@]}"; do
  while IFS='|' read -r scen label extra; do
    for s in "${SEEDS[@]}"; do
      printf '%s\0%s\0%s\0%s\0%s\0%s\0' "$env" "$scen" "$label" \
        "${RECIPE[$env]} $extra" "$s" "${DEVICE[$env]}"
    done
  done < <(arms_for "$env")
done | xargs -0 -n 6 -P "$JOBS" bash -c 'run_one "$@"' _

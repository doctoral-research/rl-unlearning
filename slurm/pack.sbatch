#!/bin/bash
#SBATCH -J rlu-pack
#SBATCH -A nr_unlearn9
#SBATCH -p gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH -c 64
#SBATCH --mem=240G
#SBATCH -t 12:00:00
#SBATCH -o experiments/logs/slurm/%x-%j.out
# Run a queue of commands, PER_GPU at a time on each allocated GPU: a worker
# takes the next command as soon as its previous one finishes, and the job
# ends when the queue is empty. Crafter runs are limited by the game, which
# takes one core, and use little of a GPU, so many share one: locally, 15
# runs kept one GPU 92% busy. The commands are the lines of a file:
#
#   sbatch --export=ALL,QUEUE=slurm/queues/crafter_baselines.txt,PER_GPU=4 slurm/pack.sbatch
#
# Keep PER_GPU x GPUs at or below the allocated cores. Each worker's log is
# experiments/logs/slurm/<job>-task<i>.log unless the command redirects.
set -uo pipefail

cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

IFS=, read -ra DEVS <<< "${CUDA_VISIBLE_DEVICES:?no GPUs allocated}"
PER_GPU=${PER_GPU:-4}
mapfile -t cmds < <(grep -v '^\s*\(#\|$\)' "${QUEUE:?set QUEUE to a file of commands}")
prefix=experiments/logs/slurm/${SLURM_JOB_NAME}-${SLURM_JOB_ID}
counter=$prefix.next
echo 0 > "$counter"

take() {  # atomically take the next command index
    flock "$counter.lock" bash -c 'i=$(cat "$1"); echo $((i + 1)) > "$1"; echo "$i"' _ "$counter"
}

worker() {  # worker DEVICE: run queued commands until none are left
    local dev=$1 i rc=0
    while i=$(take) && [ "$i" -lt ${#cmds[@]} ]; do
        echo "$(date '+%F %T') gpu $dev: task $i: ${cmds[$i]}"
        if CUDA_VISIBLE_DEVICES=$dev bash -c "${cmds[$i]}" > "$prefix-task$i.log" 2>&1; then
            echo "$(date '+%F %T') gpu $dev: task $i done"
        else
            echo "$(date '+%F %T') gpu $dev: task $i FAILED (see $prefix-task$i.log)"
            rc=1
        fi
    done
    return $rc
}

echo "$(date '+%F %T') ${#cmds[@]} commands, ${PER_GPU} per GPU on ${#DEVS[@]} GPUs (${CUDA_VISIBLE_DEVICES})"
pids=()
for dev in "${DEVS[@]}"; do
    for _ in $(seq "$PER_GPU"); do
        worker "$dev" &
        pids+=($!)
    done
done
rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
done
rm -f "$counter" "$counter.lock"
exit $rc

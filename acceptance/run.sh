#!/usr/bin/env bash
# Requires prebuilt vLLM trees, a local benchmark-only copy of PLE shards,
# and access to the same block device throughout the run.
set -euo pipefail
umask 077
kit=$(cd "$(dirname "$0")" && pwd)
: "${PLE_SOURCE:?}" "${MAIN_TREE:?}" "${PR_TREE:?}" "${FLASH_TREE:?}"
export MODEL="$kit/bench-view" CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=4,5
export VLLM_USE_BREAKABLE_CUDAGRAPH=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
test -f "$kit/private.json"
exec 9>>"${SSD_LOCK:-$kit/nvme.lock}"
flock -x 9
trap 'sleep 4; nvidia-smi -i 4,5 --query-gpu=index,memory.used,utilization.gpu --format=csv > gpu-exit.csv' EXIT
idle() {
    while true;do
        used=$(nvidia-smi -i 4,5 --query-compute-apps=pid --format=csv,noheader)
        if [[ -n "${RESIDENT_PID:-}" ]];then
            kill -0 "$RESIDENT_PID"
            used=$(awk -v p="$RESIDENT_PID" '$1!=p && NF' <<<"$used")
        fi
        if [[ -z "$used" ]];then return; fi
        sleep 12
    done
}
block=0
for order in "main pr packed async" "pr async packed main" "packed main async pr"; do
    block=$((block+1))
    for arm in $order; do
        if [[ -e "$arm-$block.ok" ]];then continue;fi
        case "$arm" in
            pr) src="$PR_TREE";;
            main) src="$MAIN_TREE";;
            async|packed) src="$FLASH_TREE";;
        esac
        idle
        export PYTHONPATH="$src${EXTRA_PATH:+:$EXTRA_PATH}"
        echo "$(date -Iseconds) launching $arm $block"
        python -u "$kit/serve.py" "$arm" "$block"
        sleep 5
    done
done
idle
touch all.ok

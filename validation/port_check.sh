#!/usr/bin/env bash
set -euo pipefail
: "${KIT:?}" "${PR_TREE:?}" "${PORT_TREE:?}" "${PLE_SOURCE:?}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5}
export VLLM_USE_BREAKABLE_CUDAGRAPH=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=0
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
if [[ ! -e port-prepared ]];then
 python "$KIT/port_check.py"
 touch port-prepared
fi
for arm in base p28; do
  if [[ -f stable_$arm.ok ]];then continue;fi
  test -z "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)"
  PYTHONPATH="$PWD/probe_$arm:$PWD" python -u port_long.py "stable_$arm" "$arm" 1 0 > "$arm.log" 2>&1
  grep -q 'O_DIRECT (io_uring,' "$arm.log"
  touch "stable_$arm.ok"
  sleep 5
done
python auditreport2.py stable
touch cross.ok

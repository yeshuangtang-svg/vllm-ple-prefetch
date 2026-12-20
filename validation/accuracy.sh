#!/usr/bin/env bash
# Run from a new directory with a copy of the diagnostic scripts in evidence/repro.
set -eu
: "${MAIN_SRC:?}" "${BOTH_SRC:?}" "${PLE_SOURCE:?}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5}
export VLLM_USE_BREAKABLE_CUDAGRAPH=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=0
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
if [ ! -f prepared ]; then
 ln -s "$MAIN_SRC" main
 ln -s "$BOTH_SRC" p28
 python probes.py
 python native_probe.py
 touch prepared
fi
for arm in base p28; do
  if [ -e "stable_$arm.ok" ];then continue;fi
  test -z "$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)"
  PYTHONPATH="$PWD/probe_$arm:$PWD" python -u long11.py "stable_$arm" "$arm" 1 0 > "$arm.log" 2>&1
  touch "stable_$arm.ok"
  sleep 6
done
python auditreport2.py stable
touch numerical.ok

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_USE_BREAKABLE_CUDAGRAPH=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENABLE_V1_MULTIPROCESSING=0
export OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PLE_SOURCE="$(realpath "${PLE_SOURCE:?model checkpoint}")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
function diagnostic() {
  local tree=$1
  shift
  PYTHONPATH="$PWD/$tree:$PWD" python -u "$@"
}
case "$1" in
 prepare)
  for item in "main:$MAIN_SRC" "first:$FIRST_SRC" "p28:$BOTH_SRC";do
   tree="${item%%:*}"
   mkdir "$tree"
   cp -aL "${item#*:}/vllm" "$tree/"
  done
  python probes.py
  python native_probe.py
  python firstprobes.py
  python prep_profile.py;;
 numeric)
  for arm in base async p28;do
   diagnostic "probe_$arm" long11.py "stable_$arm" "$arm" 1 0
   diagnostic "native_probe_$arm" native11.py "native_$arm" "$arm" 0 0
  done
  diagnostic fullprobe_buf longbuf.py stable_buf buf 1 0
  diagnostic probe_p28 long11.py stable_fault p28 1 1
  diagnostic native_probe_base native11.py native_repeat base 0 0
  python auditreport2.py stable native;;
 quality)
  for arm in base async p28;do diagnostic "native_probe_$arm" quality11.py "real_$arm" "$arm";done
  diagnostic fullprobe_buf qbuf.py real_buf buf
  python qreport2.py;;
 profile)
  diagnostic profile11 profile_run.py profiling
  python profilemetrics.py;;
 *) echo 'use prepare | numeric | quality | profile';exit 2;;
esac
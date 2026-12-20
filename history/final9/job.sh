#!/bin/bash
set -euo pipefail
source toolchain.sh
T=$ROOT/final9
name=$1;shift
export U=$(realpath ..)
export CUDA_VISIBLE_DEVICES=2,3 CUDA_DEVICE_ORDER=PCI_BUS_ID
export TMPDIR=$(mktemp -d /tmp/aio7.XXXXXXXX)
export VLLM_RPC_BASE_PATH=$TMPDIR VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 VLLM_CACHE_ROOT=$ROOT/cache/vllm TRITON_CACHE_DIR=$ROOT/cache/triton
export no_proxy=localhost,127.0.0.1 NO_PROXY=localhost,127.0.0.1
case $name in
ci_*)
  case $name in ci_base*) cd "$T/base";; *) cd "$T/main";; esac
  export PYTHONPATH="$PWD"
  q=tests/models/qwen4_exp
  case ${name%_repeat} in
  *_full) set -- "$q/test_hc_ops.py" "$q/test_qsa_prepare.py" "$q/test_qsa_reference.py" "$q/test_ple.py";;
  *_engram) set -- tests/kernels/test_engram.py tests/distributed/test_engram_dp_shard.py;;
  *_aux) set -- "$q/test_config.py" "$q/test_tpsp.py" "$q/test_mega_moe.py";;
  esac
  exec python -m pytest -v -s "$@" --junitxml="$T/$name.xml" --tb=short --timeout=240 -o faulthandler_timeout=150;;
*)
  cd "$T"
  export VLLM_USE_BREAKABLE_CUDAGRAPH=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
  export PYTHONPATH="$T:$ROOT/serving_1218/shared"
  if [[ $name == serve* ]];then
    export VLLM_ENABLE_V1_MULTIPROCESSING=1
    exec python -u serve9.py "$@"
  fi
  export PYTHONPATH="$T/probe_$1:$PYTHONPATH"
  exec python -u long9.py "$name" "$@";;
esac

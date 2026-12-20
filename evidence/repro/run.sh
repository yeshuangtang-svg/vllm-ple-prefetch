#!/usr/bin/env bash
# Run in a fresh copy of repro/. Point *_SRC at in-place CUDA builds.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_USE_BREAKABLE_CUDAGRAPH=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PLE_SOURCE="$(realpath "${PLE_SOURCE:?model checkpoint}")"
function launch() {
  local label=$1 tree=$2 mode=$3 block=$4 group=$5 gpu=$6 src driver=serving.py
  case "$tree" in
    main) src=$MAIN_SRC;;
    plain) src=$MAIN_SRC;driver=serving_buf.py;;
    first) src=$FIRST_SRC;driver=serving_buf.py;;
    p28) src=$BOTH_SRC;;
    pr) src=$PR_SRC;;
    *) return 2;;
  esac
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$src" python -u "$driver" "$label" "$tree" "$mode" "$block" "$group"
}
function wave() {
  local group=$1 block=$2 item pair tree mode label child
  shift 2
  local jobs=()
  test ! -f "$group.group"
  for item in "$@"; do
    IFS=: read -r pair tree mode <<<"$item"
    printf '%s_%s\n' "$group" "$mode" >>"$group.group"
  done
  for item in "$@"; do
    IFS=: read -r pair tree mode <<<"$item"
    label="${group}_$mode"
    launch "$label" "$tree" "$mode" "$block" "$group" "$pair" >"$label.log" 2>&1 &
    jobs+=("$!")
  done
  for child in "${jobs[@]}";do wait "$child";done
}
case "$1" in
 prepare)
  python bench.py --check
  test ! -e bench-view
  python private_io.py;;
 rotate)
  wave wave1 1 0,1:main:main 2,3:p28:packed 4,5:pr:pr
  wave wave2 2 0,1:pr:pr 2,3:main:main 4,5:p28:packed
  wave wave3 3 0,1:p28:packed 2,3:pr:pr 4,5:main:main;;
 buffered)
  wave buf1 1 0,1:plain:bare 2,3:first:basync 4,5:first:buffered
  wave buf2 2 0,1:first:buffered 2,3:plain:bare 4,5:first:basync
  wave buf3 3 0,1:first:basync 2,3:first:buffered 4,5:plain:bare;;
 one)
  # Two-GPU mode, with no simultaneous services. Use a distinct label per launch.
  label=$2;tree=$3;mode=$4;block=$5
  echo "$label" > "$label.group"
  launch "$label" "$tree" "$mode" "$block" "$label" "${CUDA_VISIBLE_DEVICES:-0,1}";;
 direct)
  export MODEL="$PLE_SOURCE" PYTHONPATH="$BOTH_SRC" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
  python serve.py async 1
  python serve.py packed 1
  python serve.py packed 2
  python serve.py async 2
  python bench.py --score;;
 *)
  echo "use prepare | rotate | buffered | one LABEL TREE MODE BLOCK | direct";exit 2;;
esac
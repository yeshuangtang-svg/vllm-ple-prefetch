#!/usr/bin/env bash
# Run in an empty work directory. The PR checkout and candidate checkout must
# already be built, including their separate filesystem extensions.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
: "${PR_TREE:?build vLLM 781b1a78 with io_uring}"
: "${FLASH_TREE:?build vLLM 0de17f47 with p28-main.patch}"
: "${MODEL:?absolute path of Qwen4-35B-A3B BF16 checkpoint}"
test "$(git -C "$PR_TREE" rev-parse HEAD)" = 781b1a7880c5ff62db0ff0cc49a4b27a161acb55
test "$(git -C "$FLASH_TREE" rev-parse HEAD)" = 0de17f47d85b047f4180db3d5ef06b12ae884fb5
git -C "$FLASH_TREE" apply --reverse --check "$here/../p28-main.patch"
git -C "$PR_TREE" diff --exit-code HEAD -- vllm/models/qwen4_exp/nvidia csrc/fs_io_spans.cpp
test ! -e port
test ! -e pr-1.log
export CUDA_DEVICE_ORDER=PCI_BUS_ID VLLM_USE_BREAKABLE_CUDAGRAPH=1
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_NO_USAGE_STATS=1
export PORT_TREE="$PWD/port"
mkdir "$PORT_TREE"
cp -a "$PR_TREE/vllm" "$PORT_TREE/"
cp "$here"/{mix.py,bench.py,inputs.json,serve.py,duo.sh} .
python "$here/port.py" port
python bench.py --check
bash duo.sh pr port 1
bash duo.sh port pr 2
bash duo.sh async packed 1
bash duo.sh packed async 2
python "$here/score.py" .

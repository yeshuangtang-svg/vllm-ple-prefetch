# 早期异步消融与受控正确性验证

这里保留每种负载 10 对、交换物理 GPU 的早期数据，包括 #66941 的实验移植版。最新 18 对同卡验收使用未经移植的完整 #66941，见 [验收结果](../acceptance/README.md)。

[中文首页](../README.md) · [英文 PR](../PR_BODY.md) · [改动](../p28-main.patch) · [历史对照](../history/README.md)

## 只看结果

在本目录运行以下命令。第一条按 8 个服务的 JSONL 重建请求、逐组省时和汇总，核对服务配置、并发数、交叉换卡、采样数和计时窗口。第二条核验确定性诊断和 18 篇真实文本的 NLL 摘要。若检测到 cross 目录，第二条还会核对 #66941 移植对照。两者使用 Python 标准库，无需 GPU 或 checkpoint。

```bash
python -B score.py results --check
python -B check_quality.py results
```

同步调度数据在 [evidence](../evidence/REPRO.md)，来自之前的代码版本。不要在同一个结果目录混跑。

## 从原始数据辨认版本

[本轮汇总](results/summary.csv) 的 `ref` 是省时计算的分母，`candidate` 是与它配对的实验版本。每组都启用 vLLM 异步请求调度。

| 对照版 `ref` | 实验版 `candidate` | 哪一项变化 | 固定的读取器 |
|---|---|---|---|
| `async` 本补丁仅预取 | `packed` 本补丁预取加重排 | 同一候选补丁切换 `disk_prefetch`，支持整块与部分匹配 | 本补丁提供的 Linux AIO 直读器 |
| `pr` #66941 原版 | `port` #66941 加整块命中重排 | 仅对 #66941 副本应用 [port.py](port.py)，只复用整块匹配结果 | #66941 的 io_uring 直读器 |

以上标识来自 [serve.py](serve.py) 和 [mix.py](mix.py)。本轮两组实验均以已经开启预取的版本为计时基线。[历史计时表](../evidence/summary.csv) 中的 `packed` 指早期补丁，`bare_warm` 和 `bare_cold` 分别指当时官方 main 的热页和冷页结果。

正确性诊断还使用了 `base` 与 `p28` 两个标签。根据结果目录区分对照对象。

| 诊断结果 | `base` | `p28` |
|---|---|---|
| [主对照](results/stable-summary.csv) | 官方 main `0de17f47` | 本补丁 `packed` |
| [移植对照](results/cross/stable-summary.csv) | #66941 原版 | #66941 加整块命中重排 |
| [混合请求固定顺序](results/ordered/stable-summary.csv) | 本补丁 `async` | 本补丁 `packed` |

## 版本和环境

| 输入 | 用途 |
|---|---|
| vLLM [0de17f47](https://github.com/vllm-project/vllm/commit/0de17f47d85b047f4180db3d5ef06b12ae884fb5) | 本轮官方 main 和候选的共同基线 |
| [p28-main.patch](../p28-main.patch) | 应用在官方 main `0de17f47`，预期 Git tree 为 [source-tree.txt](source-tree.txt) 中的值 |
| [781b1a78](https://github.com/vllm-project/vllm/commit/781b1a7880c5ff62db0ff0cc49a4b27a161acb55) | 完整 #66941 的源版本 |
| [port.py](port.py) | 只在 #66941 副本增加后台重排及整块匹配后的复制，用于隔离实验，不能叠到主补丁上 |

Linux x86-64、A800 80 GB、TP=2、Python 3.14.10、PyTorch 2.14.0+cu126、CUDA Toolkit 12.8、GCC 13、orjson 3.12.0。需要本地 NVMe、支持 O_DIRECT 的文件系统，内核与容器允许 io_uring 和 Linux AIO。模型是本地 Qwen4-35B-A3B BF16，33 个分片中 11 个含 PLE。推理配置为 BF16 KV、PIECEWISE、关闭编译及前缀缓存，最大上下文 131104，整轮预算 8192，长提示阈值 0。Serving 显式开启异步调度。性能测量使用原生 QSA。

本轮定向测试、数值对拍和异步 Serving 用当前 Python 源码和新编译的文件系统扩展。候选沿用前一轮编译的 SM80 计算扩展，核对了 csrc 下除新读取器外的源文件。#66941 的两个变体共用其原有扩展。全量重建单独记录。计时期间有 CPU 编译负载，另有 GPU 4、5 上的数值任务。应用层请求窗口使用主机文件锁串行化，启动和后台系统活动未隔离。请在空闲机器复测绝对值。

## 构建与启动

在同一台机器上准备拥有上述提交的本地 vLLM Git 仓库与绝对路径。按 vLLM 的构建说明安装各自依赖，包括本地 CUDA 工具链。如使用不同版本的构建依赖，记录差异。

```bash
export KIT=$(pwd)
export ROOT=/absolute/path/to/empty-workspace
export VLLM=/absolute/path/to/vllm
export MODEL=/absolute/path/to/Qwen4-35B-A3B
export MAIN_SRC="$ROOT/main" FLASH_TREE="$ROOT/flash" PR_TREE="$ROOT/pr"
export BOTH_SRC="$FLASH_TREE" PLE_SOURCE="$MODEL"
export CUDA_DEVICE_ORDER=PCI_BUS_ID TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=20 NVCC_THREADS=2 VLLM_TARGET_DEVICE=cuda
base=0de17f47d85b047f4180db3d5ef06b12ae884fb5
git -C "$VLLM" worktree add --detach "$MAIN_SRC" "$base"
git -C "$VLLM" worktree add --detach "$FLASH_TREE" "$base"
git -C "$VLLM" worktree add --detach "$PR_TREE" 781b1a7880c5ff62db0ff0cc49a4b27a161acb55
git -C "$FLASH_TREE" apply --index "$KIT/../p28-main.patch"
test "$(git -C "$FLASH_TREE" write-tree)" = "$(cat "$KIT/source-tree.txt")"
for dir in "$MAIN_SRC" "$FLASH_TREE" "$PR_TREE"; do
  (cd "$dir" && python setup.py build_ext --inplace)
done
mkdir "$ROOT/run"
(cd "$ROOT/run" && bash "$KIT/reproduce.sh")
```

[serve.py](serve.py) 提供完整服务启动命令。[duo.sh](duo.sh) 需要空闲的物理 GPU 0–3，第一组 0、1 跑对照，2、3 跑实验，第二组互换。未预留机器时不要启动。两服务使用相同 checkpoint 和共享锁，模型只读，不修改原始数据、不清理系统页缓存。每个服务验证两个 TP rank 各 11 个 O_DIRECT 文件和抢占计数。脚本退出后服务随之停止。

## 如何计算

1. [mix.py](mix.py) 对每个形状每个卡位预热 2 次、正式 5 次。两个卡位共 10 对。32K、128K 分别为 32768 和 131072 token。混合负载依次为 [2048,16384]、[512,2048,4096,16384]、[512,1024,2048,4096] 重复两遍。
2. 每批使用线程屏障同时发起流式请求。按输入槽位固定伪随机 token ID，贪心输出 8 token，关闭额外特殊 token。TTFT 从发 HTTP 请求计至首个含 token ID 的 SSE 事件。没有限制客户端线程实际到达顺序。
3. 每批取请求 TTFT 中位数，再按同卡位轮次、形状和重复序号配对。每对省时为 `100 × (1 − candidate / reference)`。每个卡位内是不同物理卡对，下一轮互换以检查位置效应。汇总对配对省时取中位数。P95 对每组全部正式请求用 nearest rank 计算，单请求组样本量小。
4. [summary.csv](results/summary.csv) 保留两次换卡结果、最差及最好单对、首 token 及完整输出一致数。[pairs.csv](results/pairs.csv) 记录每对 TTFT。[requests.csv](results/requests.csv) 是逐请求数据。多次重复同一组输入，不能当作独立用户样本或生产 SLA。
5. 这里的 `async` 表示读取策略。四组实验的 vLLM 请求调度都开启异步。被放弃的错配预取可能进入设计内的缓冲读取，日志中的 I/O 异常回退检查不统计这种主动绕行。

## 正确性与压力测试

```bash
(cd "$FLASH_TREE" && python -m pytest --timeout=240 --tb=short -q tests/models/qwen4_exp/test_ple.py)
(cd "$FLASH_TREE" && python -m pytest --timeout=240 --tb=short -q tests/v1/kv_offload/tiering/test_fs_tier.py)
(cd "$KIT" && bash faults.sh "$FLASH_TREE")
(cd "$KIT" && PYTHONPATH="$FLASH_TREE" python stress.py)
mkdir "$ROOT/diagnose"
cp "$KIT"/../evidence/repro/{probes.py,native_probe.py,audit_probe.py,auditreport2.py,long11.py,quality11.py,settings.json,plan.json,forced_tokens.json} "$ROOT/diagnose/"
cd "$ROOT/diagnose"
export CUDA_VISIBLE_DEVICES=4,5
bash "$KIT/accuracy.sh"
# 真实文本须另行提供。保持 18 篇、76782 个目标 token，格式为含 id、ids 的对象数组。
export PLE_CORPUS=/absolute/path/to/corpus.json
export VLLM_USE_BREAKABLE_CUDAGRAPH=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENABLE_V1_MULTIPROCESSING=0 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
for arm in base p28; do
  PYTHONPATH="$PWD/native_probe_$arm:$PWD" python -u quality11.py "real_$arm" "$arm"
done
python "$KIT/check_quality.py" .
```

诊断用同样的受控 Top-K 顺序和同步调度检查行字节、logits 和生成结果。质量脚本使用单独的 2048 预算。它们与原生 QSA 性能测试分开，不能由此断言原生 QSA 逐位相同。文本只留哈希和每篇统计，不分发语料、权重或密钥。

[faults.cpp](faults.cpp) 通过独立测试接口注入线程创建失败、io_setup 失败、部分提交、完成错误和短读。它不操作磁盘。[stress.py](stress.py) 用真实 O_DIRECT、4 个并发调用者检查截断后恢复、结果字节和资源数量。两类测试分开解释。所有诊断插桩仅作用于副本。


### 复查 #66941 对照的正确性

运行完性能脚本后，保留独立的 port 模型副本。以下检查在另一目录进行，会生成自己的探针。原生服务使用异步调度，诊断改用同步调度和受控 QSA 排序，还原同输入、同调度时的结果。它不代表所有 HTTP 请求在线程争抢下都得到同一批次或输出。

```bash
export PORT_TREE="$ROOT/run/port"
mkdir "$ROOT/cross"
(cd "$ROOT/cross" && bash "$KIT/port_check.sh")
```

`cross` 子目录中的 `stable_base` 指 #66941 原版，`stable_p28` 指 #66941 加整块命中重排。日志中 device 为 0 代表这套探针没有采设备端哈希。

### 复查异步调度混合请求

单独核对并发提交时出现首 token 差异的负载。沿用 `--async-scheduling` 对应的引擎配置，固定输入顺序，分别在同一候选源码的异步直读和后台重排模式执行 2、4、8 请求三批，共 14 条请求。受控 QSA 诊断只能判断相同调度下的数据一致性。原生 HTTP 还存在到达顺序、分块、批形状和 QSA 等变量，不能把差异全部归因于某一个算子。

```bash
mkdir "$ROOT/ordered"
(cd "$ROOT/ordered" && CUDA_VISIBLE_DEVICES=0,1 bash "$KIT/ordered.sh")
```

[测试入口](ordered.sh) · [诊断配置](ordered.py)。`ordered` 子目录中的 `stable_base` 指本补丁 `async`，`stable_p28` 指本补丁 `packed`。

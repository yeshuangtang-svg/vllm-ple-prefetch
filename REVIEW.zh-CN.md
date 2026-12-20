# 提交前的代码审阅导读

建议标题 `[Perf][Qwen4Exp] Move disk-backed PLE row gathering off the critical path`

[中文结果](README.md) · [英文正文](PR_BODY.md) · [上游候选](p28-main.patch) · [测试指南](validation/README.md)

## 先核对第一张主表

[最终同卡验收](acceptance/README.md) 在同卡、同配置、统一异步调度下比较官方 main、完整 #66941、本补丁 `packed`。第四个服务模式 `async` 用于识别重排本身的贡献。128K 冷页相对 #66941 省时 21.39%，相对 `async` 省时 5.86%。旧实验的 23.63% 来自对 #66941 的实验移植。务必分别标注。审阅时还要检查 16K 首 token 差异、8 并发 P95 和重复请求的磁盘读量。

## 维护者需要判断的设计问题

上游 [#66464](https://github.com/vllm-project/vllm/pull/66464) 提供批量直读思路，[#66941](https://github.com/vllm-project/vllm/pull/66941) 把下一块的读取移到后台。本补丁进一步把恢复 token 顺序的工作移到 CPU 后台线程，推理线程核验实际行号后复用。

- **待提交代码**为 [p28-main.patch](p28-main.patch)，基于 vLLM main `0de17f47` 独立实现。对照 `async`（仅预取）与 `packed`（预取加后台重排）时，两者都使用补丁提供的 Linux AIO 直读器。
- **仅用于实验**的 [port.py](validation/port.py) 在 #66941 原版 `781b1a78` 上增加整块命中重排，沿用其 io_uring 读取器。该脚本不随上游补丁提交。
- **历史端到端结果**来自 [旧补丁](evidence/previous-p28.patch) 与 main `28813522`、#66941 原版的同步调度对照。评审当前补丁的重排增益时，请看本轮 `async` 对 `packed` 的结果。

Linux AIO 和 io_uring 都是读盘接口。维护者需要判断是否复用上游的读取接口，以减少独立维护第二套直读器的成本。

| 文件 | 责任与风险 |
|---|---|
| `vllm/config/engram.py` | 两个独立开关，均默认关闭。只有磁盘卸载且 CUDA 才能启用 |
| `vllm/models/qwen4_exp/nvidia/model_state.py` | 仅在对应模型启用时从 CPU 调度元数据构造预测，不改通用调度器 |
| `…/ple_prefetch.py` | 已知 token、上下文和偏移映射。工作线程持有独立输入快照和表引用。完成后核对行号，再复制或按 ID 补读 |
| `…/ngram_embedding.py` | 文件绑定、O_DIRECT、读失败整面回退和 host 暂存。错配未完成时避开正在占用的进程内直读器 |
| `csrc/ple_aio.cpp` | 排序及长度检查、4096 字节对齐、页合并、线程池、错误时清理未完成 I/O。每行最多 4096 字节 |
| `CMakeLists.txt`、`csrc/fs_io.cpp` | 接入已有文件系统扩展，Linux 条件编译 |
| `tests/models/qwen4_exp/test_ple.py`、`docs/features/engram.md` | 覆盖预测错配、取消、截断、回退和配置要求，说明 CPU 内存代价及使用限制 |

## 取消与恢复

上版在预取已运行时调用 `Future.exception()` 或 `result()`，即使下一批无关，也可能在旧任务上等待。新版取消尚未开始的任务，对正在运行的失效任务保留一个引用，待它完成后再接受新预测。失效读取不会覆盖当前请求的暂存。仍匹配的预测可以等待真实 I/O，内核挂起或设备整体拥塞不在本次修复保证范围内。

[之前的失败](validation/results/before.txt) · [修订后](validation/results/after.txt) · [定向测试](validation/results/quicktest.txt) · [文件系统回归](validation/results/fstest.txt) · [pre-commit](validation/results/lint2.log)

用同一棵 main 源码分别应用旧补丁和新补丁，在两棵源码树使用相同的候选版测试文件。旧树这项 Python 行为对照复用了新编译的扩展。运行命令如下。

```bash
python -m pytest --timeout=60 --tb=short -q tests/models/qwen4_exp/test_ple.py -k does_not_wait_for_obsolete_io
```

## 上游审阅与复现

[上游 PR #75914](https://github.com/vllm-project/vllm/pull/75914) 的提交 [`d2bdd1e`](https://github.com/vllm-project/vllm/commit/d2bdd1e08c138ca69938d6040d21c26886e85ea8) 基于 `4ad0b86`。本目录的中英文草稿记录提交前的讨论，实际正文和上游检查状态以上游 PR 为准。

公开快照保留[配对计时](acceptance/results/pairs.csv)、[复现说明](acceptance/README.md)和[正确性记录](validation/README.md)。性能数据来自前述 `0de17f47` 基线。混合请求的延迟波动和原生 QSA 的输出差异仍需关注。

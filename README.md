# vLLM PLE 预取与后台重排

[**vLLM Draft PR #75914**](https://github.com/vllm-project/vllm/pull/75914) · [查看 9 个文件的改动](https://github.com/vllm-project/vllm/pull/75914/files) · [完整实验表](EXPERIMENTS.md) · [复现指南](acceptance/README.md) · [历史实验](history/README.md)

Qwen4-35B-A3B 的 BF16 PLE 权重表约占 **38.15 GiB**。把表放到 SSD 上可以节省显存，但处理长提示时，CPU 每一块都要读出权重，再按模型需要的顺序排列。**我们让 CPU 在 GPU 计算当前块时，提前读好下一块的权重并排好顺序。**

在双 A800、BF16、TP=2、本地 NVMe 的 128K 冷页单请求测试中，首 token 延迟（TTFT）从官方 main 的 **13.39 秒**、原版 #66941 的 **7.24 秒**降到 **5.70 秒**。固定读取后端和预取策略，单独把重排移到后台，配对省时 **5.86%**。短提示和混合并发需要单独评估。

## 为什么读完 SSD 还要重排？

假设模型按 token 和 head 的顺序需要第 `[7, 3, 7, 9]` 行。第 7 行用到两次，磁盘只需读三行。为了让 GPU 拿到正确输入，CPU 仍要恢复原始顺序并补上重复行。

```text
模型请求的行号     7    3    7    9
SSD 去重读取      W3   W7   W9
交给 GPU 的权重   W7   W3   W7   W9
```

![三种实现的工作分配。官方 main 在推理线程读取和重排，原版 #66941 在后台读取，本补丁还在后台重排。](figures/workflow.svg)

[官方 main](https://github.com/vllm-project/vllm/blob/0de17f47d85b047f4180db3d5ef06b12ae884fb5/vllm/models/qwen4_exp/nvidia/ngram_embedding.py) 按需缓冲读取。[#66464](https://github.com/vllm-project/vllm/pull/66464) 提出批量直读，[#66941](https://github.com/vllm-project/vllm/pull/66941) 用 io_uring 在后台预取。**看图中的绿色方框**，#66941 的 CPU 推理线程仍需重排。本补丁用 Linux AIO 直读，开启 `packed` 后，CPU 后台线程也承担重排。Linux AIO 和 io_uring 都是 Linux 的异步读取接口。

### 如果下一轮调度变了呢？

1. **只预取已知输入。** Prefill 的提示 token 已知。CPU 根据调度进度确定下一块的位置，GPU 沿用模型的哈希计算得到权重行号。纯 Decode 和带草稿 token 的步骤跳过预测。
2. **核对实际行号再复用。** 完全命中就按权重平面连续复制。部分命中时，先复制核验过的前缀或后缀，其余按行号匹配，补读缺行。
3. **失效时避免阻塞。** 若旧任务还未完成且与当前请求无关，推理线程不等它，改走缓冲读取。直读出错时按权重平面重试，实际权重行被截断仍会报错。

[预取与匹配逻辑](https://github.com/yeshuangtang-svg/vllm/blob/d2bdd1e08c138ca69938d6040d21c26886e85ea8/vllm/models/qwen4_exp/nvidia/ple_prefetch.py) · [模型接入](https://github.com/yeshuangtang-svg/vllm/blob/d2bdd1e08c138ca69938d6040d21c26886e85ea8/vllm/models/qwen4_exp/nvidia/ngram_embedding.py) · [Linux AIO 读取器](https://github.com/yeshuangtang-svg/vllm/blob/d2bdd1e08c138ca69938d6040d21c26886e85ea8/csrc/ple_aio.cpp) · [相关 RFC #66467](https://github.com/vllm-project/vllm/issues/66467)

## 整套方案比两个参考实现快多少？

![128K 冷页首 token 延迟。官方 main 13.39 秒，原版 #66941 7.24 秒，本补丁仅预取 6.05 秒，预取加后台重排 5.70 秒。](figures/latency.svg)

每组都开启 **vLLM 异步请求调度**。下表对比实测时的官方 main（`0de17f47`）、完整原版 #66941（`781b1a78`，启用 io_uring 和重叠读取）及本补丁的 `packed` 模式。单位为毫秒，越低越好。

| 输入 | 官方 main (ms) | #66941 原版 (ms) | 本补丁 `packed` (ms) | 相对 main 省时 | 相对 #66941 省时 |
|---|---:|---:|---:|---:|---:|
| 2K | 247.6 | 181.4 | 177.4 | 28.45% | 1.27% |
| 8K | 869.7 | 628.2 | 613.9 | 29.75% | 2.26% |
| 16K | 1717.5 | 1050.6 | 937.2 | 45.55% | 10.72% |
| 32K | 3416.3 | 1904.1 | 1588.1 | 53.57% | 16.30% |
| 64K | 6806.8 | 3644.9 | 2925.0 | 57.05% | 19.82% |
| 128K | 13387.5 | 7237.6 | 5702.3 | 57.43% | 21.39% |

32K、64K、128K 下，分别与两个参考实现配对，**每个长度、每个对照均为 18/18 组更快**。128K 对 #66941 的配对省时为 21.39%，95% 自助法区间为 20.59%～22.03%。

> 表中延迟是 18 次测量的中位数。省时先在每对中计算 `100% × (1 − packed 耗时 / 对照耗时)`，再取中位数。直接用表中两列相除可能得到不同结果。

## 后台重排本身贡献了多少？

在同一构建内，`async` 和 `packed` 都用 Linux AIO 直读并提前预取一块，**唯一改动是由哪个 CPU 线程重排**。这里的 `async` 是 PLE 配置名，和 vLLM 的异步请求调度是两个开关。

![只切换后台重排，2K 和 8K 的区间跨零。16K、32K、64K、128K 分别省时 2.11%、4.53%、5.45%、5.86%。](figures/packing.svg)

128K 从 **6050.9 ms 降到 5702.3 ms**，配对省时 5.86%（95% 区间 5.68%～6.51%）。这部分已包含在整体收益中，不能与相对 #66941 的 21.39% 相加。

<details>
<summary>展开查看仅预取与后台重排的逐长度结果</summary>

| 输入 | 本补丁仅预取 (ms) | 本补丁预取加重排 (ms) | 相对仅预取省时 | 胜出 |
|---|---:|---:|---:|---:|
| 2K | 179.8 | 177.4 | -0.25% | 8/18 |
| 8K | 613.3 | 613.9 | -0.03% | 9/18 |
| 16K | 962.2 | 937.2 | 2.11% | 18/18 |
| 32K | 1664.3 | 1588.1 | 4.53% | 18/18 |
| 64K | 3090.6 | 2925.0 | 5.45% | 18/18 |
| 128K | 6050.9 | 5702.3 | 5.86% | 18/18 |

此前另做过一次[基于 #66941 的实验移植](validation/README.md)，只加入整块命中重排，仍用其 io_uring 读取器。128K 省时 23.63%（10/10）。这组使用不同实现和实验轮次，未计入上方主表。

</details>

## 哪些场景要谨慎？

| 场景 | 观察与建议 |
|---|---|
| 单块提示 | 每轮预算 8192 token，2K 和 8K 都没有下一块可以准备。重排未显示稳定收益。 |
| 8 个混合长度请求并发 | 冷页下，`packed` 比 `async` 的TTFT 按配对变化率的中位数计算增加 2.88%，只赢 7/18 组。P95 从 1393.4 ms 升至 1453.7 ms，配对省时区间跨零。上线前应按实际并发复测。 |
| 重复读取同一 128K 提示 | 立即重放时，官方 main 的进程读量约 0 MiB，原版 #66941 约 17,415 MiB，本补丁约 17,427 MiB。直读仍访问 SSD，需考虑存储压力。 |
| 主机内存有限 | 8192 token 的 BF16 块每个 rank 额外复制约 32 MiB，另需去重行和索引缓冲。调度变化也可能浪费预取工作。 |

### 正确性边界

- **原生 HTTP Serving 有输出差异。** 128K 冷页首 token 与两个参考实现均为 18/18 一致，完整 8 token 分别为 18/18 和 16/18。16K 首 token 对两者均仅 9/18。未修改的 main 重复运行也有波动，现有数据无法确定唯一原因。
- **固定 QSA 选择顺序的诊断实验**中，`packed` 对 main 的 11/11 续写与 268 组权重行、logits 摘要一致。18 篇真实文本、76,782 个预测位置的 PPL 均为 **2.086331**。补丁未修改 QSA，不能据此推断原生路径逐位等价。
- **回归测试**中，实测版通过 167 项 PLE 测试，官方 main 通过 147 项。两边均跳过 1 项，另有相同的 2 项 RDMA 测试因 A800 不满足 SM89+ 要求失败。文件系统测试 83/83 通过。[原始日志与受控实验](validation/README.md)

## 如何复现？

**先选版本。** [上游 PR 提交 `d2bdd1e`](https://github.com/vllm-project/vllm/commit/d2bdd1e08c138ca69938d6040d21c26886e85ea8) 基于 `4ad0b86`，通过了 20 项 pre-commit 检查。表中数据来自此前在 `0de17f47` 上应用 [实测补丁](p28-main.patch) 的构建（源码树 `076f2ed5`）。尚未在更新后的基线上重跑 GPU 性能测试。

按所选源码完整构建 vLLM，设置 `MODEL` 为本地 checkpoint 路径。下面是启用示例，完整验收参数见[服务启动脚本](acceptance/serve.py)。

```bash
vllm serve "$MODEL" --tensor-parallel-size 2 \
  --engram-config '{"disk_offload":true,"disk_direct_io":true,"disk_prefetch":"packed"}'
```

直读和预取默认都关闭。只测试预取时把 `packed` 换为 `async`，使用原生路径时仅保留 `{"disk_offload":true}`。

**实验口径。** 同一对 A800 80 GB，关闭前缀缓存，原生 QSA，流式贪心输出 8 个 token。每次运行一个服务，轮换启动顺序 3 轮，每种输入每轮预热 2 次、测量 6 次。共 1,296 个正式批次、2,880 个请求、零抢占。冷页指已确认实验文件页不在主机页缓存中，SSD 控制器缓存未受控。结果描述固定输入的延迟，不能直接外推到生产吞吐。

无需 GPU 即可在本仓库根目录复核归档数据和生成图表。

```bash
python -B verify.py
python -B figures/draw.py
```

[验收流程](acceptance/README.md) · [逐对计时](acceptance/results/pairs.csv) · [统计与置信区间](acceptance/results/summary.csv) · [P95 与资源占用](acceptance/results/metrics.csv) · [完整对照与历史结果](EXPERIMENTS.md) · [代码审阅导读](REVIEW.zh-CN.md)

# NInfer 的 V100 SXM2 NVLink P2P 资格认证插件

让 NInfer 的张量并行交换真正走通两块 Tesla V100-SXM2 之间的 NVLink，并且把这件事说清楚。

它以**补丁（overlay）**的形式挂在 `ninfer-all` 上，而不是做成 fork。这样 `ninfer-all` 更新之后
可以重新套用：把补丁打到新提交上，合并掉合不上的部分，重新构建。NInfer 本身没有运行期插件
机制，而补丁这种形态也让改动足够小、便于长期跟随：

- 新增 1 个核心模块 `src/core/nvlink_mesh.{h,cpp}`
- 修改 8 个文件
- 新增 1 个测试 `tests/test_nvlink_mesh.cpp`

## 它解决什么

NInfer 原本就能在两张卡之间打开 peer 通道，但它**说不清这条通道走的是哪种互联**，而且只要宿主
的 IOMMU 翻译了卡的 DMA 就直接拒绝这一对卡 —— 包括两卡之间明明有活跃 NVLink 的场合。NVLink 是
卡内部的互联，它的数据根本不经过宿主 IOMMU。

这一层做了三件事：

1. **从驱动自己的状态来判定链路。** 运行期 dlopen NVML，读取"哪些 link 是启用的、每个 link
   连到哪张卡的真实 PCI 端点"，判据是驱动报告的拓扑，而不是一个"声称支持"的 capability 位
   （`src/core/nvlink_mesh.h`）。
2. **对有 NVLink 的卡对解除 IOMMU 拒绝。** IOMMU group 是卡的 PCIe 通路；NVLink 是卡内互联。
   走 NVLink 的卡对不受"翻译 PCIe DMA 的域"约束。GeForce 的 BAR1 规则**不**解除：驱动的 peer
   映射覆盖的是卡的 BAR1，与两卡之间的链路无关。功能探针（内核跨卡写/读 + copy engine 校验）
   仍然是最终兜底。
3. **在启动日志里把路由说清楚。**
   - `peer access: every pair of devices reads peer memory over NVLink: 6 active NVLinks (NVLink 2)`
   - `peer access: every pair of devices reads peer memory over PCIe: no active NVLink between every pair of cards`
   - NVML 是可选的：没有 NVML 的机器保持保守结论，照常启动。

在两块 V100-SXM2-16GB（`nvidia-smi nvlink -s` 显示每卡 6 条 link、每条 25.781 GB/s）上实测：

```
INFO  engine | peer access: every pair of devices reads peer memory over NVLink: 6 active NVLinks (NVLink 2)
INFO  engine | tensor-parallel exchange, 2 ranks, measured at startup: peer-write words to 32 KiB
      (4.7 us), peer-read whole to 2.25 MiB (27.8 us), peer-read scatter to 25 MiB (174.6 us)
```

引擎自己测出来的交换带宽就是"字节确实走的是 NVLink"的证据：25 MiB 用 174.1 µs，即 **150 GB/s**；
同一个交换走宿主内存中转需要 3191 µs（8.2 GB/s）。PCIe 3.0 x16 单向大约 12.5 GB/s，所以这
150 GB/s 不可能是走宿主总线的。

## 它不做什么

它**不改动**张量并行传输机制本身。在同一对卡上实测（Bonsai 2 27B，TP2，2K 上下文解 128 token）：

| transport | decode tok/s | 小交换 | 中交换 | 大交换 |
|---|---:|---:|---:|---:|
| auto | 93.6 | 4.1 µs | 25.6 µs | 174.6 µs |
| host | 85.4 | 12.5 µs | 55.3 µs | 3191 µs |
| peer-write | 89.2 | 4.7 µs | 26.1 µs | 209.5 µs |
| peer-read | 93.5 | — | 25.6 µs | 173.6 µs |

**整个 transport 的选择只值 9.6%**，尽管最大交换在 NVLink 上快了 18 倍。换句话说：限制
NInfer 在这对卡上 decode 的不是链路。

这一点还有两个独立证据：

- **TP1 与 TP2 对比**：TP2 的 prefill 反而快 25%（1330 vs 1061 tok/s），decode 基本持平 —— 张量
  并行本身是划算的，没有卡在通信上。
- **nsys 剖析**（同一工作负载）：张量并行集合通信只占 GPU kernel 时间的 **2%**（reduce 1.4%、
  gather 0.6%、words 0.1%）；但 GPU 忙碌率 ninfer-all 只有 **29%**、v100xN 有 **83%**。

差距在 **SM70 的 NVFP4 解码内核栈**：ninfer-all 的 fused small-T 路径（`small_project_kernel`、
`nvfp4_kernel`）占它 decode kernel 时间的约 50%、每轮 65 次启动，而 v100xN 用的是另一套
NVFP4 打包 + 大块 CUTLASS GEMM 的写法。这是另一个规模的移植工作，本插件没有包含。

## Prefill：2k tok/s 的天花板在哪里

这一层附带把上游
[tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN) v0.2.2 的两个结论用上了。

**天花板是 V100 的 FP16 张量核，不是链路。** V100（SM70）没有 FP4 / FP8 张量核，NVFP4 权重必须
先物化成 FP16 才能喂给张量核，于是 prefill 实际跑在 FP16 速率上：

```
2 × 27e9 × 2055 tok/s ≈ 111 TFLOPS   vs   V100-SXM2 FP16 峰值 125 TFLOPS  →  89%
```

链路的账：一次 row-parallel 交换带 52 MB，一个 1920-token chunk 就是 6.7 GB —— 走 NVLink 按
150 GB/s 算是 45 ms，走宿主内存中转是 817 ms。前者只占 chunk 时间的 3.6%，而且这对卡**本来
就走 NVLink**。

**可用的杠杆是 prefill chunk 大小。** 上游 v0.2.2 把单卡 85K 冷 prefill 从 374.5 提到 939.0
tok/s，靠的是把 chunk 从 128 提到 1280（NVFP4→FP16 的权重物化是**按 chunk**做的，chunk 越大摊
薄越多），并把 FP16 权重分带成 48 MiB 一段。

在 ninfer-all 上实测（同一 QUASAR NVFP4 27B、两张 V100-SXM2、int8 G64 KV、冷提示、无缓存复用）：

| `--prefill-chunk` | 14,881 token 提示 | 81,121 token 提示 |
|---|---:|---:|
| 1,024（默认） | 932 tok/s | 666 tok/s |
| 2,560 | 1,123 tok/s | 811 tok/s |
| 5,120 | **1,367 tok/s** | **991 tok/s** |
| 8,192 | 起不来：workspace 预留超过 16 GB 卡上权重之外剩下的空间 | |

**这个模型在这对卡上用 `--prefill-chunk 5120`**：81,121 token 提示比默认快 **+49%**。
8,192 装不下，所以 5,120 是本机上限。

本插件把 FP16 权重分带从 32 MiB 改成上游的 **48 MiB**（`src/ops/linear/sm70/sm70_gemm.h`），
在 81,121 token 提示上值 +2.6%（991 vs 965 tok/s）。

## /metrics：看板要采集的参数

服务端在 Prometheus 文本格式下应答 `GET /metrics`，主端口和 `--stats-port` 都有。速率取自引擎的
**实时**计数器，所以长请求进行中速率也在动，而不是请求结束才跳一下：

| series | 含义 |
|---|---|
| `llamacpp:prompt_tokens_seconds` | prefill 吞吐（tok/s，不含复用的前缀 token） |
| `llamacpp:predicted_tokens_seconds` | decode 吞吐（tok/s，按提交的 token 算） |
| `llamacpp:prompt_tokens_total`、`llamacpp:prompt_seconds_total` | 上面的速率背后的计数器 |
| `llamacpp:tokens_predicted_total`、`llamacpp:tokens_predicted_seconds_total` | decode 速率的计数器 |
| `llamacpp:n_decode_total`、`llamacpp:n_busy_slots_per_decode` | decode 轮数与每轮的并发请求数 |
| `llamacpp:kv_cache_usage_ratio`、`llamacpp:kv_cache_tokens` | 设备 KV cache 占用 |
| `llamacpp:requests_processing`、`llamacpp:requests_deferred` | 执行中的请求与排队等待的请求 |
| `ninfer:draft_tokens_total`、`ninfer:draft_accepted_tokens_total` | 投机解码的草稿数与接受数 |
| `ninfer:nvlink_active`、`ninfer:nvlink_links`、`ninfer:nvlink_version` | 两卡之间的互联（NVLink）状态 |
| `ninfer:tensor_parallel_route{route="..."}` | 引擎启动时实测的张量并行交换路由 |

`llamacpp:` 前缀沿用 llama.cpp 的命名，所以按 llama.cpp 做的看板**不用改**就能读这台服务器。
`ninfer:tensor_parallel_route` 与 `ninfer:nvlink_*` 是本插件加的：它们告诉看板上面那些速率
是在哪条路由上产生的。

## 怎么用

```bash
git clone https://github.com/mizuno1982/ninfer-all-nvlink.git
cd ninfer-all-nvlink
git clone https://github.com/iamwavecut/ninfer-all.git
NINFER_ALL_SRC=$PWD/../ninfer-all ./apply-and-build.sh
```

把 overlay 套到旁边的 NInfer checkout 上，并构建 `sm_70` 镜像 `ninfer-all:sm70`。

## ninfer-all 更新之后怎么重新套用

```bash
./apply-and-build.sh                 # 在补丁所基于的提交上构建
./apply-and-build.sh origin/master   # 套到更新后的 ninfer-all 上
./apply-and-build.sh origin/master ninfer-all:sm70-next
```

`apply-and-build.sh` 用 `git apply -3`（三方合并）打补丁，然后用 `Dockerfile.sm70` 构建
`sm_70` 镜像。冲突会被报出来并留给人工判断：补丁动到 `src/core/device.cu`、
`src/core/peer_preflight.*`、`src/core/device.h`、`src/runtime/engine/engine.cpp`、
`src/runtime/engine/engine_core.h`、`src/serve/serve_metrics.cpp`、
`include/ninfer/observability/snapshot.h`、`src/ops/linear/sm70/sm70_gemm.h` 和测试列表，
上游如果重写了同样的行，手工收尾比硬套更靠得住。

`BUILD_JOBS` 决定编译并行度（默认 16），`NINFER_ALL_SRC` 指定要用的 NInfer checkout
（默认 `/data/build/ninfer-all`）。

## 持续校验

这个 overlay 是挂在一个会动的上游上的，所以本仓库自己会检查它还能不能继续打上去。
`.github/workflows/verify.yml` 每次 push 以及每周运行：

- **补丁能打到 ninfer-all master** —— 最关键的一项。上游改动只是挪了行，三方合并会自动带过去；
  真冲突会在这里失败，而不是等谁下次构建时才炸。
- **核心层（`ninfer_core_device`）能为 sm_70 编过**，并且本插件自带的测试能编过、跑过。
- **整个 sm_70 引擎能构建**（手动触发与每周），也就是出镜像用的那一套。

CI 挂了就是重新对齐 overlay 的信号：把补丁的 hunk 挪到新树上、重建，然后在这里提 PR。

## 文件

| 文件 | 内容 |
|---|---|
| `ninfer-all-nvlink.patch` | 相对 `ninfer-all` 的增量，`git apply -3` 能吃的格式 |
| `apply-and-build.sh` | 打补丁并构建 `sm_70` 镜像 |
| `src/core/nvlink_mesh.h`、`src/core/nvlink_mesh.cpp` | 新增的核心模块，方便直接读 |
| `tests/test_nvlink_mesh.cpp` | 新增的测试 |
| `.github/workflows/verify.yml` | 上面那些校验 |

## 许可

Apache-2.0，与 [ninfer-all](https://github.com/iamwavecut/ninfer-all) 一致。
署名见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。

## 致谢

NVLink 资格认证的做法来自兄弟引擎
[tuxKOH/ninfer-v100xN](https://github.com/tuxKOH/ninfer-v100xN)：它确立了"活跃 NVLink 网格不经过
宿主 IOMMU"这一点，并主张从 link 自身的远端 PCI 端点来判定，而不是相信一个 advertised 的
capability 位。本插件在 ninfer-all 的结构里重新实现了这一判定，并保留了 ninfer-all 本来就
更强的那个功能探针（内核跨卡写 + 读 + copy engine 三重校验，而不只是拷贝一段字节比对）。

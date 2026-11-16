# M2 上的 Clef ANE 探查（2026-11-15）

**问题**：M2（`applegpu_g14g`）能不能把 Clef 的 MLP 切到 Neural Engine 上跑？如果不行，是哪个算子不支持？

**结论（本轮修正）**：

1. **算子层面没有阻断。** 当前 `main` 的 neuron 程序一共 38 个运行时算子（`conv` 7、`mul` 7、
   `reduce_max` 4、`real_div` 4、`maximum` 4、`add` 4、`abs` 4、`tanh` 2、`split` 1、`identity` 1），
   在 M2 上的 plan 检查全部报 `preferred=NeuralEngine`、`supported=[Cpu+Gpu+NeuralEngine]`。
2. **成本在 Core ML 的 compute-plan 检查。** M2 上约 **75 s/层**（首层约 120 s），32 层加载约
   **32 分钟**；column 切分此前实测 28.9 分钟。默认计划超时 60 s 会直接失败。
3. 之前记录的"neuron 切分被 admission 拒绝（`runtime operation is not ANE-preferred and supported`）"
   来自**展示分支的旧版程序**；`main` 重做后的程序不再复现该错误。以当前代码为准：M2 的问题是
   加载成本与请求开销，不是算子支持。

因此 M2 仍只启用 GPU 组合。结论从"ANE 不支持"更正为"ANE 能用，但要付分钟级的 plan 检查成本"。

## 背景

| 组合 | 目标 | GPU 份额 | ANE 份额 |
| --- | --- | --- | --- |
| 列切分（#147） | M1 Pro `applegpu_g13s` | 前 6656 列 | 其余 5632 列，per-row INT8 |
| 神经元切分（#148） | M4 `applegpu_g16g` | 5408 个神经元 | 5632 INT8 + 1248 FP16 |

M2 的 ANE 本身能算 Clef 形状的 int8 卷积：`doc/coreml-ane.md` 记录过同一形状（layer 0
`[12288, 4096]`、int8 per-channel、T=512）在 M2 上 7.63 TF/s。所以问题从来不是吞吐。

## 方法

- 驱动：`crates/apxinf-model/examples/clef_decision_index`（`--features coreml`），
  通过 `APXINF_CLEF_VARIANT=gpu-ane-neurons` 设 `LoadOptions::model_variant`；
  `main` 的 `metal_clef` 不读 `APXINF_CLEF_COMPOSITION`（那是展示分支的旋钮），只认
  `LoadOptions`。
- 计划超时：`APXINF_COREML_PLAN_TIMEOUT_S`（1–900，默认 60；超出范围回落到 60）。
- 放置明细：`APXINF_CLEF_PLAN_TRACE=1` 打印每个运行时算子的 preferred/supported 设备。
- 每次实验使用全新 `APXINF_COREML_CACHE`，`APXINF_CLEF_PLACEMENT_RETRIES=1`。
- 机器：M2 Air 16 GB、macOS 27.0.1；权重 `clef-flash-4bit`。

## 结果

### 算子级：38/38 可用

`APXINF_CLEF_PLAN_TRACE=1` 在第一层 plan 到达时输出（每层都是同一份程序）：

| 算子 | 个数 | preferred | supported |
| --- | ---: | --- | --- |
| `conv` | 7 | NeuralEngine | Cpu+Gpu+NeuralEngine |
| `mul` | 7 | NeuralEngine | Cpu+Gpu+NeuralEngine |
| `reduce_max` | 4 | NeuralEngine | Cpu+Gpu+NeuralEngine |
| `real_div` | 4 | NeuralEngine | Cpu+Gpu+NeuralEngine |
| `maximum` | 4 | NeuralEngine | Cpu+Gpu+NeuralEngine |
| `add` | 4 | NeuralEngine | Cpu+Gpu+NeuralEngine |
| `abs` | 4 | NeuralEngine | Cpu+Gpu+NeuralEngine |
| `tanh` | 2 | NeuralEngine | Cpu+Gpu+NeuralEngine |
| `split` | 1 | NeuralEngine | Cpu+Gpu+NeuralEngine |
| `identity` | 1 | NeuralEngine | Cpu+Gpu+NeuralEngine |

其余 60 个算子是 `const` / `constexpr_blockwise_shift_scale` 之类的权重物化行，不算运行时放置。

### 加载成本：约 75 s/层

同一进程连续观察（plan 超时 900 s，缓存目录每层写入一个 `.mlmodelc`）：

| 时间 | 已完成层的 plan 检查 |
| ---: | ---: |
| 120 s | 1 |
| 180 s | 2 |
| 240 s | 3 |
| 300 s | 4 |
| 360 s | 5 |
| 420 s | 5 |
| 480 s | 6 |
| 540 s | 7 |
| 600 s | 8 |

首层约 120 s（含进程启动与权重准备），之后约 60–75 s/层，外推 32 层约 32 分钟。feed 全新缓存时
编译另外计时，但 plan 检查在每次加载都重跑（暖缓存重启 6 分钟仍未 `ready`，见下）。

### column 切分对照（此前实测）

| 项 | 结果 |
| --- | --- |
| 加载 | `load_ms` 1,733,160 ms（28.9 分钟，≈54 s/层） |
| 请求延迟 | 94.4 / 48.1 / 29.7 s（同一请求连续三次） |
| 数值 | `noul` 0.0228898；GPU 组合 0.0224571；`max abs(Δp)=0.00043`（gate 0.035，通过） |
| GPU 组合（同请求，暖机） | `load_ms` 3,853 ms；请求 5,554 ms |
| 暖缓存重启 | 32 个 `.mlmodelc` 已编译，6 分钟后仍未 `ready` |

### 为什么之前会得出"算子不支持"

展示分支（`showcase/clef-vision`）里的 neuron 程序是 #148 的早期实现，程序里含 M2 ANE 不接受
的算子/编码组合，admission 直接拒绝。`main` 的 `metal_clef/ane.rs` 已经重做过（conv + tanh/SiLU
+ reduce_max 归一化 + split + identity，权重全部 per-channel INT8），同一套算子 M2 全部接受。
**旧结论不能继续用于当前代码。**

## 判断

- M2 的 ANE 可以吃下这套程序，但一次加载要半小时、每次请求在 column 切分上是 30–94 s
  （GPU 组合 5.5 s）。对交互式 demo 没有意义。
- 想让它变成可选项，需要先解决 plan 检查的摊销（例如把 placement facts 持久化，或把多层
  合并进一个程序），而不是换编码或换算子。
- 现有资格列表不变：M2 只启用 GPU 组合。

## 复现

```sh
# 算子级放置明细（第一层 plan 到达即打印）
APXINF_COREML_PLAN_TIMEOUT_S=900 APXINF_CLEF_PLAN_TRACE=1 \
APXINF_CLEF_VARIANT=gpu-ane-neurons \
APXINF_COREML_CACHE=/tmp/m2neu \
  cargo run -p apxinf-model --example clef_decision_index --features coreml -- \
  <clef-flash-4bit> <rows.jsonl> <out.jsonl>
```

## 本轮新增的诊断旋钮（仅环境变量，默认行为不变）

| 变量 | 作用 |
| --- | --- |
| `APXINF_COREML_PLAN_TIMEOUT_S` | plan 检查超时，1–900 秒，默认 60；超出范围回落到 60 |
| `APXINF_CLEF_PLAN_TRACE=1` | 打印每个运行时算子的 preferred/supported 设备 |
| `APXINF_CLEF_VARIANT` | 示例驱动的组合覆盖（`auto`/`reference`/`gpu-ane-columns`/`gpu-ane-neurons`） |
| admission 错误 | 现在会带 op 序号、MIL 算子名、preferred/supported 与输入输出名，便于定位 |

## 配对测量（2026-11-16，`main` 代码，release 驱动）

同一行文本请求（`Is this urgent?`，一个 Noul），GPU 组合 3 次、neuron ANE 组合 3 次：

| 项 | GPU 组合（`auto`） | neuron ANE（`gpu-ane-neurons`） |
| --- | --- | --- |
| 加载 | 12.1 s | **未完成**：32/32 个程序在约 41 分钟内编译完，进程在 `ready` 前退出，stderr 没有错误 |
| 请求 | 16.5 / 7.5 / 8.1 s | — |
| `noul` | 0.0680404（三次一致） | — |
| 峰值内存 | 5.63 GiB | 未到 ready（M1 Pro 上同一组合记录 8.68 GiB） |

## 与 M1 Pro、M4 的对照

| 机器 | 组合 | 加载 | 完整请求 | 判定 |
| --- | --- | --- | --- | --- |
| M1 Pro | GPU + ANE 列切分 | 每层秒级（32 程序） | 2790 ms，对 GPU-only 3603 ms = **1.29×** | KEEP，已资格 |
| M4 | GPU + ANE 神经元 | 93–130 s | 每层 1.1–1.3 ms/512 tok | KEEP，已资格 |
| M2 | GPU + ANE 列切分 | **28.9 min** | 30–94 s，对 GPU 5.5 s | NOT-WORTH |
| M2 | GPU + ANE 神经元 | **> 41 min 仍未 ready** | 未测到 | NOT-WORTH |

结论不变，但依据更硬：M2 的瓶颈不是 ANE 吞吐（单层 7.63 TF/s 的记录仍在
`doc/coreml-ane.md`），而是每层的 Core ML plan 检查/编排成本比 M1 Pro 与 M4 高 1–2 个数量级；
再加上 16 GB 机器上 neuron 组合峰值接近 M1 Pro 的 8.68 GB，可能根本到不了 `ready`。
M2 保持 GPU-only；要重开，先解决 plan 检查的摊销（多层合一的 program 或持久化 placement facts），
并把内存余量算进去。

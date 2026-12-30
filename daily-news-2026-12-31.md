# Codex 技术情报每日动态（2026-12-31）

调研窗口为北京时间 2026-12-30 05:08:16 至 2026-12-31 06:00:29.704362，左开右闭。  
覆盖方向包括 PyTorch、LLVM/MLIR、Triton & TileLang、RISC-V 和 AI 业界。  
信息口径以项目公告、发行说明、技术讨论、代码记录及原创报道为准。时间均为北京时间，性能数据沿用原测试条件。

## 今日要闻

- [OpenSBI 1.10 正式发布，新增 K3 等三个平台，域切换可保留虚拟化状态。](https://github.com/riscv-software-src/opensbi/releases/tag/v1.10)
- [八卡 MI350X 上的 Muse Spark Open 解码测试中，TLX 将批量为 1 时每个输出 token 的耗时从 9.34 毫秒降至 3.59 毫秒，代价是可用 KV 缓存缩小。](https://pytorch.org/blog/faster-muse-spark-open-decoding-on-amd-mi350x-with-tlx-kernels/)
- [算能 CV84X6 推理服务 1.0.0 移除旧 BModel 引擎，语言模型改为直接加载 GGUF。](https://github.com/sophgo/sophon-tools/releases/tag/cv84x6-llm-server-v1.0.0)
- [Bianbu V4.0.10 为 K3 提供 UEFI 经 ACPI 启动的镜像，随附 OpenSBI 1.9，暂未开放在线升级。](https://github.com/spacemit-com/docs-bianbu/commit/a7911c5a19e88a9781343c862a8a9d07a787521a)
- [Clang 具名模块实验在 16 路并行下缩短了约 26% 的构建时间，96 路并行时反而更慢。](https://discourse.llvm.org/t/93352)

## 今日索引

- **一、PyTorch 生态核心动态**　RuyiAI 的 riscv 分支可选用 XNNPACK，Inductor 为分布式融合增加分块顺序检查。
- **二、LLVM/MLIR 最新进展**　Buddy 在 K3 上跑通 LTX-Video 2B，torch-mlir 修正平均池化精度和 NaN 传播。
- **三、Triton & TileLang 技术动态**　TLX 公布八卡解码数据，SGLang 和 vLLM 分别优化 A100 注意力与 XPU 推测解码。
- **四、RISC-V 核心新闻**　OpenSBI 与 Bianbu 更新 K3 支持，RISE 增加 riscv64 推理和模型转换包，香山扩展仿真验证。
- **五、AI 业界重磅**　算能调整推理服务的模型格式，速腾聚创发布 SC1，联想 AI 主机 P7 正式版开售。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[\[XNNPACK\] config\_precisions is ignored for GEMM/Linear partitioning（\[XNNPACK\] GEMM/Linear 分区忽略了 config\_precisions）](https://github.com/pytorch/executorch/issues/27432)

北京时间 2026-12-31 02:57:41｜来源类型 pytorch/executorch 问题报告｜事件状态 作者报告

报告者用 torch.export 导出 FP32 Linear，将 XNNPACK 限定为静态量化后，浮点节点仍被交给该后端。复现指向 GEMMConfig 对支持精度集合的检查。

这会使按精度划分的模型与预期执行路径不符。复现针对作者所用的 ExecuTorch 源码和 PyTorch 2.14.0 CPU 环境，尚不能推及所有算子。

### 1.2 模型 & 技术｜[Allow XNNPACK on riscv64 (opt-in via USE\_XNNPACK=ON)（允许在 riscv64 上使用 XNNPACK（通过 USE\_XNNPACK=ON 选择启用））](https://github.com/RuyiAI-Stack/pytorch/pull/61)

北京时间 2026-12-30 21:05:14｜来源类型 RuyiAI-Stack/pytorch PR｜事件状态 已合并

RuyiAI-Stack 的 PyTorch riscv 分支调整了 CMake 的架构判断，允许 riscv64 单独开启 XNNPACK，并关闭缺少 RISC-V 微内核的 QNNPACK。

此前两个后端被同一条件一起禁用。现在配置阶段可以生成带 RVV 编译参数的目标。XNNPACK 仍默认关闭。PR 提供了交叉配置结果，未给出完整的板端构建与集成测试结论。

### 1.3 模型 & 技术｜[\[Inductor\]\[TP\] Check chunk order before fusing matmul with reduce\_scatter (#211130)（\[Inductor\]\[TP\] 在融合 matmul 与 reduce\_scatter 前检查分块顺序 (#211130)）](https://github.com/pytorch/pytorch/commit/b2060211e6a83ab8967beb7aab5f87717da8aff0)

北京时间 2026-12-30 18:57:08｜来源类型 PyTorch 主干提交｜事件状态 已进入主干

启用微流水线张量并行时，Inductor 现在只在矩阵乘输出按进程组大小等分、且分块按 rank 顺序拼接时执行融合。

原先倒序拼接也能匹配，融合算子会把其他 rank 的结果静默交给当前进程。动态切片无法证明整除时保留原图，因而可能减少融合机会。

### 1.4 模型 & 技术｜[\[Inductor\] Prepare Triton templates for other Triton-based DSLs and CTA clusters (#203221)（\[Inductor\] 为其他基于 Triton 的 DSL 和 CTA 集群准备 Triton 模板 (#203221)）](https://github.com/pytorch/pytorch/commit/5b1512b5378146cec4cf3e3918d0a0b1b0074ba7)

北京时间 2026-12-31 05:28:33｜来源类型 PyTorch 主干提交｜事件状态 已进入主干

Inductor 把依赖 Triton 语言的模板生成逻辑移到可覆写接口，并将 num_ctas 从模板配置传至 AOTI 启动器。

其他 DSL 可以替换代码生成步骤，共享 Jinja 辅助模板。已有模板的行为保持不变，提交未给出新后端的端到端性能。

### 1.5 模型 & 技术｜[\[dispatcher\] Generate METH\_FASTCALL bindings for Python ATen functions and methods (#211306)（\[dispatcher\] 为 Python ATen 函数和方法生成 METH\_FASTCALL 绑定 (#211306)）](https://github.com/pytorch/pytorch/commit/092ed12dd3d20d2e816d32f1a9e6e6118be98099)

北京时间 2026-12-31 03:43:40｜来源类型 PyTorch 主干提交｜事件状态 已进入主干

PyTorch 将生成的 Python ATen 函数和 Tensor 方法绑定切换到 METH_FASTCALL，涉及 1,529 个生成入口和 25 个双下划线方法包装器。

调用方可直接传递参数数组，减少为每次调用构造 Python 容器的需要。自定义 `__torch_function__` 处理器可能观察到空关键字参数变为 None，或收到新建的 args 元组。

### 1.6 模型 & 技术｜[\[Inductor\] Preserve CPU scalars broadcast to a singleton in nested lowerings (#211427)（\[Inductor\] 在嵌套转换中保留广播到单元素的 CPU 标量 (#211427)）](https://github.com/pytorch/pytorch/commit/f451d4e76f46f1dc217f85acc97e4de2096d6d43)

北京时间 2026-12-30 20:27:04｜来源类型 PyTorch 主干提交｜事件状态 已进入主干

单元素 GPU 张量除以零维 CPU 张量时，aten.div 到 prims.div 的嵌套转换会再次处理广播后的标量。新代码检查底层缓冲区并跳过重复拷贝。

标量继续按值传递，避免 Triton 收到一维 CPU 缓冲区地址而启动失败。改动仅覆盖底层仍为零维 CPU 张量的情形。

## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[Experiment Sharing: Converting clang to C++20 Named Modules（实验分享：将 clang 转换为 C++20 具名模块）](https://discourse.llvm.org/t/93352)

北京时间 2026-12-30 15:05:43.461000｜来源类型 LLVM Discourse｜事件状态 实验公开

ChuanqiXu 把 Clang 的大部分头文件改为具名模块接口。与头文件加预编译头相比，16 路并行全量构建从 256.74 秒缩短至 190.03 秒。

在 96 路并行全量构建中，CPU 总时间从 5,819 秒降至 3,453.10 秒，实际耗时却从 112.82 秒增至 122.30 秒。模块依赖限制了并行度。实验分支依赖较新的工具链，尚未解决 GCC 和 MSVC 构建兼容性。

### 2.2 模型 & 技术｜[\[RFC\] Avoid ColdCallSiteThreshold=45 from synthetic static BFI inside wide switch statements without PGO（\[RFC\] 在没有 PGO 的宽 switch 语句内避免合成静态 BFI 触发 ColdCallSiteThreshold=45）](https://discourse.llvm.org/t/93360)

北京时间 2026-12-31 05:41:51.780000｜来源类型 LLVM Discourse｜事件状态 RFC 提出

提案希望避免在缺少剖面数据时，因大型 switch 各分支平分频率而把调用点判为冷点，同时保留显式 cold 标记和真实剖面信息。

LLVM 23.1.5 的 52 路示例中，成本为 75 的辅助函数碰到阈值 45 后未被内联，关掉该相对频率判断后阈值升至 337。处理规则仍在讨论，放宽限制可能使真正低频的分支生成更多代码。

### 2.3 模型 & 技术｜[Coordinating ~100 small compile-time NFC patches (-10% opt -O3 on Rust)（协调约 100 个小型编译时间 NFC 补丁（Rust 上 opt -O3 降低 10%））](https://discourse.llvm.org/t/93358)

北京时间 2026-12-31 04:05:43.041000｜来源类型 LLVM Discourse｜事件状态 基准与提案公开

作者用约百个局部改动跳过不必要的容器分配和遍历。在 Rust 代码生成路径上，opt -O3 和 llc -O3 的用户态指令数分别下降约 10% 和 7.16%。

作者还逐项比较优化后的位码和目标文件，尝试区分省掉的编译工作与输出变化。该数字衡量指令数，不能等同于构建耗时降幅。整组改动仍在协调提交。

### 2.4 模型 & 技术｜[Experience report: Building clang and lld with ftlc（经验报告：用 ftlc 构建 clang 和 lld）](https://discourse.llvm.org/t/93344)

北京时间 2026-12-30 09:31:15.452000｜来源类型 LLVM Discourse｜事件状态 实验公开

thakis 在 Apple Silicon MacBook Pro 上用修改过的 ftlc 构建 Clang 和 lld。与用 Clang 构建相比，全量耗时分别从 212 秒降至 133 秒、从 129 秒降至 50 秒。

只改一个 C++ 文件后，lld 的增量构建却从 2.9 秒延长到 30 秒。实验需要同时修改 ftlc 和 LLVM，且单个进程构建 Clang 的峰值内存达 40 GB。

### 2.5 模型 & 技术｜[\[RFC\] ValueBoundsOpInterface: Compute bounds of index values/dyn. dim. sizes（\[RFC\] ValueBoundsOpInterface：计算索引值和动态维度大小的界限）](https://discourse.llvm.org/t/69174/10)

北京时间 2026-12-30 16:08:36.368000｜来源类型 LLVM Discourse｜事件状态 讨论新进展

原提案让操作把索引值和动态维度的约束写入统一集合，再求上下界或等式关系。针对 linalg.index 已有值界支持、整数范围分析仍无法利用的问题，第 10 楼倾向于另行实现 InferIntRangeInterface。

这给下游分析提供了具体的接口选择。如何共享逻辑以减少重复代码仍未确定。

### 2.6 模型 & 技术｜[\[VM\] Narrow integer min/max can select the wrong operand after promotion to i32（\[VM\] 窄整数 min/max 提升到 i32 后可能选错操作数）](https://github.com/iree-org/iree/issues/25591)

北京时间 2026-12-30 21:44:18｜来源类型 iree-org/iree 问题报告｜事件状态 作者报告

IREE 收到复现，字节载入的负数和常量扩展到 i32 时高位可能不同，致使有符号或无符号 min/max 在比较时选错输入。

一旦选错操作数，再扩展输出也无法恢复原值。问题报告涉及 VM 的最小值和最大值运算，需与独立比较指令的修复分开看。

### 2.7 模型 & 技术｜[\[models\]\[tools\] Run LTX-Video 2B with buddy-cli（\[模型\]\[工具\] 用 buddy-cli 运行 LTX-Video 2B）](https://github.com/buddy-compiler/buddy-mlir/pull/1173)

北京时间 2026-12-31 02:02:35｜来源类型 buddy-compiler/buddy-mlir PR｜事件状态 已合并

Buddy 通过 [七阶段导入](https://github.com/buddy-compiler/buddy-mlir/pull/1172) 生成 MLIR 和打包权重，接入 [RVV](https://github.com/buddy-compiler/buddy-mlir/pull/1170) 与 [K3 矩阵引擎](https://github.com/buddy-compiler/buddy-mlir/pull/1171) 内核。buddy-cli 可加载 RAX 包，根据文本或文本加首帧生成 MP4。

在 32 GB K3 上，矩阵引擎以 8 线程、8 步生成 512×288 的 49 帧视频，两种输入分别耗时 54 秒和 55 秒。[离线打包复测](https://github.com/buddy-compiler/buddy-mlir/pull/1174) 也得到相同文件。权重已在页缓存或内存盘中。端到端测试只覆盖 K3 构建，分辨率和帧数编译时固定。

### 2.8 模型 & 技术｜[\[TorchToLinalg\] Accumulate f16 and bf16 average pools in f32（\[TorchToLinalg\] 用 f32 累加 f16 和 bf16 平均池化结果）](https://github.com/llvm/torch-mlir/pull/5001)

北京时间 2026-12-30 20:36:58｜来源类型 llvm/torch-mlir PR｜事件状态 已合并

torch-mlir 将一至三维普通和自适应平均池化的求和、除法提升到 f32，最后转回输入类型。

这可避免四个 60000 的 f16 平均值变成无穷大，也能保留 bf16 窗口中被舍去的小项。f32 和整数路径不变，最终结果仍受输出精度限制。

### 2.9 模型 & 技术｜[\[TorchToLinalg\] Propagate NaN in float aten.minimum and aten.maximum（\[TorchToLinalg\] 在浮点 aten.minimum 和 aten.maximum 中传播 NaN）](https://github.com/llvm/torch-mlir/pull/5007)

北京时间 2026-12-30 15:06:29｜来源类型 llvm/torch-mlir PR｜事件状态 已合并

浮点最小值和最大值改用 arith.minimumf 和 arith.maximumf。任一输入为 NaN 时都会传播 NaN。

旧的比较加选择逻辑在首个输入为 NaN 时会返回第二个值，可能隐藏异常。正负零的排序也可能改变输出符号，整数路径保持原状。

### 2.10 模型 & 技术｜[Infer bounded result shapes for chlo.ragged\_dot and its C++ builder.（为 chlo.ragged\_dot 及其 C++ 构建器推断带界限的结果形状。）](https://github.com/openxla/stablehlo/pull/3116)

北京时间 2026-12-30 06:08:50｜来源类型 openxla/stablehlo PR｜事件状态 已合并

StableHLO 在三种 ragged dot 模式下传递动态维度界限，并让 C++ 构建器从操作数推导结果形状。

调用方不必手写完整结果类型，后续编译阶段也能获取已有的尺寸约束。若结果维度都没有已知界限，输出不会带上界限编码。

### 2.11 模型 & 技术｜[\[VM\] Fix narrow integer comparisons（\[VM\] 修复窄整数比较）](https://github.com/iree-org/iree/pull/25187)

北京时间 2026-12-30 23:12:52｜来源类型 iree-org/iree PR｜事件状态 已合并

IREE 在把 arith.cmpi 转换到 VM 时，先按原位宽规范化两端。有符号排序使用符号扩展，等值和无符号比较使用零扩展。

从内存读出的 i8 值 −4 与常量 −4 不再因高位不同而被判为不等。修复作用于比较指令，不能据此断定所有窄整数运算都已修正。

### 2.12 模型 & 技术｜[\[mlir\]\[quant\] Respect storage signedness for sub-channel zero points（\[mlir\]\[quant\] 子通道零点遵循存储类型的符号属性）](https://github.com/llvm/llvm-project/pull/251607)

北京时间 2026-12-30 21:30:02｜来源类型 llvm/llvm-project PR｜事件状态 已合并

MLIR 在解析和打印子通道量化零点时都读取存储类型的符号属性。

有符号 i8 的负零点曾触发断言，无符号 u8 的 200 也曾被打印成 −56，影响文本往返。回归测试覆盖量化参数的读写，未衡量设备上的量化误差。

### 2.13 模型 & 技术｜[\[midend\]\[VIR\] Vectorize normalizations and run rows on external results in parallel（\[中端\]\[VIR\] 向量化归一化并并行处理外部结果上的各行）](https://github.com/buddy-compiler/buddy-mlir/pull/1187)

北京时间 2026-12-30 17:09:20｜来源类型 buddy-compiler/buddy-mlir PR｜事件状态 已合并

Buddy 把 Linalg 最内层归约转换成 VIR 向量归约，并让外层各行并行执行。沿向量维度步长为零的值改为加载一次后广播。

LTX-Video 的归一化等计算因此可以使用编译器生成的循环。作者用 QEMU 检查了四种向量长度，并在 K3 上验证流水线，其他模型没有重新测量。

## 三、Triton & TileLang 技术动态

### 3.1 重磅｜[Faster Muse Spark Open decoding on AMD MI350X with TLX kernels（利用 TLX 内核在 AMD MI350X 上加速 Muse Spark Open 解码）](https://pytorch.org/blog/faster-muse-spark-open-decoding-on-amd-mi350x-with-tlx-kernels/)

北京时间 2026-12-31 01:00:07｜来源类型 PyTorch 官方博客｜事件状态 基准公开

研究团队在 8 张 MI350X 上用 Triton 扩展 TLX 替换 SGLang 1.0.0 的多组内核。MXFP4 模型采用 TP8/EP8，批量 1 至 8 时，第 1 至 60 层每层只启动一次解码内核。

约 8K 输入、1K 输出，三次运行取中位数。批量为 1 时每个输出 token 的耗时从 9.34 降至 3.59 毫秒，批量为 64 时从 25.38 降至 20.47 毫秒。参考实现加载时每卡权重从 87.4 GB 增至 186.5 GB，KV 缓存容量也从 1,920 万降至 310 万个 token。

### 3.2 模型 & 技术｜[\[CRI\] A DPAS loop runs 2.9x slower when a gathered operand's pointers are advanced after the dot instead of before the load（\[CRI\] 在点积后而非加载前推进聚集操作数的指针时，DPAS 循环慢 2.9 倍）](https://github.com/intel/intel-xpu-backend-for-triton/issues/9421)

北京时间 2026-12-30 16:53:19｜来源类型 intel/intel-xpu-backend-for-triton 问题报告｜事件状态 作者报告

报告者在 CRI 上比较两个 FP16 GEMM 循环。B 矩阵使用聚集加载，把指针递增从加载前移至点积后，默认 GRF 模式下耗时增至约 2.9 倍。

两版都未报告寄存器溢出，显式选择 256 或 512 的 GRF 模式后差距消失。仍待比较编译器生成的汇编，不能把原因归结为某条固定调度规则。

### 3.3 模型 & 技术｜[\[Perf\] attention: Reduce SM80 register spills in Triton extend attention with score\_mod（\[性能\] 注意力：减少带 score\_mod 的 Triton 扩展注意力在 SM80 上的寄存器溢出）](https://github.com/sgl-project/sglang/pull/61868)

北京时间 2026-12-30 20:39:13｜来源类型 sgl-project/sglang PR｜事件状态 已合并

SGLang 调小了注意力计算块并减少每块 warp 数，降低 SM80 上寄存器压力。

变基前在单张 A100 SXM4 80 GB 上用 Inkling-2-Mini、ptxas 13.4.59 测试，32K 输入、并发 1 的首 token 中位耗时从 24.78 秒降至 4.18 秒。这组差异与汇编器版本有关。相同测试使用 12.9.86 时，原始耗时为 4.90 秒。

### 3.4 模型 & 技术｜[\[XPU\]\[SpecDecode\] Enable DFlash2 Triton grouped\_conv and score\_edges kernels on XPU（\[XPU\]\[推测解码\] 在 XPU 上启用 DFlash2 的 Triton grouped\_conv 和 score\_edges 内核）](https://github.com/vllm-project/vllm/pull/72147)

北京时间 2026-12-30 19:36:54｜来源类型 vllm-project/vllm PR｜事件状态 已合并

vLLM 在 Intel XPU 上把 DFlash2 的分组卷积和边打分转交 Triton，替代 Python 循环及 einsum 参考路径。

按 Qwen4-35B-A3B-Dflash2 的形状在 Arc Pro B70 上测算，每步 10 次卷积和 1 次打分合计节省约 468 微秒。结果来自两个内核的微基准，未计入完整推理请求的其他开销。

### 3.5 模型 & 技术｜[\[Perf\] diffusion: Add bit-exact fused Snake/SnakeBeta Triton kernel（\[性能\] 扩散：添加逐位一致的融合 Snake/SnakeBeta Triton 内核）](https://github.com/sgl-project/sglang/pull/59441)

北京时间 2026-12-30 19:50:08｜来源类型 sgl-project/sglang PR｜事件状态 已合并

SGLang 将音频 VAE 的 Snake 和 SnakeBeta 激活合并到单个 Triton 内核，减少逐元素计算时的启动次数和中间张量。

作者在空闲的 NVIDIA L20 上以非 CUDA Graph 模式测得，bfloat16 的单次调用加速为 1.50 至 2.66 倍。逐位一致性针对测试覆盖的数据类型与形状，不能直接换算成整段音频的生成速度。

### 3.6 模型 & 技术｜[\[SGLANG\] Add the missing barrier to the XPU GDN chunk kernel（\[SGLANG\] 为 XPU GDN 分块内核补上缺失的屏障）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9410)

北京时间 2026-12-30 15:25:26｜来源类型 intel/intel-xpu-backend-for-triton PR｜事件状态 已合并

Intel 的 Triton 后端在 SGLang 测试补丁中为分块循环增加同步。相邻块对行的分工不同，曾有 warp 在其他 warp 写完状态前读取下一块数据。

在 Arc B580 上，各组相同输入重复 20 次，加屏障后结果一致。该变更落在 Intel 后端的补丁文件中，未证明 SGLang 所有发行包都已包含修复。

## 四、RISC-V 核心新闻

### 4.1 重磅｜[OpenSBI Version 1.10（OpenSBI 版本 1.10）](https://github.com/riscv-software-src/opensbi/releases/tag/v1.10)

北京时间 2026-12-30 23:29:23｜来源类型 riscv-software-src/opensbi 发行页｜事件状态 正式发布

OpenSBI 新增进迭时空 K3、Metanoia MT2824 和 Anlogic DR1V90 平台支持。固件二进制采用固定的 128 字节头部。

硬件线程与域的分配改为原子操作，切换域时会保留虚拟机监控器和虚拟监督态的状态。RPMI 日志服务驱动仍处于实验阶段，具体板卡使用的固件版本取决于发行镜像。

### 4.2 模型 & 技术｜[docs: add Bianbu V4.0.10 release notes in Chinese and English（文档：添加 Bianbu V4.0.10 中英文发行说明）](https://github.com/spacemit-com/docs-bianbu/commit/a7911c5a19e88a9781343c862a8a9d07a787521a)

北京时间 2026-12-30 17:30:14｜来源类型 进迭时空发行说明｜事件状态 版本说明公开

Bianbu V4.0.10 的 K3 UEFI 支持通过 ACPI 启动，Linux 从 6.18.3 升至 6.18.58，OpenSBI 升至 1.9。

官方提供 [LXQt 和 Minimal 镜像](https://archive.spacemit.com/image/k3/version/bianbu/v4.0.10/)，软件源也新增 NetBird 客户端。截至 12 月 30 日，V4.0.10 尚未开放在线升级，使用 U-Boot 的设备可在线升级至 V4.0.9。

### 4.3 模型 & 技术｜[Release v2026.12.r17（发行版 v2026.12.r17）](https://github.com/OpenXiangShan/NEMU/releases/tag/v2026.12.r17)

北京时间 2026-12-30 19:28:37｜来源类型 OpenXiangShan/NEMU 发行页｜事件状态 正式发布

香山 NEMU 更新 AME 矩阵扩展的状态访问检查和修改跟踪，统一 4 位打包矩阵与缩放矩阵的访存处理。

发行包提供 xs、xs-dual、xs-kmhv2 和 xs-kmhv2-dual 的参考模型及调试共享库，可用于差分验证。这些变化针对模拟器参考行为，不能据此认定硬件实现也有同样变更。

### 4.4 模型 & 技术｜[onnxruntime-genai-core-v0.20.0（onnxruntime-genai-core-v0.20.0）](https://github.com/riseproject-dev/python-wheels/releases/tag/onnxruntime-genai-core-v0.20.0-20261230015128)

北京时间 2026-12-30 09:51:43｜来源类型 RISE Python Wheels｜事件状态 发行包已公开

RISE 在发行页和 [Python 包索引](https://pypi.riseproject.dev/simple/onnxruntime-genai-core/) 公布 onnxruntime_genai_core-0.20.0-py3-none-manylinux_2_39_riscv64.whl。

RISC-V Linux 部署可以直接核对该核心组件的版本和平台标签。该文件仅覆盖 core 包，不能据此确认上层 Python 接口、模型依赖或整套推理服务已经可用。

### 4.5 模型 & 技术｜[onnxsim-v0.8.1（onnxsim-v0.8.1）](https://github.com/riseproject-dev/python-wheels/releases/tag/onnxsim-v0.8.1-20261230135140)

北京时间 2026-12-30 21:51:47｜来源类型 RISE Python Wheels｜事件状态 发行包已公开

RISE 为 ONNX 模型简化工具 onnxsim 0.8.1 发布 riscv64 构建。[索引](https://pypi.riseproject.dev/simple/onnxsim/) 列出 cp311-cp311、cp312-abi3 和 cp314-cp314t 三种组合。

模型转换环境可按 Python 解释器和 ABI 匹配现成的 wheel。三个文件的平台标签均为 manylinux_2_39_riscv64，旧系统还需核对运行库兼容性。

### 4.6 模型 & 技术｜[【开源】SpacemiT K3 纯 C++17 激光雷达 3D 建图与 SLAM：6cm 精度 4.25ms、内存 33MB，附 CPU 缓存与指令实测工具](https://forum.spacemit.com/t/1840)

北京时间 2026-12-31 01:48:00.957000｜来源类型 进迭 RISC-V 论坛｜事件状态 作者公开实测

作者在运行 Bianbu 4.0.8 的 K3 真机上用 8 个 X100 核执行激光雷达与 IMU 建图。室内静止 10 秒、10 Hz、体素边长 6 cm 的点到平面 ICP 测试中，单帧中位耗时 4.25 毫秒，P99 为 6.97 毫秒。

同帖给出的真实 UDP 数据流耗时为每帧 5.52 毫秒，可用于区分两种输入条件下的处理开销。6 cm 指体素尺寸。外部真值轨迹评测和回环检测仍列在后续计划中。

### 4.7 模型 & 技术｜[\[PATCH 0/6\] drivers/perf: riscv: Fix PMU counter restarts after overflow and CPU PM（\[补丁 0/6\] drivers/perf：riscv：修复溢出和 CPU 电源管理后的 PMU 计数器重启）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107813.html)

北京时间 2026-12-30 16:41:54｜来源类型 Linux RISC-V 邮件列表｜事件状态 补丁系列提出

六个补丁重新判断溢出处理和 CPU 电源管理之后哪些计数器需要重启。提案要求等所有回调结束再检查事件状态，并在 SBI 启动失败时保留停止标记。

这样可以避免重新启动已被 perf 限流的事件，或在恢复时误启原本就停下的计数器。该系列依赖前置补丁，邮件描述的是待审方案。

### 4.8 模型 & 技术｜[Barcelona Researchers Press for Sovereign RISC-V Supercomputers（巴塞罗那研究人员呼吁发展自主可控的 RISC-V 超级计算机）](https://www.eetimes.com/barcelona-researchers-press-for-sovereign-risc-v-supercomputers/)

北京时间 2026-12-30 19:03:30｜来源类型 EE Times｜事件状态 报道发布

EE Times 报道了欧洲芯片业对通用服务器 CPU 和专用加速器的路线分歧。巴塞罗那超级计算中心的 Miquel Moretó 主张保留通用 CPU 路线，并介绍了与 Intel Foundry 合作的多年芯片计划。

报道以开源顺序执行、单发射内核 Sargantana 4.0 为例，指出其与 RVA23 的差距还包括向量 LMUL 大于 1 的支持。处理器在会议前已公布，报道中的长期计划尚不能说明服务器已量产或通过完整兼容性验证。

### 4.9 模型 & 技术｜[\[OPERATOR\] Add K3 TCM-resident FP16 FlashAttention and align RV64 extension kernel loops（\[算子\] 添加驻留 K3 TCM 的 FP16 FlashAttention，并对齐 RV64 扩展内核循环）](https://github.com/spacemit-com/spacemit-ep/pull/42)

北京时间 2026-12-30 13:32:10｜来源类型 spacemit-com/spacemit-ep PR｜事件状态 已合并

进迭时空执行后端在完整注意力头放不进紧耦合存储器时，优先尝试分块 FlashAttention，利用 RVV 做 FP32 在线 softmax，避免在共享 DDR 中保存平方规模的分数矩阵。

作者报告 768 分辨率的 Qwen3.5 2B FP16 视觉编码器从 1,654.26 毫秒降至 1,409.14 毫秒。同一改动还对齐了 RV64 热循环，无法将全部收益归给注意力内核。Swin-Small 的耗时略有增加。

### 4.10 模型 & 技术｜[mtmd: sync upstream and add MiniCPM-o 5.5 image chat with SMT GGUF（mtmd：同步上游并使用 SMT GGUF 添加 MiniCPM-o 5.5 图像对话）](https://github.com/spacemit-com/llama.cpp/pull/179)

北京时间 2026-12-30 16:06:46｜来源类型 spacemit-com/llama.cpp PR｜事件状态 已合并

进迭时空的 llama.cpp 分支接入 MiniCPM-o 5.5 图像对话，K3 服务端可直接读取 Q4_K_M 和视觉 F16 文件。

这条加载路径省去了离线 ONNX 导出步骤。变更合入 mtmd-backend 分支，验证未覆盖 K1，也没有完整的上游 CI 矩阵。

### 4.11 模型 & 技术｜[Allow build recipes to obtain their sources from packages（允许构建配方从软件包获取源码）](https://github.com/ruyisdk/ruyi/pull/530)

北京时间 2026-12-30 14:23:22｜来源类型 ruyisdk/ruyi PR｜事件状态 已合并

Ruyi 允许构建配方通过包标识或带校验和、大小的 URL 声明源码归档，并在执行依赖命令前将文件放入共享缓存。

项目还可固定解析源码使用的本地包仓库，在构建报告中保留源文件、大小与校验和。固定源码来源只解决了可追溯性的一部分，工具链和其余输入仍可能影响产物。

### 4.12 模型 & 技术｜[feat(go2): integrate Omni Agent, navigation and mapping into the web console（功能(go2)：将 Omni Agent、导航和建图整合到 Web 控制台）](https://github.com/spacemit-robotics/unitree-go2/pull/27)

北京时间 2026-12-30 16:16:06｜来源类型 spacemit-robotics/unitree-go2 PR｜事件状态 已合并

Go2 控制台支持单独启动无需地图的 Agent，或配合已保存地图开展导航。操作者可查看摄像头与点云，选择并确认目标。

离线建图支持查看进度、取消和重试，录制数据可以保留用于重新建图。导航仍取决于设备本地的地图、标定和场地设置。

### 4.13 模型 & 技术｜[bump(tracertl): add grhsim support（更新 tracertl：添加 grhsim 支持）](https://github.com/OpenXiangShan/XiangShan/pull/7529)

北京时间 2026-12-30 14:24:57｜来源类型 OpenXiangShan/XiangShan PR｜事件状态 已合并

香山 kunminghu-v3 分支接入支持 grhsim 的 TraceRTL，把页表辅助模块中的 DPI-C 调用移出连续赋值，并切换相应 CI 任务。

作者报告本地 TraceRTL 四项测试全部通过，CoreMark 的执行与跟踪两种模拟结果相差约 0.52%。跟踪构建默认不生成波形，测试关闭了依赖 FST 的 fork 路径。这组结果不能外推到芯片实测性能。

### 4.14 模型 & 技术｜[Sync platform configs to UDB/AIA, add AIA/SMP helpers, fix suite defects（将平台配置同步到 UDB/AIA，添加 AIA/SMP 辅助工具，修复套件缺陷）](https://github.com/XUANTIE-RV/damo-rv-priv-ats/pull/46)

北京时间 2026-12-30 09:48:51｜来源类型 XUANTIE-RV/damo-rv-priv-ats PR｜事件状态 已合并

玄铁特权架构测试套件重新生成五种平台配置，新增多核和高级中断架构共享辅助代码，并按用例声明分页模式要求。

不同模拟器可复用 IMSIC 和 APLIC 复位快照入口，减少平台启动逻辑的重复实现。这些启动钩子需要显式启用，默认运行行为保持不变。

### 4.15 模型 & 技术｜[Implement Sstc extension（实现 Sstc 扩展）](https://github.com/openhwfoundation/cva6/pull/3909)

北京时间 2026-12-30 18:51:38｜来源类型 openhwfoundation/cva6 PR｜事件状态 已合并

CVA6 将 Sstc 扩展接入 RTL，在 profile_rva23s64 配置中开启 SstcEn，并新增独立的汇编测试列表。

这使该配置可以验证监督态定时器比较功能。PR 未给出所有目标的完整回归结果，不能由一项扩展推断整个 RVA23 配置已通过认证。

## 五、AI 业界重磅

### 5.1 重磅｜[cv84x6-llm-server v1.0.0（cv84x6-llm-server v1.0.0）](https://github.com/sophgo/sophon-tools/releases/tag/cv84x6-llm-server-v1.0.0)

北京时间 2026-12-30 09:36:23｜来源类型 sophgo/sophon-tools 发行页｜事件状态 正式发布

算能发布 CV84X6 推理服务 1.0.0，移除旧 BModel 静态编译引擎和 libbmrt 依赖。语言模型可由 llama.cpp 配合 CV84X6 后端直接加载单文件或分片 GGUF。

算能在 64 GB 评估板上验证了从 0.6.76 离线升级，并运行对话、嵌入、重排、语音识别和 OCR。发行包架构为 arm64。升级时虽然保留了旧模型目录，新引擎已移除旧加载路径。

### 5.2 工具 & 产品｜[RoboSense发布全球最小空间相机SC1，已进入硅谷多家AI企业供应链｜最前线](https://eu.36kr.com/zh/p/4134662244574726)

北京时间 2026-12-30 20:22:41.846000｜来源类型 36氪原创报道｜事件状态 产品发布

速腾聚创发布 SC1 空间相机，把飞行时间测深、全局快门彩色传感器和 IMU 集成到同一设备，以 30 Hz 输出对齐的 RGB-D 数据。

机器人采集训练数据和真机感知时可以沿用相同的传感器，减轻主机端配准负担。5 毫米是产品标称典型测深精度。供应链信息来自报道，客户名单和采购量未披露。

### 5.3 工具 & 产品｜[联想 AI 主机 P7 正式版开售：80GB 内存、至高可运行 125B MoE 大模型，19999 元](https://www.ithome.com/1/050/011.htm)

北京时间 2026-12-30 20:20:23｜来源类型 IT之家｜事件状态 正式开售

联想 AI 主机 P7 正式版售价 19,999 元，配备此芯 P1、后摩 M50 和 1 TB 固态硬盘。

80 GB 内存分布在 P1 侧的 32 GB 与 M50 侧的 48 GB，部署时需要考虑模型和缓存各放在哪一侧。报道列出的 125B MoE 是可运行规模上限，未给出这一规模下的上下文长度与实测吞吐。

## 六、总结与趋势观察

- **K3 的固件和系统镜像各有版本节奏。** [OpenSBI 1.10](https://github.com/riscv-software-src/opensbi/releases/tag/v1.10) 在上游加入 K3 支持，同日公开的 [Bianbu V4.0.10 说明](https://github.com/spacemit-com/docs-bianbu/commit/a7911c5a19e88a9781343c862a8a9d07a787521a) 列出的是 1.9。复现启动行为时，镜像实际携带的固件版本与 ACPI 配置同样重要。

- **编译器转换中，临时数值的表示也会改变答案。** [torch-mlir 的平均池化](https://github.com/llvm/torch-mlir/pull/5001) 在求和时就可能溢出，[IREE 的窄整数比较](https://github.com/iree-org/iree/pull/25187) 则会受扩展高位影响。只检查最终输出类型，发现不了这两类问题。

- **内存使用方式会影响不同阶段的推理延迟。** [八卡 MI350X 上的 TLX 实验](https://pytorch.org/blog/faster-muse-spark-open-decoding-on-amd-mi350x-with-tlx-kernels/) 在约 8K 输入、1K 输出时降低了每个输出 token 的耗时（TPOT），代价是每卡权重占用增加、KV 缓存容量下降。[A100 上的 SGLang 调优](https://github.com/sgl-project/sglang/pull/61868) 通过缩小计算块减少寄存器溢出。在使用 ptxas 13.4.59 的变基前测试中（32K 输入、并发 1、仅输出 1 个 token），首 token 延迟（TTFT）中位数从 24.78 秒降至 4.18 秒。

## 附录：信源说明

框架和编译器信息来自 PyTorch 官方博客、LLVM Discourse，以及 ExecuTorch、Buddy、torch-mlir、StableHLO、IREE、Triton 后端和推理框架的公开项目记录。硬件与系统软件信息来自 OpenSBI、RISE、香山、进迭时空、Linux RISC-V 邮件列表、EE Times 等。业界信息来自算能发行页、36氪和 IT之家。

讨论和问题报告反映作者公开的方案与复现条件。代码合入、发行包可下载和设备在线升级是不同阶段。模拟器数据、板端实测与厂商标称参数的适用范围各异。

# Codex 技术情报每日动态（2026-12-12）

调研窗口：北京时间（2026-12-11 05:44:10，2026-12-12 06:00:26]。
覆盖方向：PyTorch 生态、LLVM／MLIR、Triton／TileLang、RISC-V 软硬件与 AI 业界。
信息口径：采用原始公告、项目记录与技术正文，按首次公开、具体讨论增量或项目对应分支的实际合并时间记载。

## 今日要闻

- [OpenAI 开始推送 GPT‑6.3 Astra，Codex 与 Responses API 加入 persistent mode，模型可直接理解音视频。](https://openai.com/index/introducing-gpt-6-3-astra/)
- [RISC-V ISA 手册的非特权和特权架构卷获 ISO/IEC 批准，正式出版仍待进行。](https://riscv.org/blog/riscv-isa-iso-iec-26791-international-standard/)
- [RISC-V Unified Database 发布 v0.1.0a0，数据库、schema 与工具改由 Python 包交付。](https://github.com/riscv/riscv-unified-db/releases/tag/v0.1.0a0)
- [Cloudflare 开源 Rust 推理引擎 Infire，公开分离式推理实现与高并发基准。](https://blog.cloudflare.com/open-sourcing-infire/)
- [LLVM 论坛提出统一 OpenMP offload 内核计时，并讨论基于发布订阅的替代实现。](https://discourse.llvm.org/t/93171)
- [DeepMind 公布两种物理约束电网模型，在模拟网络中验证了快速拥塞优化。](https://deepmind.google/blog/canos-pst-and-canos-switch-easing-power-grid-congestion/)
- [Triton 修复 NVIDIA 代码生成错误未向 Python 报告的问题，避免继续运行已知无效的内核。](https://github.com/triton-lang/triton/pull/12895)

## 今日索引

- **一、PyTorch 生态核心动态**：K3 上的 torch.mm 正确性报告，PyTorch 会议安排，Kimi K3 流水线并行，ExecuTorch 的 MLX 与 QNN 后端，以及 TensorRT 编译和 TorchAO 量化。
- **二、LLVM/MLIR 最新进展**：OpenMP 跟踪和 Clang 内存加固提案，IREE Arm 微内核与后端配置，以及 CIRCT 链接优化。
- **三、Triton & TileLang 技术动态**：Triton 舍入 API、NVIDIA 代码生成与共享存储、Intel 张量描述符，以及 TritonBench 注意力反传。
- **四、RISC-V 核心新闻**：ISO/IEC 标准批准、Unified Database 发行、Milk-V Titan 与 P8700 板级支持、进迭 K3 系统设计与验证，以及香山 MMU 和本地推理。
- **五、AI 业界重磅**：GPT‑6.3 Astra、DeepMind 电网研究、Cloudflare 推理引擎、Firefox 安全修复案例与 Hugging Face 数据迁移。

## 一、PyTorch 生态核心动态

### 1.1 行业 & 人事｜[Save the Dates for PyTorch Conferences in 2027（预留 2027 年 PyTorch 大会日期）](https://pytorch.org/blog/save-the-dates-for-pytorch-conferences-in-2027/)

北京时间：2026-12-12 03:27:20｜来源类型：官方博客｜事件状态：已公开。

**事实**：PyTorch Foundation 公布 2027 年四地会议安排。上海站将于 5 月 12–13 日纳入 Open Nexus China，与 vLLM Conference 等同场举行，征稿截止北京时间 1 月 10 日。

**重要性**：上海站将框架、推理和生产部署议题放在同一活动中。

**风险与限制**：目前公告覆盖日程与征稿，具体技术议程仍待公布。

### 1.2 模型 & 技术｜[\[Bug\]: torch.mm returns NaN and wrong values for small fp32 shapes on the K3 A100 core group（\[Bug\]：在 K3 A100 核组上，torch.mm 对小 FP32 形状返回 NaN 和错误值）](https://github.com/RuyiAI-Stack/triton-riscv/issues/160)

北京时间：2026-12-11 23:05:20｜来源类型：项目公开议题｜事件状态：已报告，待定位。

**事实**：RuyiAI-Stack 公开了 SpacemiT K3 上 torch.mm 的 FP32 异常。同一组 8×16 与 16×8 输入，A100 核组 64 个结果中只有 16 个有限且这些值也与标量 FP64 参考不符，X100 核组 64 个结果均与该参考一致。使用 Torch 结果作参考的部分 FlagGems 测试受影响。

**重要性**：独立 FP64 参考可隔离参考实现偏差，避免把对照测试失败直接归因于 Triton-RISC-V。

**风险与限制**：提交者使用 Bianbu 4.0.1 和 RISE 的 PyTorch 2.13.0+cpu riscv64 wheel。A100 指 K3 内部核组。尚未定位具体内核或指令，范围只限已报告样机和形状。

### 1.3 模型 & 技术｜[\[graph_trainer\] Enable GraphPP for Kimi K3（\[graph_trainer\] 为 Kimi K3 启用 GraphPP）](https://github.com/pytorch/torchtitan/pull/6689)

北京时间：2026-12-11 07:08:17｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：TorchTitan 让 Kimi K3 的 GraphTrainer 支持流水线并行。阶段间传递隐藏状态和累积的注意力残差块，最后一段保留输出残差层，反传阶段把通信梯度转为连续张量。

**重要性**：解除了 Kimi K3 使用 GraphTrainer 时的一项流水线限制。

**风险与限制**：逐位一致性核对采用调试模型和 PP2。GraphPP 暂不能与 Ulysses 上下文并行同时使用。

### 1.4 模型 & 技术｜[\[executorch\]\[mlx\] Helion kernels for the packed 8da4w linear（\[executorch\]\[mlx\] 用于打包 8da4w 线性层的 Helion 内核）](https://github.com/pytorch/executorch/pull/26537)

北京时间：2026-12-12 02:35:32｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：ExecuTorch 的 MLX 后端为打包 8da4w 线性层增加 Helion 路径。Muse Glimmer 的 Solo 与 DFlash 导出可以传入按芯片和形状生成的内核配置，运行时在匹配形状下走对应 Metal 内核，并保留既有 lowering。

**重要性**：端侧低比特权重可以在同一导出物中结合硬件特化与原路径。

**风险与限制**：需要针对芯片和尺寸生成配置。未覆盖的尺寸仍走原实现。

关联记录：[\[executorch\]\[mlx\] Helion kernels for the packed 8da4w linear](https://github.com/pytorch/executorch/pull/26526)。

### 1.5 模型 & 技术｜[Support streaming state feedback in the QNN executor runner (#26508)（在 QNN executor runner 中支持流式状态反馈（#26508））](https://github.com/pytorch/executorch/pull/26508)

北京时间：2026-12-12 02:56:15｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：QNN runner 可以在相邻两次推理之间反馈状态。指定位置之后的输出在通过形状、数据类型与维序检查后，成为下一次调用对应的输入。

**重要性**：语音等有状态的流式模型可在同一 runner 内闭环执行。

**风险与限制**：需要模型显式导出匹配的状态输入和输出，合并记录没有给出端到端时延。

### 1.6 模型 & 技术｜[feat(lowering): let collapse_high_rank_permutes run unsqueeze and expand chains over 8 dims, as in newer Qwen2-VL image patches, in TensorRT（feat(lowering)：让 collapse_high_rank_permutes 在 TensorRT 中运行超过 8 维的 unsqueeze 和 expand 链，例如新版 Qwen2-VL 图像块中的链）](https://github.com/pytorch/TensorRT/pull/5028)

北京时间：2026-12-11 13:08:11｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：Torch-TensorRT 扩展高秩变换折叠，让 Qwen2-VL 新版图像预处理中的九维 unsqueeze/expand 链可改写为 TensorRT 能处理的低秩步骤。

**重要性**：减少模型导入时因图像分块预处理而回退的机会。

**风险与限制**：TensorRT 张量仍受八维限制，重写依赖该模式的形状条件。

### 1.7 模型 & 技术｜[feat (Global Performance Tuning): add mixed-fast search, align with TRT, and optimize subprocess IPC and memory overhead in the tuning sweeper（feat（全局性能调优）：添加 mixed-fast 搜索，与 TRT 对齐，并优化调优扫描器的子进程 IPC 和内存开销）](https://github.com/pytorch/TensorRT/pull/5132)

北京时间：2026-12-12 05:37:08｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：Torch-TensorRT 全局性能调优增加与 TensorRT 11.5 trtexec 对齐的 mixed-fast。第一阶段查找改善延迟的单旋钮设置，第二阶段最多测试 120 个组合。扫描器用内存映射共享输入，并只将最终胜出引擎写入缓存。

**重要性**：编译阶段的搜索规则更容易与 trtexec 对照，也减少重复的数据序列化。

**风险与限制**：120 是第二阶段上限。收益依赖模型和候选参数，合并记录未给出统一测速。

### 1.8 模型 & 技术｜[Support uint16 in affine quantize and dequantize (#5190)（在仿射量化和反量化中支持 uint16（#5190））](https://github.com/pytorch/ao/pull/5190)

北京时间：2026-12-11 06:04:42｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：TorchAO 的通用仿射量化、反量化和参数选择接受 torch.uint16，与已支持该类型的 PT2E observers 和分解算子衔接。

**重要性**：可以在使用这些仿射原语的路径中处理带 uint16 Q/DQ 的导出图。

**风险与限制**：改动涵盖 TorchAO 原语，运行后端仍需各自提供相应支持。


## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[\[RFC\] Unified kernel timing tracing for LLVM OpenMP offloading（\[RFC\] 统一 LLVM OpenMP offloading 的内核计时跟踪）](https://discourse.llvm.org/t/93171)

北京时间：2026-12-12 04:02:58｜来源类型：官方论坛｜事件状态：RFC，讨论中。

**事实**：提案为 LLVM OpenMP offloading 增加统一的运行时计时类别，让下游使用同一套内核计时接口。jplehr 在同一讨论披露另一版实现，采用发布订阅结构，让 OMPT tracer 把 offload 事件转为 OMPT 记录。

**重要性**：为不同加速器的 offload 时间线建立共用接口，减少下游各自维护跟踪实现。

**风险与限制**：接口仍在讨论。当前主题披露了替代设计，对应独立 RFC 尚待提交。

关联记录：[\[RFC\] Unified kernel timing tracing for LLVM OpenMP offloading](https://discourse.llvm.org/t/93171/2)。

### 2.2 模型 & 技术｜[\[RFC\] Memory Hardening: Stack Scrubbing (-fstrub) and Zero-on-Destruction Flags for Sensitive Data（\[RFC\] 内存加固：栈擦除（-fstrub）和敏感数据销毁时清零标志）](https://discourse.llvm.org/t/93161)

北京时间：2026-12-12 00:56:37｜来源类型：官方论坛｜事件状态：RFC，讨论中。

**事实**：提案建议 Clang 提供与 GCC strub 对应的栈清除选项，以及 C++ 对象析构或带大小释放时清除底层存储的机制。efriedma-quic 指出，直接在析构时清零栈对象的成本和可保证范围仍需分析。

**重要性**：编译器可为敏感数据生命周期提供加固选项，提案已明确函数栈和对象清除是两种不同边界。

**风险与限制**：仍为 RFC。栈对象副本、清除保证和成本尚未定案。

关联记录：[\[RFC\] Memory Hardening: Stack Scrubbing (-fstrub) and Zero-on-Destruction Flags for Sensitive Data](https://discourse.llvm.org/t/93161/2)。

### 2.3 模型 & 技术｜[\[Runtime\] Add s8s8s32 conv_nchwc ukernel with an arm_64 dotprod tile（\[Runtime\] 添加带 arm_64 dotprod 分块的 s8s8s32 conv_nchwc 微内核）](https://github.com/iree-org/iree/pull/25415)

北京时间：2026-12-12 00:40:51｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：IREE 运行时新增 int8×int8→int32 的 NCHWc 卷积微内核和 AArch64 SDOT 分块。Cortex-A55 1.8 GHz 单线程的 3×3 卷积测试中，56×56、64→64 通道场景由另一 4×16 按元素分块的 25.6 GOP/s 提高到 28.8 GOP/s。

**重要性**：低精度卷积可直接利用 Arm dotprod。布局与 mmt4d 的右操作数内块一致。

**风险与限制**：结果来自独立微内核基准。编译器侧接入在后续变更中。

### 2.4 模型 & 技术｜[\[Python\] Add backend configs and registry for iree.compiler（\[Python\] 为 iree.compiler 添加后端配置和注册表）](https://github.com/iree-org/iree/pull/25439)

北京时间：2026-12-11 16:43:38｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：IREE Python 编译接口加入按目标名查找后端配置的注册表及 JSON 默认配置，也能载入自定义配置。配置复用 iree-base-core 的 CompileConfig。

**重要性**：部署脚本可以显式复用目标编译参数，有利于跨后端复现。

**风险与限制**：打包时 iree-base-compiler 新增对 iree-base-core 的依赖。

### 2.5 模型 & 技术｜[\[firtool\] Add --link-time-optimize for linked inputs（\[firtool\] 为已链接输入添加 --link-time-optimize）](https://github.com/llvm/circt/pull/11850)

北京时间：2026-12-12 05:49:52｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：CIRCT 的 firtool 可在 FIRRTL 输入完成链接后，将主电路之外的模块内部化，再运行跨模块常量传播和死代码消除。

**重要性**：分开编译的硬件设计有机会在链接阶段消除跨模块冗余。

**风险与限制**：优化需显式启用。变更附带测试，未报告大型设计面积或时序收益。


## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[\[NVIDIA\] Propagate LLVM codegen errors to Python（\[NVIDIA\] 将 LLVM 代码生成错误传递给 Python）](https://github.com/triton-lang/triton/pull/12895)

北京时间：2026-12-11 19:34:55｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：Triton 在生成 NVIDIA 汇编时收集 LLVM 错误诊断，并在交给 ptxas 前转成 Python RuntimeError。原 PR 记录的 SM80/SM89 用例曾在转换失败后继续生成 PTX，导致内核使用未定义寄存器。

**重要性**：编译失败可以在上层流程中被捕获，避免继续运行已知无效的产物。

**风险与限制**：改动覆盖 NVIDIA 的 LLVM 汇编生成路径。

### 3.2 模型 & 技术｜[\[API\] Add rounding_mode to tl.fma（\[API\] 为 tl.fma 添加 rounding_mode）](https://github.com/triton-lang/triton/pull/12561)

北京时间：2026-12-11 11:33:00｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：Triton 为 FP32/FP64 的 tl.fma 添加显式舍入方向，包含最近偶数舍入、朝零以及朝负或正无穷方向。默认行为保持最近偶数舍入。

**重要性**：内核可以在语言层表达有方向的舍入，有利于数值算法和可复现实验。

**风险与限制**：类型和不同后端的支持取决于对应 lowering 与设备能力。

### 3.3 模型 & 技术｜[\[NVIDIA\] Use relaxed shared stores for potentially redundant writers（\[NVIDIA\] 对可能造成冗余写入的写入者使用宽松语义的共享内存写入）](https://github.com/triton-lang/triton/pull/13201)

北京时间：2026-12-11 22:40:29｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：Triton 在 SM70 及更新设备上，对可能由多线程写入同一共享地址的普通 store 使用带作用域的 relaxed store。可以证明地址只有一个写入者时仍走常规共享写入。作者报告 GB300 上 135 个针对性 Gluon 测试通过。

**重要性**：编译器依据布局和谓词选择存储语义，覆盖归约、scan 等共享布局。

**风险与限制**：作用域随 CTA 内或集群访问而变。冲突 scatter 的不同值仍无固定胜出顺序。

### 3.4 模型 & 技术｜[\[Intel\] Handle unkeyed host tensor descriptors in the backend and launcher（\[Intel\] 在后端和启动器中处理无键的主机张量描述符）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9225)

北京时间：2026-12-11 16:49:25｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：Intel XPU Triton 后端为没有特化键的主机 TensorDescriptor 读取运行时 padding 和 TF32 设置，独立后端启动器可在首次调用时编译带键变体。

**重要性**：独立后端在未改动的上游 Triton 核心上也能处理该描述符路径，并维持数值语义。

**风险与限制**：首次调用可发生额外编译。作者给出的热态对比为指定 PVC 测试，通用回退仍有开销。

### 3.5 模型 & 技术｜[Combine scaled-key and row-gradient preprocessing in causal attention (#1361)（在因果注意力中合并缩放键和行梯度预处理（#1361））](https://github.com/meta-pytorch/tritonbench/pull/1361)

北京时间：2026-12-12 04:37:19｜来源类型：官方 GitHub PR｜事件状态：已合并到 export-D135865967。

**事实**：TritonBench 将键缩放并入行梯度预处理，并合并反传归约中相邻的掩码分段。变化保留因果掩码、概率和分数梯度的类型转换，随附 Lean 证明源码。

**重要性**：该实现把注意力反传融合与可以复查的代数推导放在同一变更里。

**风险与限制**：证明覆盖变换命题。变更没有给出端到端吞吐增益。

关联记录：[PR 文件差异中的 Lean 证明源码](https://github.com/meta-pytorch/tritonbench/pull/1361/files)。


## 四、RISC-V 核心新闻

### 4.1 重磅｜[RISC-V ISA Manuals Ratified as ISO/IEC 26791 International Standards（RISC-V ISA 手册获批准成为 ISO/IEC 26791 国际标准）](https://riscv.org/blog/riscv-isa-iso-iec-26791-international-standard/)

北京时间：2026-12-11 21:03:43｜来源类型：官方公告｜事件状态：已获批准，待出版。

**事实**：RISC-V International 公布，ISO/IEC JTC 1 已批准 RISC-V ISA 手册两卷成为国际标准。非特权和特权架构卷分别将以 ISO/IEC 26791-1 与 26791-2 出版。

**重要性**：工具链、操作系统和芯片验证可以共同引用有明确编号的 ISA 文档。

**风险与限制**：公告时已完成批准，ISO/IEC 正式出版仍待进行。

### 4.2 模型 & 技术｜[v0.1.0a0（v0.1.0a0）](https://github.com/riscv/riscv-unified-db/releases/tag/v0.1.0a0)

北京时间：2026-12-12 02:53:12｜来源类型：官方 Release｜事件状态：已发布。

**事实**：RISC-V Unified Database v0.1.0a0 发布 Python wheel、源包与解析后的规范数据。原 Ruby 工具链由打包数据库和 schema 的 riscv-udb Python 包替代。发行说明还列出 Smqosid 和 Smsdqosid 描述等数据变化。

**重要性**：规范数据、生成器和 schema 可用同一版本交付，降低验证或编译工具链的环境依赖。

**风险与限制**：版本号带 a0。数据库发行和 ISA 标准的正式批准分别以各自的发布记录为准。

### 4.3 模型 & 技术｜[\[GIT PULL\] RISC-V MIPS devicetree for v7.5（\[GIT PULL\] v7.5 的 RISC-V MIPS 设备树）](https://lore-kernel.gnuweeb.org/linux-riscv/20261211150110.4035296-1-aleksa.paunovic@htecgroup.com/)

北京时间：2026-12-11 23:01:25｜来源类型：上游邮件列表｜事件状态：已发起上游拉取请求。

**事实**：Aleksa Paunovic 提交面向 Linux v7.5 的 MIPS 设备树拉取请求，为 Boston 板增加 P8700 的设备树和绑定，并在默认配置启用 MIPS SoC。作者在载入 P8700 bitfile 的 Boston 板上测试了该系列。

**重要性**：给 P8700 的 Linux 板级支持一个可跟踪的上游集成点。

**风险与限制**：当前为拉取请求。已公布验证采用 Boston 板上的 bitfile。

### 4.4 模型 & 技术｜[Re: \[PATCH v4 0/3\] Add read-only SpacemiT K3 eFuse support（回复：\[PATCH v4 0/3\] 添加 SpacemiT K3 只读 eFuse 支持）](https://lore-kernel.gnuweeb.org/linux-riscv/7h7bhfn2fj.fsf@baylibre.com/)

北京时间：2026-12-12 01:37:52｜来源类型：上游邮件列表｜事件状态：讨论新进展，实机验证。

**事实**：讨论新进展。v4 补丁拟为 K3 的 eFuse bank 0 和 7 提供只读 NVMEM 接口，以读取温度校准和配置数据。Kevin Hilman 在 K3 Pico-ITX 上验证两个 bank 都有数据，重复读取与驱动重新绑定后内容一致，并附上 Tested-by。

**重要性**：补充了与另一早期样板不同的实机结果，为温度校准读取提供复核依据。

**风险与限制**：验证来自特定板卡和 riscv for-next 内核，补丁仍待上游集成。

### 4.5 模型 & 技术｜[Re: \[PATCH\] PCI: spacemit-k1: Request the Gen2 speed change once the link is up（回复：\[PATCH\] PCI：spacemit-k1：在链路建立后请求切换到 Gen2 速率）](https://lore-kernel.gnuweeb.org/linux-riscv/20261211113814.808548-1-frederic.mahe@cirad.fr/)

北京时间：2026-12-11 19:38:00｜来源类型：上游邮件列表｜事件状态：讨论新进展，时序实测。

**事实**：讨论新进展。K1 的 PCIe 补丁原拟在链路建立后请求 Gen2。Frédéric Mahé 对照测试发现，置位时点只需晚于启用 LTSSM。较早请求会被清掉并以 2.5 GT/s 建链，启用后仍处于 Detect 阶段时请求可在首次训练达到 5 GT/s。

**重要性**：把建议的驱动时序约束缩小到具体控制器状态，便于评估冷启动与链路恢复。

**风险与限制**：结论基于作者的 K1 实测，当前仍为邮件评审。

### 4.6 模型 & 技术｜[\[GIT PULL 4/4\] RISC-V devicetrees for v7.5（\[GIT PULL 4/4\] v7.5 的 RISC-V 设备树）](https://lore-kernel.gnuweeb.org/linux-riscv/20261210-earthy-zookeeper-69b72fb56ad2@spud/)

北京时间：2026-12-11 07:39:52｜来源类型：上游邮件列表｜事件状态：已发起上游拉取请求。

**事实**：Conor Dooley 提交 Linux v7.5 的 RISC-V 设备树拉取请求，包含 UltraRISC DP1000 的 Milk-V Titan 与 Shenzhen Rongda M0 板，也纳入 OpenHW Group 的 32 位、64 位 FPGA 参考设计设备树。

**重要性**：DP1000 板卡和 OpenHW 参考设计的 Linux 支持进入可追踪的上游集成阶段。

**风险与限制**：邮件记录的是拉取请求，最后一项补丁当时尚未进入 linux-next。

### 4.7 模型 & 技术｜[k3:doc: add amp architecture design introduction documente（k3:doc: 添加 AMP 架构设计介绍文档）](https://github.com/spacemit-com/rt-thread/commit/cc6f63caf0dbdd51aa4034b2bb5ccde75667df9d)

北京时间：2026-12-11 12:54:55｜来源类型：官方主干提交｜事件状态：设计与配置文档已公开。

**事实**：进迭时空在 RT-Thread 仓库公开 K3 com260 的 AMP 设计说明。方案把 16 个 RISC-V hart 分为 4 核 RT-Thread Smart 与 12 核 Linux，使用 OpenSBI 仲裁并用硬件保护隔离资源。同日构建文档交代镜像与核、内存、外设的配置边界。

**重要性**：为同时运行实时控制与 Linux 应用的评估提供设计和固件集成参考。

**风险与限制**：本次公开的是设计和配置文档。构建指南署期 2026 年 10 月 31 日，属于 v1.0。

关联记录：[k3:doc: add amp system build and configuration documente](https://github.com/spacemit-com/rt-thread/commit/5e7413f3d25ac9619934f7c27e3b9140ab5d6228)。

### 4.8 模型 & 技术｜[fix(mpt): handle MMPT changes, fences, and PMP checks（fix(mpt)：处理 MMPT 变化、栅栏和 PMP 检查）](https://github.com/OpenXiangShan/XiangShan/pull/6468)

北京时间：2026-12-11 10:45:55｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：香山 kunminghu-v3 将 MMPT 上下文变化纳入 MMU 刷新，清除既有页表遍历及 L2 TLB 相关状态，并阻止刷新期间旧状态回填。

**重要性**：涉及 MPT 权限检查与地址翻译上下文的正确性，对昆明湖模型和 RTL 验证有直接价值。

**风险与限制**：变更落在 kunminghu-v3 分支，原记录未报告硅片实测。

### 4.9 模型 & 技术｜[ggml-spacemit: keep split-K FP16 partials in 8x8 tiles（ggml-spacemit：将 split-K FP16 部分结果保留在 8x8 分块中）](https://github.com/spacemit-com/llama.cpp/pull/79)

北京时间：2026-12-11 17:45:38｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：SpacemiT 的 llama.cpp 分支在 IME2 上以 8×8 原生布局保存 split-K FP16 部分结果，用 FP32 累加并在最终归约统一还原行主序，减少各 K 分段重复重排。

**重要性**：直接作用于进迭时空矩阵推理后端，给端侧低精度 GEMM 提供可比较实现。

**风险与限制**：合并目标为 mtmd-backend 分支。公开测试使用 8 个 worker 和特定模型与批形状。


## 五、AI 业界重磅

### 5.1 重磅｜[GPT-6.3 Astra（GPT-6.3 Astra）](https://openai.com/index/introducing-gpt-6-3-astra/)

北京时间：2026-12-12 03:00:00｜来源类型：官方博客｜事件状态：开始推送。

**事实**：OpenAI 开始在 ChatGPT、Codex 和 API 推送 GPT‑6.3 Astra。模型可直接理解音频和视频，Codex 和 Responses API 新增 persistent mode。官方表格列出 Terminal-Bench 4.1 得分 67.3%，每任务成本 4.40 美元。

**重要性**：音视频输入与长时任务执行改变了模型可承担的工作范围，API 用户可以直接评估新模型。

**风险与限制**：功能渐进推送。基准为公告给出的测试条件，实际成本取决于任务和使用模式。

### 5.2 模型 & 技术｜[Easing power grid congestion（缓解电网拥塞）](https://deepmind.google/blog/canos-pst-and-canos-switch-easing-power-grid-congestion/)

北京时间：2026-12-11 22:59:34｜来源类型：官方博客｜事件状态：已公开。

**事实**：Google DeepMind 公布 CANOS-PST 与 CANOS-Switch，用图神经网络与可微潮流求解器预测满足物理约束的移相变压器设置和开关状态。在模拟的千座变电站网络中，前者把总线路过载降低 31%，与传统求解器结果相当，速度快 2–3 个数量级。

**重要性**：在大规模电网中快速筛选控制方案，能帮助研究人员比较不同的拥塞缓解手段。

**风险与限制**：结果来自模拟及竞赛数据。控制室实际部署仍需领域专家离线验证，也需协调多种设备。

### 5.3 工具 & 产品｜[Open-sourcing Infire: Lessons from building an inference engine in Rust（开源 Infire：用 Rust 构建推理引擎的经验）](https://blog.cloudflare.com/open-sourcing-infire/)

北京时间：2026-12-11 22:00:00｜来源类型：官方博客｜事件状态：参考实现已开源。

**事实**：Cloudflare 以 Apache 2.0 开源 Rust 推理引擎 Infire 作为参考实现，公开了使用 RDMA 分离 prefill 和 decode 的设计。Kimi K2.7 Code 高并发对照中，相对 SGLang 0.5.18，作者测得 prefill 吞吐最多高约 44%，decode 最多高约 14%。

**重要性**：提供可以查阅的跨 GPU 传输和分离式推理实现，便于对照现有服务框架的设计。

**风险与限制**：对比取自指定硬件和负载。Cloudflare 表示目前没有使用 Infire 部署新模型的计划。

### 5.4 工具 & 产品｜[How Mozilla used GPT‑6 Cyber to find 146 Firefox bugs（Mozilla 如何使用 GPT‑6 Cyber 发现 146 个 Firefox 缺陷）](https://openai.com/business/customer-stories/mozilla-firefox-security)

北京时间：2026-12-11 08:00:00｜来源类型：官方博客｜事件状态：案例已公开。

**事实**：OpenAI 的案例报告称，Mozilla 在约三周内使用 GPT‑6 Cyber 找到 146 个 Firefox 缺陷，其中 17 个为高严重度。Firefox 工程师复核经验证的发现，开发最终修复并由另一位工程师评审后合并。

**重要性**：提供浏览器维护团队如何把模型发现接入安全修复流程的实际案例。

**风险与限制**：数字来自单一项目的案例。发现数量与已合并或已发布修复数量是不同指标。

### 5.5 工具 & 产品｜[Petabyte-scale streaming copy from Amazon S3 to Hugging Face Buckets（从 Amazon S3 到 Hugging Face Buckets 的 PB 级流式复制）](https://huggingface.co/blog/hf-s3ream)

北京时间：2026-12-11 08:00:00｜来源类型：官方博客｜事件状态：工具已公开。

**事实**：Hugging Face 推出开源 hf-s3ream，用多个 HF Jobs 从 S3 并行搬运数据到 Hugging Face Buckets，Xet 负责块级去重。官方最大测试搬运逾 1,000 TiB、1,170 万文件，用时不足 6 小时，Jobs 成本低于每 TiB 1 美元。

**重要性**：大规模训练数据集可以直接跨云迁移，且失败重试可复用目标已存的数据块。

**风险与限制**：官方报价口径只含 Jobs，S3 出站费与请求费另计。性能取决于两端区域、对象分布与并行度。

## 六、总结与趋势观察

1. **面向设备的低精度优化继续深入布局和执行层。** IREE 为 Arm SDOT 新增 int8 卷积分块，SpacemiT 的 llama.cpp 把矩阵乘法的 FP16 中间结果留在 IME2 原生布局。两项变化分别针对卷积和矩阵乘法中的数据组织。[IREE](https://github.com/iree-org/iree/pull/25415)、[SpacemiT](https://github.com/spacemit-com/llama.cpp/pull/79)。

2. **RISC-V 的标准和可消费数据工具同时进展。** ISA 手册两卷获得 ISO/IEC 批准，Unified Database 则把规范数据、schema 和工具装入 Python 发行包。二者分别提供标准引用与工程集成入口。[ISA 标准](https://riscv.org/blog/riscv-isa-iso-iec-26791-international-standard/)、[Unified Database](https://github.com/riscv/riscv-unified-db/releases/tag/v0.1.0a0)。

3. **不同执行阶段之间的张量交接得到显式支持。** QNN runner 可反馈相邻推理调用的状态，TorchTitan GraphPP 则在流水线阶段间传递 Kimi K3 所需的隐藏状态及残差块。[ExecuTorch](https://github.com/pytorch/executorch/pull/26508)、[TorchTitan](https://github.com/pytorch/torchtitan/pull/6689)。

## 附录：信源说明

主要信源为 PyTorch、RISC-V International、OpenAI、Google DeepMind 和 Hugging Face 的公告与技术正文，LLVM Discourse、Linux RISC-V 邮件原件，以及上游项目的正式发行和 GitHub 合并记录。

版本、分支和测量范围以原来源为准。作者的基准、模拟数据和板级验证各有适用边界。

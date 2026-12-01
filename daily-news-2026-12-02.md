# Codex 技术情报每日动态（2026-12-02）

调研窗口：北京时间（2026-12-01 05:51:40，2026-12-02 06:00:29]。
覆盖方向：PyTorch 生态、LLVM/MLIR、Triton & TileLang、RISC-V、AI 模型与研究／软件基础设施／芯片与部署。
信息口径：采用原始公告、官方技术正文、具体讨论回复及公开代码变更；正式可用、候选版本、设计与实验结果分别注明状态。

## 今日要闻

- [DeepMind 开放 CellGemma 权重，公开细胞反应预测及甲状腺癌细胞系中的实验概念验证。](https://deepmind.google/blog/cellgemma-predicting-cell-responses-to-help-accelerate-cancer-research/)
- [AWS 与 NVIDIA 宣布 Vera Rubin EC2 P7 UltraServers 和实例全面可用。](https://blogs.nvidia.com/blog/aws-vera-rubin-general-availability-amazon-ec2-agentic-physical-ai/)
- [Allen AI 发布 DR Tulu 2 与 DR-Anything，开放深度研究智能体及模拟搜索训练环境。](https://huggingface.co/blog/allenai/dr-tulu2)
- [TorchTLX 把硬件专用 TLX 内核模板与融合机制接入 TorchInductor。](https://pytorch.org/blog/torchtlx/)
- [OpenAI 与 AWS 扩大企业安全模型、客户联合工程和 credits 合作，Managed Agents 保持公开预览状态。](https://openai.com/index/openai-aws-reinvent-2026)
- [PyTorch 2.16 完成分支切分并产出 PyTorch RC1，进入测试渠道。](https://dev-discuss.pytorch.org/t/pytorch-2-16-branch-cut-is-complete-and-rc1-is-produced-for-pytorch/3602/1)

## 今日索引

- **PyTorch**：TorchTLX、2.16 RC1、TensorRT-RTX／ExecuTorch 部署、混合精度常量保护与 XNNPACK 打包投影。
- **LLVM/MLIR**：数组范围 RFC 的新实验、QLinearMatMul 的 PT2E 迁移、IREE 结果对象、Transpose 到 Linalg 与 CIR 相对虚表。
- **Triton & TileLang**：TLX.ops、RISC-V 本机 ISA 覆盖与 wheel 身份、Hopper FP8 累加、AMD 异步等待和不规则循环。
- **RISC-V**：K3 实时内核指南、Zvabd ACT、Sail 指针掩码、香山安全页缓存、CVA6 PMP 与 SG2044 固件恢复。
- **AI 业界**：CellGemma、Vera Rubin EC2、DR Tulu 2、开放生态统计、企业合作、文献工具、风险评测与太空计算设计。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[TorchTLX（TorchTLX）](https://pytorch.org/blog/torchtlx/)

北京时间：2026-12-02 00:45:17｜来源类型：官方博客｜事件状态：已公开

- **事实**：TorchTLX 将面向 Hopper、Blackwell 与 AMD Instinct 的 TLX 内核模板接入 TorchInductor，并提供融合感知选择、归约感知 GEMM epilogue 和存活张量检查。allow 模式让模板参与候选竞争，force 模式在满足条件时强制采用；作者展示的模板和融合收益最高分别为 1.2×、1.5×。
- **重要性**：新路径把硬件专用内核与 torch.compile 的图级编译连接起来，为模型编译链路提供比单个手写内核更可复用的集成机制。
- **风险与限制**：结果来自开发构建与特定工作负载；附录的软硬件配置是代表设置，并非每次历史测量的精确环境。需要 fbtriton 或 uTLX 路径，不能视为所有稳定版默认行为。

### 1.2 工具 & 产品｜[PyTorch 2.16 Branch Cut is Complete and RC1 is Produced for PyTorch（PyTorch 2.16 分支切分已完成，PyTorch RC1 已产出）](https://dev-discuss.pytorch.org/t/pytorch-2-16-branch-cut-is-complete-and-rc1-is-produced-for-pytorch/3602/1)

北京时间：2026-12-01 23:31:11｜来源类型：官方论坛｜事件状态：RC1 已产出

- **事实**：官方宣布 release/2.16 分支切分完成，已产出仅针对 PyTorch 的 RC1，二进制位于 test channel，并要求通过发布跟踪器提交 cherry-pick、检查分支与 CI/CD。公告中的正式发布日期仍计划为 12 月 17 日。
- **重要性**：对框架适配与编译后端维护者，这是验证 2.16 兼容性和回归的明确版本节点。
- **风险与限制**：RC1 属于测试渠道，并非稳定版；公告没有宣布 torchvision、torchaudio 同步产出 RC1，计划发布日期仍可能调整。

### 1.3 模型 & 技术｜[Add TensorRT-RTX ExecuTorch export and native delegate（添加 TensorRT-RTX ExecuTorch 导出和原生委托）](https://github.com/pytorch/TensorRT/pull/5116)

北京时间：2026-12-02 02:09:16｜来源类型：官方 PR｜事件状态：已合并

- **事实**：Torch-TensorRT 新增独立 TensorRTRTXBackend，可将 RTX 引擎导出为 .pte 并由原生 ExecuTorch 委托加载；引擎族元数据和 RX 签名在加载前阻止与标准 TensorRT 混用。配套 PR #5117 加入独立运行时包与构建、动态形状、CUDA Graph 和混合 CUDA fallback 测试。
- **重要性**：模型编译后可在新进程中使用 ExecuTorch 执行 RTX 引擎，打通导出、运行时身份识别与部署的一条完整路径。
- **风险与限制**：作者的 GPU 验证使用 RTX 4080 SUPER 与 RTX 1.7.1.116；正式 release-container wheel、Windows 和 ARM64 验证仍待完成，发布工作流尚未执行，不能称运行时 wheel 已正式发售。
- **关联原文**：[Package and validate the TensorRT-RTX ExecuTorch runtime](https://github.com/pytorch/TensorRT/pull/5117)。

### 1.4 模型 & 技术｜[fix(autocast): keep an op in FP32 when a constant it reads becomes inf in the low precision type（fix(autocast)：当某个操作读取的常量在低精度类型中变为 inf 时，使该操作保持 FP32）](https://github.com/pytorch/TensorRT/pull/5056)

北京时间：2026-12-02 05:21:03｜来源类型：官方 PR｜事件状态：已合并

- **事实**：autocast 对读取有限浮点常量的操作增加范围保护：若转换为低精度会溢出成 inf，则保留 FP32，并处理相关视图、原地写入和 refit。示例中 BatchNorm 的 1e6 running variance 不再因 FP16 溢出而把缩放系数变成零。
- **重要性**：这修正的是静默数值偏差，影响混合精度模型转换的可靠性，而非普通报错信息维护。
- **风险与限制**：作为负无穷语义使用的极小 mask 有明确例外，全掩码 SDPA 行仍可能为 NaN；分别可表示的常量经计算后溢出等情形尚未覆盖，旧引擎 refit 也可能需要重新编译。

### 1.5 模型 & 技术｜[\[XNNPACK\] Delegate GEMMs that take parts of one packed weight or bias（\[XNNPACK\] 委托使用同一打包权重或偏置各部分的 GEMM）](https://github.com/pytorch/executorch/pull/25005)

北京时间：2026-12-02 03:09:35｜来源类型：官方 PR｜事件状态：已合并

- **事实**：ExecuTorch 允许共享 split/chunk 权重或偏置的同类 GEMM 成组进入 XNNPACK，并在委托内折叠参数计算；MultiheadAttention 的打包投影可避免部分 GEMM 留在 portable 后端。作者在 Apple M4 Max、单 CPU 线程、ExecuTorch 1.5.1 上给出了输出误差与逐形状时间。
- **重要性**：这是模型分区与后端覆盖的部署变化，可减少注意力模型因共享参数形态而退回通用执行的情况。
- **风险与限制**：巨大局部加速主要来自原来落在 portable addmm 的大投影；自注意力对照基本不变，不能外推为所有模型的统一倍率。整组仍需通过维度和循环依赖检查。

## 二、LLVM/MLIR 最新进展

### 2.1 深度洞见｜[\[RFC\] Communicating Array Extents to LLVM Using llvm.assume.chained（\[RFC\] 使用 llvm.assume.chained 向 LLVM 传递数组范围）](https://discourse.llvm.org/t/rfc-communicating-array-extents-to-llvm-using-llvm-assume-chained/92820/13)

北京时间：2026-12-02 02:18:51｜来源类型：官方论坛｜事件状态：讨论新进展

- **事实**：提案希望把 Flang 已知的数组维度、步长与下标范围传给 LLVM 的反线性化和依赖分析。新回复比较了循环版本化加 !array.dims 与 load/store operand bundles：后者在所测 SPEC Fortran 中获得 80 次循环交换，前者为 9 次；air 上版本化还使 .text 增长 31%。作者据此倾向 load/store bundles 载体。
- **重要性**：讨论从是否保留数组语义推进到不同 IR 载体的实测权衡，对 MLIR/LLVM 间传递高级语义及循环优化很有参考价值。
- **风险与限制**：仍是 RFC 与作者实验，未获正式采用；同日后续回复继续追问 LICM、克隆和推测执行时的保留规则，不能把候选设计写成既定 IR 语义。

### 2.2 模型 & 技术｜[\[TorchONNXToTorch\] Migrate ONNX QLinearMatMul to PT2E（\[TorchONNXToTorch\] 将 ONNX QLinearMatMul 迁移到 PT2E）](https://github.com/llvm/torch-mlir/pull/4906)

北京时间：2026-12-01 20:39:08｜来源类型：官方 PR｜事件状态：已合并

- **事实**：QLinearMatMul 从 MPTQ 迁移到 PT2E quantized_decomposed 表示，处理逐张量、A 逐行、B 逐列及批次量化参数，并修正 per-token 路径中 ui8 zero-point 的类型处理。转换保留 dq → aten.matmul → q 主线，不支持的参数形态在创建 IR 前拒绝。
- **重要性**：它直接改进 ONNX 量化模型进入 Torch-MLIR 的语义链路，与模型导入和后续 Linalg 编译高度相关。
- **风险与限制**：内置 Linalg 路径尚不会把该模式融合为整数 matmul，而执行浮点计算；N-D×1-D 广播仍有已知 xfail，不能视为所有 QLinearMatMul 已完整优化。

### 2.3 模型 & 技术｜[\[Core\] Add result objects（\[Core\] 添加结果对象）](https://github.com/iree-org/iree/pull/25341)

北京时间：2026-12-02 00:26:56｜来源类型：官方 PR｜事件状态：已合并

- **事实**：IREE 新增 ImportResult 与 CompileResult，在产物目录的 metadata.json 中保存导入或编译结果及匹配配置。关联 PR #25336 提供 CompileConfig、ImportConfig，让模型处理步骤以结构化形式交换设备、驱动、标志和运行时所需文件信息。
- **重要性**：这为串接导入、编译和执行的工具提供显式产物契约，减少手工传递文件与不匹配参数，对部署驱动程序有实际价值。
- **风险与限制**：这是新的 core Python 对象及元数据格式，不等于所有前端或运行工具已经自动接入；路径序列化有目录约束，core wheel 还引入 dacite 依赖。
- **关联原文**：[\[Core\] Add configuration objects](https://github.com/iree-org/iree/pull/25336)。

### 2.4 模型 & 技术｜[Implement ONNX Transpose operation lowering to Linalg（实现 ONNX Transpose 操作到 Linalg 的降低）](https://github.com/onnx/onnx-mlir/pull/3735)

北京时间：2026-12-02 01:00:26｜来源类型：官方 PR｜事件状态：已合并

- **事实**：ONNX-MLIR 为 ONNXToLinalg 转换增加 Transpose pattern，降低为语义相应的 linalg.transpose，并将其接入转换 pass 与构建。
- **重要性**：它扩展 ONNX 模型直接进入 Linalg 路径的算子覆盖，与模型导入后复用 MLIR 变换的链路相关。
- **风险与限制**：单个算子的降低支持不代表完整模型兼容或性能提升；后续仍取决于其余算子、bufferization 与目标后端。

### 2.5 模型 & 技术｜[\[CIR\] Handle lowering for most of Relative-Vtables（\[CIR\] 处理大部分相对虚表的降低）](https://github.com/llvm/llvm-project/pull/247288)

北京时间：2026-12-02 05:39:53｜来源类型：官方 PR｜事件状态：已合并

- **事实**：ClangIR 补入相对 C++ 虚表的大部分降低逻辑，包括相对布局的四字节对齐等，并向经典 LLVM 输出对齐。
- **重要性**：这是 CIR 覆盖 C++ ABI 机制的实质进展，有助于评估 ClangIR 能承载的真实 C++ 程序范围。
- **风险与限制**：buildVTablePointer 仍未实现，RTTI 相关用例和部分 CIRGen 标记待后续补齐；相对虚表与 HWASan 组合仍报未实现，不能称完整 ABI 支持。

## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[TLX.ops: Bridging Kernel Research and Real-World Performance（TLX.ops：连接内核研究与实际性能）](https://pytorch.org/blog/tlx-ops-bridging-kernel-research-and-real-world-performance/)

北京时间：2026-12-01 21:45:53｜来源类型：官方博客｜事件状态：已公开

- **事实**：TLX.ops 将硬件专用 TLX 内核整理为可复用实现，覆盖 GEMM、attention、MoE、归一化及融合算子，并以真实形状列表持续验证正确性、性能和编译时间。正文拆解 Blackwell/Hopper 与 MI300X/MI350X 的不同流水、寄存器与 LDS 策略；uTLX 通过 Triton 的树外插件机制承载相关扩展。
- **重要性**：对内核工程与编译后端开发，价值在于可检查的实现和按架构解释的调优方法，而不只是孤立的最快形状成绩。
- **风险与限制**：展示的 GEMM 相对 cuBLAS/hipBLASLt 最高 1.4× 是特定形状上限；不同硬件、工作负载和自动调优空间结果不同，不能当作模型端到端增益。

### 3.2 模型 & 技术｜[\[Backend\] Read TRITON_RISCV_LLC_FEATURES on the native codegen path（\[Backend\] 在本机代码生成路径上读取 TRITON_RISCV_LLC_FEATURES）](https://github.com/RuyiAI-Stack/triton-riscv/pull/146)

北京时间：2026-12-01 10:22:01｜来源类型：官方 PR｜事件状态：已合并

- **事实**：Triton-RISC-V 的本机 riscv64 _llir_to_bin 路径改从 RiscvToolchain.from_env().llc_features 构造 llc -mattr，而非直接使用模块常量；README 约定的环境覆盖因此可在普通 @triton.jit 本机调用中生效。交叉编译和 IME 分支不变。
- **重要性**：这让部署方能够把目标 ISA 特性与实际机器对齐；正文同时给出 RISE 配方中 RVV 0.7.1 runner 与 LLVM RVV 1.0 编码不兼容的背景。
- **风险与限制**：未设置变量时默认特性不变；作者未在本机 RISC-V 硬件重跑，验证依赖所链接的下游 runner。该修复不证明 RISE 合作原信的日期，也不代表新的 wheel 已上架。

### 3.3 模型 & 技术｜[\[NVIDIA\] Fix FP8 accumulation when splitting WGMMA（\[NVIDIA\] 修复拆分 WGMMA 时的 FP8 累加）](https://github.com/triton-lang/triton/pull/13037)

北京时间：2026-12-02 05:03:30｜来源类型：官方 PR｜事件状态：已合并

- **事实**：Hopper 的寄存器/共享内存 WGMMA 沿 K 拆分时，现保留原有 FP32 partial-sum 边界和累计间隔，无法安全拆分则保持完整。H200 复现显示，原来可能编译失败，或把应为 2²⁴+2 的结果错误留在 2²⁴。关联 #13036 修正 use_acc=False 时首个软件累加仍带入初值的问题。
- **重要性**：两项改动共同修正 FP8 WGMMA 部分累加语义，关系到低精度内核结果而非普通精度容差放宽。
- **风险与限制**：实际硬件回归集中于 H200；Ampere/Blackwell 的 PTX 对照是交叉编译检查，不能表述为这些硬件上的端到端验证。
- **关联原文**：[\[NVIDIA\] Honor use_acc in Hopper WGMMA partial accumulation](https://github.com/triton-lang/triton/pull/13036)。

### 3.4 模型 & 技术｜[\[AMD\] Count async loads issued by redundant warps in wait counts（\[AMD\] 在等待计数中计入冗余 warp 发出的异步加载）](https://github.com/triton-lang/triton/pull/13014)

北京时间：2026-12-02 01:41:34｜来源类型：官方 PR｜事件状态：已合并

- **事实**：AMD 异步加载降低和 wait-count 分析共享判断辅助函数：当冗余 warp 以越界 LDS 地址屏蔽而仍实际发出指令时，按真实指令数计数；只有通过分支跳过时才按零处理，避免不必要的全量 drain 把多缓冲流水退化为单缓冲。
- **重要性**：修复使分析与实际代码生成保持一致，保护新异步内存路径的流水重叠能力。
- **风险与限制**：作者报告 MI350X 上相关套件通过，但没有给出本次统一性能倍率；gfx1250 的生成路径与 gfx950 的实机验证应分别理解。

### 3.5 模型 & 技术｜[\[Bugfix\] Disable software pipelining for loops with continue/break（\[Bugfix\] 对带有 continue/break 的循环禁用软件流水线）](https://github.com/tile-ai/tilelang/pull/4467)

北京时间：2026-12-01 08:43:37｜来源类型：官方 PR｜事件状态：已合并

- **事实**：TileLang 新 pass 在流水规划前去掉包含目标循环 continue/break 的流水注解，使其按串行循环降低；嵌套循环自己的退出不影响外层。变化避免把退出语句放到循环外的 epilogue，也在 warp specialization 前处理不规则控制流。
- **重要性**：这是带早退内核的合法性与同步边界修正，涉及 CUDA、Metal、ROCm、WebGPU 编译管线。
- **风险与限制**：作者主要在 CPU 主机检查生成 CUDA，未进行 GPU 端到端验证；受影响循环采用串行回退，不能承诺原流水性能。

### 3.6 模型 & 技术｜[\[BugFix\]\[ROCm\] Support float8_e4m3 operands in MFMA T.gemm（\[BugFix\]\[ROCm\] 在 MFMA T.gemm 中支持 float8_e4m3 操作数）](https://github.com/tile-ai/tilelang/pull/4516)

北京时间：2026-12-01 07:18:08｜来源类型：官方 PR｜事件状态：已合并

- **事实**：TileLang 补齐 float8_e4m3 在 MFMA 指令前缀、K 维形状和 HIP 操作数打包类型中的映射，解决 gfx942/gfx950 下共享 tile GEMM 的 KeyError、错误指令形状与非法 C++ cast。
- **重要性**：它使已暴露的 FP8 类型能真正通过 AMD GEMM 编译链路，改善低精度内核的可部署性。
- **风险与限制**：这是特定类型路径的支持补齐，FNUZ/OCP 的目标原生含义仍有区别；不构成所有 FP8 组合的新性能保证。

### 3.7 工具 & 产品｜[\[release\] Stamp the fork revision on the wheel version（\[release\] 在 wheel 版本中标记分叉仓库的修订）](https://github.com/RuyiAI-Stack/triton-riscv/pull/147)

北京时间：2026-12-01 17:38:32｜来源类型：官方 PR｜事件状态：已合并

- **事实**：release.sh 在未预设后缀时，把当前分叉修订的短哈希加入 wheel 版本，避免只改 backend 却仍沿用同一上游版本标识；显式夜间版后缀保持不变。正文以 RISE 下游打包调用为使用场景。
- **重要性**：这是包分发可识别性与复现性的改进，能区分源自不同 RISC-V 后端修订的产物，降低索引去重或缓存误用风险。
- **风险与限制**：本次是打包脚本合入，验证为 shell 与临时仓库测试；未据此确认具体索引上传时间、可安装架构组合或合作消息首发日期。

## 四、RISC-V 核心新闻

### 4.1 工具 & 产品｜[docs: 新增实时性（PREEMPT_RT）拓展专题](https://github.com/spacemit-com/docs-openharmony/pull/82)

北京时间：2026-12-01 14:58:41｜来源类型：官方 PR｜事件状态：指南已公开并合入

- **事实**：进迭公开 OpenHarmony 6.1、内核 6.18、K3 Pico 的 PREEMPT_RT 集成指南，说明 enable_rt_kernel、独立 RT 配置/补丁、模块 vermagic 与整套重刷要求，并记录 rt-tests 在 musl 上的 NUMA 和调度 syscall 适配。
- **重要性**：新增的是可阅读的系统集成和验证路径，便于 RISC-V 端侧部署团队复查实时内核启用条件及常见适配问题。
- **风险与限制**：这不是新芯片能力或默认实时模式发布；PR 摘要与文档表格的延迟数字存在差异，因此不将其归纳为确定的性能倍率，测试时间和负载也不能省略。

### 4.2 模型 & 技术｜[Add ACT tests for Zvabd extension (unratified)（为 Zvabd 扩展添加 ACT 测试（尚未批准））](https://github.com/riscv/riscv-arch-test/pull/3009)

北京时间：2026-12-02 03:26:31｜来源类型：官方 PR｜事件状态：已合并

- **事实**：ACT 增加整数向量绝对差 Zvabd 的测试，把 Zvabd8/16/32/64 加入实验扩展构建与 Spike 配置。PR 明确扩展处于 freeze 阶段且尚未批准。
- **重要性**：这是新 ISA 扩展的架构验证能力，相关实现可据此检查语义符合性，不能因文件属于测试目录而忽略。
- **风险与限制**：测试合入不等于规范 ratified，也不代表任何芯片已经实现或通过认证；运行仍依赖实验扩展开关与相应模拟器。

### 4.3 模型 & 技术｜[Apply pointer masking to each part of a split access（对拆分访问的每一部分应用指针掩码）](https://github.com/riscv/sail-riscv/pull/2148)

北京时间：2026-12-01 21:09:03｜来源类型：官方 PR｜事件状态：已合并

- **事实**：Sail 模型在跨页等拆分访存中，对每个子访问重新执行有效地址变换。此前只对整体地址做 pointer masking，第二段可能使用未掩码地址而产生错误 page fault；原整体掩码仍保留给 trigger 和 misaligned tval 使用。
- **重要性**：它修正参考模型的地址变换边界，影响以 Sail 对照软件、RTL 或异常行为的验证结论。
- **风险与限制**：这是参考模型修复，不是硬件漏洞公告；对 n 个子访问执行 n+1 次掩码是当前实现选择，不能推导芯片性能影响。

### 4.4 模型 & 技术｜[fix(Bitmap): fix SRAM clock gating for cache refill（fix(Bitmap)：修复缓存重填的 SRAM 时钟门控）](https://github.com/OpenXiangShan/XiangShan/pull/7004)

北京时间：2026-12-02 01:31:09｜来源类型：官方 PR｜事件状态：已合并

- **事实**：香山从 BitmapCache SRAM 的时钟门控使能中移除 !flush，使翻译刷新期间仍能完成 refill，同时保留流水刷新。原行为可能置 valid 却未真正写 SRAM，复活陈旧 bitmap 数据并错误放行已撤销安全页。
- **重要性**：这属于安全页权限相关的实质正确性修复，对昆明湖 v3 RTL 集成和回归验证有直接意义。
- **风险与限制**：证据是公开 RTL 与问题说明，未提供产品受影响清单或部署规模；不能据此推断所有香山芯片存在可利用攻击。

### 4.5 模型 & 技术｜[Flush after PMP CSR writes（在 PMP CSR 写入后刷新）](https://github.com/openhwfoundation/cva6/pull/3653)

北京时间：2026-12-01 21:59:06｜来源类型：官方 PR｜事件状态：已合并

- **事实**：CVA6 在写 pmpcfg 与 pmpaddr 后触发流水刷新，避免已经完成权限检查的年轻 load/store 沿用旧 PMP 结果。作者在 cv32a65x、缓存黑盒的 JasperGold 场景中，旧代码 13 周期出现违规提交，修改后前 32 周期未找到同类轨迹。
- **重要性**：它使无 MMU 场景的后续访存遵守新 PMP 配置，属于内存保护语义的重要修复。
- **风险与限制**：形式化结果限于所述配置、抽象与 32 周期边界，不能写成对全部 CVA6 配置的无界安全证明。

### 4.6 模型 & 技术｜[SophgoPlatformPkg: Recover interrupted SRD3-10 partition table updates（SophgoPlatformPkg：恢复中断的 SRD3-10 分区表更新）](https://github.com/openRuyi-Project/edk2-ruyi/commit/e583f3bf1e8c133513ed5e331df6ac14729be893)

北京时间：2026-12-01 22:55:30｜来源类型：官方主干 commit｜事件状态：已进入产品分支

- **事实**：Ruyi EDK II 为 SRD3-10 固件更新增加 pending 分区表副本：先验证两个启动文件，再在 bootblock padding 记录待更新表，保留副本直到 live table 写入及读回完成，并支持中断后的恢复而不写变量区。
- **重要性**：它针对固件升级中断这一部署风险补齐恢复路径，与 SG2044 平台固件维护直接相关。
- **风险与限制**：这是 ruyi 分支代码变化，不等于已发布固件镜像或已完成所有断电组合实机验证；需要匹配镜像与板型，不能把分支提交当作产品发布。

## 五、AI 业界重磅

### 5.1 重磅｜[CellGemma: Predicting cell responses to help accelerate cancer research（CellGemma：预测细胞反应以帮助加速癌症研究）](https://deepmind.google/blog/cellgemma-predicting-cell-responses-to-help-accelerate-cancer-research/)

北京时间：2026-12-02 01:00:00｜来源类型：官方博客｜事件状态：已公开

- **事实**：DeepMind 发布基于 Gemma 4 E4B 的 CellGemma，以逾 5.64 亿细胞状态训练，预测药物、细胞因子、CRISPR 和患者肿瘤背景下的反应，并以 Apache 2.0 开放权重。合作实验在甲状腺癌细胞系中验证了候选药物提高 GPNMB、增强相应 CAR T 作用的概念路径。
- **重要性**：这是兼具开放模型与实验反馈的新研究产物，展示小型专用基础模型在科学筛选中的用途。
- **风险与限制**：验证发生于细胞系实验，尚不是人体临床疗效；32 项评测与生物信号改善是论文所述范围，不能推广为任意疾病预测。

### 5.2 重磅｜[NVIDIA and AWS Bring Vera Rubin to General Availability on Amazon EC2, Advancing Agentic and Physical AI（NVIDIA 与 AWS 在 Amazon EC2 上全面提供 Vera Rubin，推进智能体 AI 和物理 AI）](https://blogs.nvidia.com/blog/aws-vera-rubin-general-availability-amazon-ec2-agentic-physical-ai/)

北京时间：2026-12-02 02:00:22｜来源类型：官方博客｜事件状态：已公开

- **事实**：NVIDIA 与 AWS 宣布基于 Vera Rubin 的 EC2 P7 UltraServers 和实例全面可用，包括 NVL72 系统。官方称 P7-VeraRubin UltraServers 与 P7-Rubin 实例的 GPU 算力分别为所比较 P6e-GB300 和 P6-B300 的 2.3×、2.6×；同时继续推进推理、数据处理和机器人软件集成。
- **重要性**：这是新一代云端计算资源的实际可用性节点，关系到大模型训练、推理和后训练的基础设施选择。
- **风险与限制**：算力倍数是厂商平台比较，不等于每个应用的吞吐或成本倍率；Vera CPU 引入 AWS 等内容仍为在推进事项，不能一并写成已经上线。

### 5.3 模型 & 技术｜[Introducing DR Tulu 2: An open deep research agent trained in diverse simulated environments（介绍 DR Tulu 2：在多样化模拟环境中训练的开放深度研究智能体）](https://huggingface.co/blog/allenai/dr-tulu2)

北京时间：2026-12-01 23:56:55｜来源类型：官方博客｜事件状态：已公开

- **事实**：Allen AI 公开 DR-Tulu2-4B 与 DR-Anything，后者从文档和种子问题生成训练问题、答案判定准则及本地 BM25 搜索环境。模型从 Qwen3.5-4B 出发，依次在通用网络、科学和金融环境进行强化学习；同时开放权重、方法、训练基础设施与模拟环境。
- **重要性**：它把深度研究训练中的在线搜索 API 瓶颈转为可控的离线环境，提供开放的长程检索训练实验路径。
- **风险与限制**：作者在十项基准报告平均 49.3 分，具体设置含 128K 上下文及最多 150 次工具调用；模拟到真实网络的迁移结论限于该实验，不能保证任意垂直领域都无差距。

### 5.4 深度洞见｜[State of Open Source on Hugging Face: Fall 2026（Hugging Face 开源现状：2026 年秋季）](https://huggingface.co/blog/huggingface/state-of-os-hf-fall-2026)

北京时间：2026-12-01 06:15:02｜来源类型：官方博客｜事件状态：已公开

- **事实**：Hugging Face 发布秋季开放生态原始统计报告：截至 11 月 20 日，Hub 收录 63 个官方评测基准，逾 850 个标注 agent traces 的公开数据集，以及 3,585 个 leaderboard/arena Spaces；报告还分析科学数据与机器人数据贡献的增长。
- **重要性**：这些可追溯的评测和轨迹资产，为团队选择验证材料、检查模型成绩和研究部署行为提供生态背景。
- **风险与限制**：统计边界是 Hub、特定标签与观测日期；下载量、仓库数不等于独立用户或真实部署数量，也不能把报告发表时间当成每个项目的上线时间。

### 5.5 工具 & 产品｜[OpenAI and AWS expand partnership at re:Invent（OpenAI 与 AWS 在 re:Invent 上扩大合作）](https://openai.com/index/openai-aws-reinvent-2026)

北京时间：2026-12-02 00:30:00｜来源类型：官方博客｜事件状态：已公开

- **事实**：OpenAI 扩大 AWS 合作：符合条件的客户可在 Bedrock 使用相应 Daybreak Cyber 模型；双方推出客户环境内的联合工程计划，并提供总额最高 2,500 万美元的 OpenAI 出资 AWS credits、每位合格客户 5 万美元。Bedrock Managed Agents for OpenAI 处于 public preview。
- **重要性**：公告将模型、漏洞治理与客户工程支持连接到企业现有 AWS 环境，给出了具体合作范围与可用性层次。
- **风险与限制**：GPT-6.2 Cyber 在公告中仍为 coming soon；credits 有资格限制并于 2027 年 3 月 31 日到期，不能理解为所有客户自动获得，也不把预览服务写成正式全面可用。

### 5.6 工具 & 产品｜[Accurate scientific data curation and citation verification with Google Antigravity（使用 Google Antigravity 进行准确的科学数据整理和引用核验）](https://deepmind.google/blog/scientific-data-curation-citation-verification-with-google-antigravity/)

北京时间：2026-12-02 00:58:29｜来源类型：官方博客｜事件状态：已公开

- **事实**：Antigravity 的 Scientific Literature 插件新增 Dataset Curator 与 Citation Checker，分别提取跨论文数据并保留原文坐标、检查参考文献是否存在以及引用能否支持论断；Paper Finder 也改进开放全文和附件的获取。官方在 12 个、共 1,036 篇论文的人工整理基准上报告数据整理结果。
- **重要性**：这是面向文献数据与证据链的具体产品能力，使输出数值和引用可以回到原文检查。
- **风险与限制**：最高报告值为 Carbon 平均 F1 0.65，仍需专家核验；每篇约 1.05 美元的测算是 12 月 1 日 API 标价口径，不含 harness 定价，不可视为端到端保证成本。

### 5.7 工具 & 产品｜[NVIDIA Announces Model Risk Bench to Help Identify and Mitigate Safety Risks（NVIDIA 宣布推出 Model Risk Bench，以帮助识别和缓解安全风险）](https://blogs.nvidia.com/blog/open-model-risk-management-framework/)

北京时间：2026-12-01 18:00:04｜来源类型：官方博客｜事件状态：已公开

- **事实**：NVIDIA 宣布 Model Risk Bench，将与 Microsoft 共同开发的风险分类、评测指导和伙伴的定向后训练连接起来，覆盖网络安全、数据保护、内容、人机交互与偏见。公告区分评测、后训练验证、检测缓解，并列出公开评测数据集与模型加固贡献。
- **重要性**：它把模型选型与缓解效果复测放在同一工作流中，对企业评估开放模型和智能体风险有直接参考价值。
- **风险与限制**：共享分类与测试集合并不构成通用安全认证；Artificial Analysis 的独立指数目前重点是网络安全和内容危害，不能理解为所有风险均已得到同等覆盖。

### 5.8 工具 & 产品｜[NVIDIA Space Computing Platform Expands Computing in Orbit and Accelerates Geospatial Agents（NVIDIA 太空计算平台扩展在轨计算并加速地理空间智能体）](https://developer.nvidia.com/blog/nvidia-space-computing-platform-expands-computing-in-orbit-and-accelerates-geospatial-agents/)

北京时间：2026-12-02 03:40:00｜来源类型：官方博客｜事件状态：已公开

- **事实**：NVIDIA 介绍 Kyber Galaxy 轨道数据中心设计与 GeoNeMo 地理空间工具链。NVL72 设计计划连接 72 个 Rubin GPU 和 36 个 Vera CPU，并针对太阳能供电、辐射环境及辐射散热集成；GeoNeMo 提供 cuGeo、cuRF 等库、知识与模型适配路径。
- **重要性**：它把大规模轨道算力设计与地球观测数据处理连接起来，扩展 AI 基础设施和端侧感知的部署方向。
- **风险与限制**：3.6 EFLOPS NVFP4 以及地面系统三分之一质量/体积是设计目标和厂商口径；正文多处使用 will、targeted，不能写成卫星已发射或已实现相应实测性能。

## 六、总结与趋势观察

1. **硬件特化正在进入可复用编译机制。** [TorchTLX](https://pytorch.org/blog/torchtlx/)将模板和融合接入 Inductor，[TLX.ops](https://pytorch.org/blog/tlx-ops-bridging-kernel-research-and-real-world-performance/)则给出跨 GPU 架构的可检查内核实现。两者共同说明，形状、同步和架构条件仍需显式建模，局部内核成绩不能直接代替模型收益。

2. **模型导入与部署之间的契约更明确。** [Torch-MLIR 的量化表示迁移](https://github.com/llvm/torch-mlir/pull/4906)与[IREE 结果对象](https://github.com/iree-org/iree/pull/25341)分别补充数值语义和产物元数据；[TensorRT-RTX 的 ExecuTorch 委托](https://github.com/pytorch/TensorRT/pull/5116)进一步明确引擎身份与执行路径。支持一个转换或委托仍不等于所有模型和平台完成适配。

3. **RISC-V 验证同时关注新扩展和边界语义。** [Zvabd ACT](https://github.com/riscv/riscv-arch-test/pull/3009)扩展实验 ISA 测试，[Sail 拆分访存掩码修复](https://github.com/riscv/sail-riscv/pull/2148)、[CVA6 PMP 刷新](https://github.com/openhwfoundation/cva6/pull/3653)与[香山 BitmapCache 修复](https://github.com/OpenXiangShan/XiangShan/pull/7004)处理地址和保护状态的边界。规范状态、参考模型、RTL 验证与实际部署应分别判断。

4. **开放研究交付正在包含模型之外的资产。** [DR Tulu 2](https://huggingface.co/blog/allenai/dr-tulu2)同时交付环境生成与训练基础设施，[CellGemma](https://deepmind.google/blog/cellgemma-predicting-cell-responses-to-help-accelerate-cancer-research/)开放模型并交代实验验证路径，[Hugging Face 秋季报告](https://huggingface.co/blog/huggingface/state-of-os-hf-fall-2026)则记录可追溯评测和智能体轨迹资产的扩展。开放材料有助于复查，仍不能省略具体任务与实验条件。

## 附录：信源说明

本文主要使用 PyTorch、Google DeepMind、Allen AI、OpenAI、NVIDIA 等机构的原始技术公告与博客，以及 PyTorch/LLVM 官方论坛的具体消息；技术变更来源包括 Torch-MLIR、IREE、ONNX-MLIR、Triton、TileLang、RuyiAI、RISC-V ACT/Sail、香山、CVA6、进迭与 Ruyi 固件项目的官方仓库。

博客与公告中的性能为发布方给定环境下的结果；论坛实验、候选版本、参考模型、RTL 与产品分支代码具有各自适用边界，不代表普遍性能、最终规范或所有平台的正式发布。

# Codex 技术情报每日动态（2026-12-10）

调研窗口：北京时间（2026-12-09 05:41:14, 2026-12-10 06:00:32]。
覆盖方向：PyTorch 生态、LLVM／MLIR、Triton／TileLang、RISC-V 软硬件与 AI 业界。
信息口径：依据原始公告、技术正文与正式记录，区分提案、讨论、候选发行、文档公开及主干实现；性能数据保留测量条件与已知限制。

## 今日要闻

- [Google 开始全球扩展企业 Gemini agent；minis 进入预览，Claude 模型当天可选，OpenAI 模型预览计划下周推出。](https://blog.google/company-news/inside-google/message-ceo/gemini-agent-expansion/)
- [PyTorch 2.16 最终 RC 已提供 CPU、CUDA、ROCm 与 XPU 测试通道，计划于12月17日正式发行。](https://dev-discuss.pytorch.org/t/3649/1)
- [Hugging Face 发布 recall-eval，以676个问题评估真实编码会话记忆检索，并同时衡量召回与返回文本长度。](https://huggingface.co/blog/recall-eval)

## 今日索引

- **一、PyTorch 生态核心动态**：PyTorch 2.16 最终 RC；Torchvulkan 性能解释；ExecuTorch 的 Zephyr 部署与多图会话。
- **二、LLVM/MLIR 最新进展**：Buddy AME 负向测试建议；编译配置边界；ConvTranspose 导入、统一机器模型与 Hexagon 实验目标。
- **三、Triton & TileLang 技术动态**：TileLang-RISC-V 的 Ztt/K3 验证；RISE 分发配方合并；FPSan 系列与 Intel/AMD 编译路径。
- **四、RISC-V 核心新闻**：MIPS／Rapidus、芯明／奕斯伟合作；Bianbu 集成说明；虚拟化测试、CVA6、CUTE 与 BMC 固件。
- **五、AI 业界重磅**：企业 Gemini agent、recall-eval、AI 资源研究；CUGA 事件服务、NCCL 诊断与 ChatGPT 安全干预。

## 一、PyTorch 生态核心动态

### 1.1 深度洞见｜[Torchvulkan: training PyTorch models on (almost) any Vulkan GPU（Torchvulkan：在（几乎）任何 Vulkan GPU 上训练 PyTorch 模型）](https://dev-discuss.pytorch.org/t/3626/3)

北京时间：2026-12-09 17:53:05｜来源类型：官方论坛｜事件状态：讨论新进展。

**事实**：Torchvulkan 通过 PrivateUse1 提供训练与推理后端。作者新回复说明矩阵乘、卷积和注意力已有 cooperative-matrix 内核；自动调优器同时搜索 tile 与设备支持的 subgroup size。RTX 3060 的新 NV_cooperative_matrix2 矩阵乘约达 cuBLAS 的72–78%，尚待交付。

**重要性**：把跨厂商后端的性能差距定位到具体内核及调优路径，能辅助比较 ATen 后端实现。

**风险与限制**：数据由作者报告；M3 上 MPS 训练注意力回退的解释针对该 GPT-2-small 场景，不能外推所有模型。

### 1.2 工具 & 产品｜[PyTorch 2.16 Final RC Available（PyTorch 2.16 最终 RC 可用）](https://dev-discuss.pytorch.org/t/3649/1)

北京时间：2026-12-10 04:38:58｜来源类型：官方论坛｜事件状态：公告已发布。

**事实**：最终 2.16.0 RC 已放入 pytorch-test 通道，涵盖 CPU、CUDA 13.2/13.4/13.5、ROCm 10.1/10.2 和 XPU。公告说明此次仅针对 PyTorch；TorchVision 已具备 ABI 稳定性，不再同步发版。

**重要性**：为模型导入、编译与设备后端提供正式版前的集成测试节点。

**风险与限制**：这是候选版本；12月17日是公告中的计划正式发布日期，不能视为已正式发行。

### 1.3 模型 & 技术｜[Add a Zephyr model runner with BundleIO support（添加支持 BundleIO 的 Zephyr 模型运行器）](https://github.com/pytorch/executorch/pull/26008)

北京时间：2026-12-10 03:47:29｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：新增 Zephyr 运行器，可在 Corstone-300/320 FVP 和上游 Zephyr 的 Alif E8 移植上运行 PTE/BPTE；支持将模型嵌入 ELF 或独立加载、输出捕获及参考结果校验，并为8 MiB SRAM组织共享内存。

**重要性**：把端侧模型加载、烧写和结果验证接成可重复的部署路径。

**风险与限制**：支持范围受板型、NPU配置与内存约束限制，不能视为全部 Zephyr 设备通用。

### 1.4 模型 & 技术｜[Support multiple images in Muse-Glimmer batching sessions（支持 Muse-Glimmer 批处理会话中的多张图像）](https://github.com/pytorch/executorch/pull/26339)

北京时间：2026-12-10 02:36:03｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：批处理服务器允许一段聊天历史中最多8张内联 JPEG/PNG，并按文字与图像顺序决定前缀缓存复用；替换第二张图时只复用未变前缀。作者在 M2 Ultra/MLX 与 A100/CUDA 上验证了图像替换和取消场景。

**重要性**：支持包含工具裁图与多轮视觉输入的端侧推理会话，避免复用过期图像状态。

**风险与限制**：旧的非批处理服务器仍只支持单图；验证为作者本地测试，不能保证所有执行后端表现。

### 1.5 模型 & 技术｜[\[Inductor\] Use `GROUP_M=16` for 2-CTA Blackwell mm/addmm configs with large operands (#207682)（\[Inductor\] 对操作数较大的 2-CTA Blackwell mm/addmm 配置使用 `GROUP_M=16` (#207682)）](https://github.com/pytorch/pytorch/commit/c13ff5a8ad097f9425d7943e46e492cf6662af9c)

北京时间：2026-12-10 05:38:06｜来源类型：官方主干提交｜事件状态：已进入主干。

**事实**：B200 的 persistent TMA 启发式在 A+B 超过64 MiB时，对2-CTA mm/addmm 设 GROUP_M=16，增加B tile的L2复用。作者在30个 shape/tile 单元上报告几何平均1.016倍、最好1.08倍。

**重要性**：针对大矩阵的缓存行为调整，不增加自动调优候选。

**风险与限制**：这是锁频、刷L2的内核测量；含 ATEN 的测试仍可能由 cuBLAS 获胜，不代表模型端到端提速。


## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[\[Enhancement\] Improve AME Dialect validation and diagnostics for matrix configurations（\[Enhancement\] 改进 AME Dialect 对矩阵配置的验证和诊断）](https://github.com/buddy-compiler/buddy-mlir/issues/1111)

北京时间：2026-12-09 20:29:20｜来源类型：项目公开议题｜事件状态：改进建议／问题报告。

**事实**：贡献者针对 Buddy MLIR v0.1.9 的 XAME TileSide=4、UDS=32 配置公开负向测试：20例中12例正常诊断、2例异常终止、6例获接受；后6例在AME-gem5中有2例运行结果不符。提议加强矩阵形状、元素类型和datatype初始化检查。

**重要性**：直接联系 Buddy AME Dialect 与RISC-V矩阵lowering的验证契约，给出可定位的输入及分阶段结果。

**风险与限制**：结论来自贡献者公开问题报告，尚无维护者确认或修复；负向测试接受和gem5运行结果不能等同硬件漏洞或所有输入均错误。

### 2.2 深度洞见｜[Library options vs pass parameters vs pipeline tuning options（库选项、pass 参数与流水线调优选项）](https://discourse.llvm.org/t/93142/1)

北京时间：2026-12-09 22:23:35｜来源类型：官方论坛｜事件状态：设计讨论。

**事实**：Nikita Popov 提出在库选项迁为按 context/thread 管理后，多数调试和小众调优选项应留在 library options；同一流水线需以不同配置多次运行 pass 时使用 pass 参数，常用前端配置才进入 PipelineTuningOptions。

**重要性**：明确自定义编译流水线与嵌入式前端的配置边界，对 Buddy/IREE 等集成链路具有参考价值。

**风险与限制**：这是技术立场讨论，回复仍在讨论命名空间与专用前端需求，尚非正式约束。

### 2.3 模型 & 技术｜[\[TorchOnnxToTorch\]\[TorchToLinalg\]\[TorchToStablehlo\] Follow the ONNX spec in the ConvTranspose lowering（\[TorchOnnxToTorch\]\[TorchToLinalg\]\[TorchToStablehlo\] 在 ConvTranspose lowering 中遵循 ONNX 规范）](https://github.com/llvm/torch-mlir/pull/4901)

北京时间：2026-12-09 23:13:04｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：ConvTranspose lowering 补齐非对称 pads、奇数总 padding 的 SAME_*、output_shape、动态权重 kernel_shape 与空 bias 等情况，并修正对应 Linalg/StableHLO 转置卷积的 padding/output_padding。

**重要性**：直接改善 ONNX→Torch→Linalg/StableHLO 模型导入路径。

**风险与限制**：解决明确的合法化与形状语义，不意味着所有 ONNX 模型或后端算子已获支持。

### 2.4 模型 & 技术｜[\[MachineModel\] One machine model for vector, cost and parallel decisions（\[MachineModel\] 为向量、成本和并行决策使用一个机器模型）](https://github.com/onnx/onnx-mlir/pull/3769)

北京时间：2026-12-10 03:45:18｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：ONNX-MLIR 用统一 MachineModel 解析一次目标，分成 SIMD、成本和并行三个子模型；同时修复不可达的 x86 AVX2 选择与256位宽，加入 Apple M 芯片实测成本，并扩展 apple-m* 工具链参数处理。

**重要性**：让向量化、代价和并行策略共享目标描述，减少后端决策不一致。

**风险与限制**：大量决策保持不变；未测目标使用默认成本，z17 默认仍走 arch14，不能当作所有CPU自动提速。

### 2.5 模型 & 技术｜[\[IO\] Fix out-of-bounds reads and hangs on malformed IRPA archives（\[IO\] 修复格式错误的 IRPA 归档导致的越界读取和挂起）](https://github.com/iree-org/iree/pull/25443)

北京时间：2026-12-09 20:33:11｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：IREE 修正参数归档解析中的偏移与长度整数回绕、表项计数越界，以及链式头循环和递归栈溢出；补入边界检查与恶意归档回归用例。

**重要性**：直接关系模型参数文件的稳健加载与推理服务隔离。

**风险与限制**：仅表明代码修复；没有公开利用情况、完整安全公告或受影响发行版本清单。

### 2.6 模型 & 技术｜[\[Hexagon\] Add experimental compiler target selection（\[Hexagon\] 添加实验性编译器目标选择）](https://github.com/iree-org/iree/pull/25405)

北京时间：2026-12-09 18:58:15｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：IREE 开始上游化 Hexagon 编译器插件，注册 hexagon 设备与目标后端，能生成带CPU/HVX特征的 embedded-elf-hexagon HAL executable variant；CMake/Bazel 均需主动开启。

**重要性**：为已有 Hexagon 运行时基础补上编译侧目标选择入口。

**风险与限制**：实验阶段；继续向设备可执行码 lowering 会报“尚未实现”，不能写成端到端 DSP 编译已经可用。


## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[\[RISC-V\] Add Ztt gem5 validation and SG2044/K3 GEMM examples（\[RISC-V\] 添加 Ztt gem5 验证和 SG2044/K3 GEMM 示例）](https://github.com/RuyiAI-Stack/tilelang-riscv/pull/10)

北京时间：2026-12-09 10:35:27｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：TileLang-RISC-V 基于上游 Buddy lowering 新增 AME_gem5 的 scalar/Ztt v0.6 执行路径，拆分 SG2044 RVV 与 K3 IME GEMM 构建，提供显式工具配置，并将 BOSC FPGA 目标命名为 v0.55。

**重要性**：把 kernel DSL、MLIR lowering 与 RISC-V 矩阵扩展的构建和验证链路落到具体平台。

**风险与限制**：AME_gem5与K3实机各通过5用例、每例10次调用；SG2044只验证交叉编译与RVV指令，实机验证仍待完成。

### 3.2 模型 & 技术｜[triton: Add version 3.9.0+git5d79c0bf.riscvd16267f（triton：添加版本 3.9.0+git5d79c0bf.riscvd16267f）](https://github.com/riseproject-dev/python-wheels/pull/5019)

北京时间：2026-12-09 21:47:29｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：RISE python-wheels 合并 Triton 配方，固定 triton-riscv 的 release/20261201-d16267f，并改用 RVA23 构建机。测试显式设置 +m,+a,+f,+d,+c，规避测试机虽报告 HWCAP_V 却实现 RVV 0.7.1、而 llc 生成 RVV 1.0 的不匹配。

**重要性**：这是 RISE 分发链路与 RuyiAI-Stack Triton-RISC-V 的可核验集成进展。

**风险与限制**：本次事件是配方合并；当前公开simple索引只列另一构建，未确认同版本可安装，不能写作今天上架，也不能替代尚受限的合作原信。

### 3.3 模型 & 技术｜[\[FPSan\] Benchmark kernel latency, cold compilation and output hashes（\[FPSan\] 对内核延迟、冷编译和输出哈希进行基准测试）](https://github.com/triton-lang/triton/pull/13054)

北京时间：2026-12-10 02:54:13｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：FPSan 十项系列新增21个 Blackwell 内核的回放/刷L2基准，并优化窄载荷、共享内存 MMA 输入及 TCGen5 累加器。作者在 GB300 上报告完整系列令插桩总耗时几何平均降低51.4%（回放）和48.4%（刷L2）。

**重要性**：为浮点行为检测降低执行开销，并同时提供输出哈希和冷编译成本的验证方法。

**风险与限制**：数据仅验证于GB300；不是普通未插桩内核的同等加速。冷JIT总和从14.97秒降至10.68秒，但5个用例编译更慢。

关联实现：[#13107](https://github.com/triton-lang/triton/pull/13107)、[#13108](https://github.com/triton-lang/triton/pull/13108)、[#13109](https://github.com/triton-lang/triton/pull/13109)、[#13110](https://github.com/triton-lang/triton/pull/13110)、[#13111](https://github.com/triton-lang/triton/pull/13111)、[#13112](https://github.com/triton-lang/triton/pull/13112)、[#13113](https://github.com/triton-lang/triton/pull/13113)、[#13114](https://github.com/triton-lang/triton/pull/13114)、[#13115](https://github.com/triton-lang/triton/pull/13115)。

### 3.4 模型 & 技术｜[\[BlockIO\] Keep 2D block reads for descriptor loads of unaligned width（\[BlockIO\] 为宽度未对齐的描述符加载保留二维块读取）](https://github.com/intel/intel-xpu-backend-for-triton/pull/8961)

北京时间：2026-12-09 18:18:34｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：Intel 后端在 MaterializeBlockPointer 前新增 TTGIR pass，以对齐宽度的描述符执行二维块读，运行时拆分最内层循环，仅在触及尾列时合并被裁掉的列。

**重要性**：拓展二维块I/O路径可处理的宽度布局，对不规则矩阵kernel有直接意义。

**风险与限制**：限定常量宽度及支持二维块I/O的XPU；结果一致性不等于已报告端到端性能提升。

### 3.5 模型 & 技术｜[\[AMD\] Fix multi-instruction partitioned TDM copies across CTAs（\[AMD\] 修复跨 CTA 的多指令分区 TDM 拷贝）](https://github.com/triton-lang/triton/pull/12938)

北京时间：2026-12-10 00:37:30｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：AMD TDM lowering 将 instr 维放入 warp 和 CTA 位之间，按整块分配的布局逐条求值，消除每片重建布局造成的 CTA 分割重复应用；原路径会断言或编译崩溃。

**重要性**：恢复跨CTA分区共享内存、多条TDM指令的编译路径。

**风险与限制**：这是特定布局的编译正确性修复，没有宣称泛化提速或支持额外GPU。


## 四、RISC-V 核心新闻

### 4.1 融资 & 商业｜[MIPS Joins Rapidus CORE, Expanding Physical AI Ecosystem to Explore Next-Gen High-Performance Compute Opportunities（MIPS 加入 Rapidus CORE，扩展物理 AI 生态，以探索下一代高性能计算机会）](https://mips.com/press-releases/mips-joins-rapidus-core-expanding-physical-ai-ecosystem-to-explore-next-gen-high-performance-compute-opportunities/)

北京时间：2026-12-09 05:56:43｜来源类型：官方公告｜事件状态：已公开。

**事实**：MIPS by GF 签署 MOU，以 IP Associate 身份加入 Rapidus CORE；双方拟探索 RISC-V IP 与 Rapidus 工艺的技术、商业、设计支持及生态合作。

**重要性**：为面向物理AI和高性能主控的RISC-V设计增加制造生态合作路径。

**风险与限制**：非独占框架；具体实现仍需技术评估及另行协议，不代表已流片、量产或交付。

### 4.2 融资 & 商业｜[芯明与奕斯伟计算达成战略合作](https://www.xinming-ai.com/News_Detail/94.html)

北京时间：2026-12-09 11:00:00｜来源类型：官方公告｜事件状态：已公开。

**事实**：双方宣布围绕RISC-V机器人系统方案、平台适配、场景参考设计及供应链开展合作，计划整合奕斯伟主控与芯明空间感知，并联合推进驱动、BSP和SDK。

**重要性**：合作重点落在主控、视觉感知与机器人软件集成，关联端侧部署链路。

**风险与限制**：适配、参考设计、样机和技术文档以“将”开展表述；没有证据证明联合方案已经上线或量产。

### 4.3 工具 & 产品｜[docs: refresh Bianbu Agentic overview（docs：更新 Bianbu Agentic 概览）](https://github.com/spacemit-com/docs-ai/pull/181)

北京时间：2026-12-09 14:50:59｜来源类型：官方集成文档｜事件状态：集成文档已更新。

**事实**：进迭时空公开扩展 Bianbu Agentic 集成说明：列出14个组件与仓库、按子模块固定提交重现系统的方式，以及K3/Bianbu LXQt安装入口；并说明记忆守护进程独立运行、Runtime与安全边界的分层。

**重要性**：从既有桌面助理介绍扩展为可追溯源码与设备集成路径，便于核对端侧智能体的软件边界。

**风险与限制**：本次新增的是公开集成文档；不代表14项能力在当天全部新发布，亦未独立构建镜像或验证设备安装。

### 4.4 模型 & 技术｜[Interrupts: merge interrupt suites and add hypervisor interrupt tests（中断：合并中断测试套件并添加 hypervisor 中断测试）](https://github.com/riscv/riscv-arch-test/pull/2914)

北京时间：2026-12-09 07:13:00｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：架构测试合并中断套件，并新增VS/VU中断级别、客户机外部中断、hstatus.VGEIN切换与SEIP读改写等覆盖；以具体模型能力设置排除项。

**重要性**：这是新增虚拟化与特权语义验证能力，不只是测试文件整理。

**风险与限制**：LCOFI向VS委派尚因Sail 0.16不支持Shlcofideleg而未检查；QEMU等模型仍有分组限制。

### 4.5 模型 & 技术｜[Modular frontend with a VIPT fetch（采用 VIPT 取指的模块化前端）](https://github.com/openhwfoundation/cva6/pull/3844)

北京时间：2026-12-10 05:29:40｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：CVA6 将前端拆成独立PC生成、VIPT/物理取指、指令重对齐和预测模块，恢复缓存的虚拟索引取指，并加入误预测时RAS恢复及48/64位自定义指令。

**重要性**：改变前端时序关键路径和可扩展指令解码，属于实质CPU架构实现。

**风险与限制**：作者cmp64综合排除FPU时序；相对master的fmax仍低6.7%，不能概括为全面提速或硅后结果。

### 4.6 模型 & 技术｜[cpu-o3: Submit committed Matrix commands to the CUTE backend（cpu-o3：向 CUTE 后端提交已提交的 Matrix 命令）](https://github.com/OpenXiangShan/GEM5/pull/1370)

北京时间：2026-12-09 19:13:23｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：香山 GEM5 的 O3 通过 MatrixAmuBuffer 缓存写回至提交之间的矩阵命令，squash丢弃错误路径请求，仅把已提交命令按序送入CUTE八项FIFO；涵盖计算、配置、同步及访存准备。

**重要性**：把矩阵扩展的投机执行与架构提交边界接入时序模型。

**风险与限制**：当前说明限定单硬件线程的相关全系统配置；模拟器行为不等于真实芯片性能或已经完成整条矩阵访存支持。

### 4.7 模型 & 技术｜[sg2044: Show UEFI output on the SRD3-12 BMC display（sg2044：在 SRD3-12 BMC 显示器上显示 UEFI 输出）](https://github.com/openRuyi-Project/ruyifirmware/commit/dd374e53f7effab02b49b98f441c066e4c9cc278)

北京时间：2026-12-09 20:33:45｜来源类型：官方主干提交｜事件状态：已进入主干。

**事实**：openRuyi 固件固定包含 ASPEED BMC 显示驱动的 SG2044 固件，使 SRD3-12 的 UEFI 输出进入BMC显示与远程控制台，无需驱动仿真。底层edk2变更新增AST2500/AST2600 GOP并接入SG2044 DXE。

**重要性**：改善RISC-V服务器固件阶段的远程管理可见性，是具体部署路径变化。

**风险与限制**：只按公开驱动、固件及板级说明确认，未独立实机验证；不能推断其他板卡均可使用。

关联驱动与集成：[RuyiPlatformPkg: Add an ASPEED AST2500 and AST2600 GOP driver](https://github.com/openRuyi-Project/edk2-ruyi/commit/a04ec627d7e960510dcc91f9407e53731690a996)、[SophgoPlatformPkg: Drive the SG2044 BMC display](https://github.com/openRuyi-Project/edk2-ruyi/commit/17e4232815e2eca136874c0da29bd0b048ac91cb)。

### 4.8 模型 & 技术｜[Smstateen: check that stateen bits never restrict M-mode（Smstateen：检查 stateen 位从不限制 M 模式）](https://github.com/riscv/riscv-arch-test/pull/3169)

北京时间：2026-12-09 09:11:10｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：Smstateen 架构测试新增从M模式访问的检查，并在mstateen开启而hstateen/sstateen关闭时覆盖各级访问，验证stateen位只约束其CSR级别以下的模式。

**重要性**：补齐特权隔离语义的验证，能发现错误地限制M模式的实现。

**风险与限制**：Sail尚未建模的AIA、IMSIC、CTR与JVT相关位仍不做检查，不能视作完整扩展覆盖。

### 4.9 模型 & 技术｜[Count Sscofpmf events on Spike with slt x0, x0, x0（在 Spike 上用 slt x0, x0, x0 统计 Sscofpmf 事件）](https://github.com/riscv/riscv-arch-test/pull/3369)

北京时间：2026-12-09 11:40:06｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：测试框架固定到能将 slt x0,x0,x0 计为HPM事件1的Spike版本，配置RVMODEL事件选择并撤掉Spike的Sscofpmf排除项；同时明确相关计数器可写配置。

**重要性**：让先前被排除的性能计数与溢出过滤测试进入Spike验证路径。

**风险与限制**：这是参考模拟器与测试配置能力，不是新硬件性能结果；不同参考模型用各自的事件指令映射。

### 4.10 模型 & 技术｜[refactor(dcache): refact misstrack for better timing and area（refactor(dcache)：重构 misstrack 以改善时序和面积）](https://github.com/OpenXiangShan/XiangShan/pull/7120)

北京时间：2026-12-09 14:44:52｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：昆明湖v3 DCache重组端到端SpecMiss路径：MissTrack预测候选、MissQueue确认保留项，仅在L2切片A队列空闲时注入投机Acquire，普通TileLink流量优先，并以实际分配赢家确定请求归属。

**重要性**：把提前发起缓存请求与正常访存仲裁、保留项失效规则连接起来，属于微架构路径调整。

**风险与限制**：标题中的时序和面积目标未附量化综合结果，不能推断已获得特定频率、面积或整机性能提升。

### 4.11 模型 & 技术｜[refactor(ame): use msync register terminology（refactor(ame)：使用 msync 寄存器术语）](https://github.com/OpenXiangShan/NEMU/pull/1334)

北京时间：2026-12-09 19:47:43｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**：NEMU 在AME执行、控制器API和difftest回放中统一msync寄存器命名，并调整矩阵CSR常量：MTILEM/MTILEN/MTILEK分别为0xCC4/0xCC5/0xCC6，MSYNC为0xCC7，取代旧MTOK布局。

**重要性**：影响矩阵扩展的模型接口与CSR编码对应关系，编译器、测试与模拟器需使用一致布局。

**风险与限制**：这是项目实现中的布局对齐，不是正式ISA规范新批准；未独立验证外部软件的全部兼容性。


## 五、AI 业界重磅

### 5.1 重磅｜[Bringing the Gemini agent to businesses everywhere（将 Gemini 智能体带给世界各地的企业）](https://blog.google/company-news/inside-google/message-ceo/gemini-agent-expansion/)

北京时间：2026-12-09 22:30:00｜来源类型：官方博客｜事件状态：已公开。

**事实**：Google 开始全球扩展企业 Gemini agent，接入 Workspace 与第三方业务系统；个人和团队 minis 当天进入预览，团队 minis 拥有 Workspace 账号。管理员当天可选 Claude Opus 5.5/Sonnet 5.5；OpenAI 模型预览计划下周推出。

**重要性**：企业智能体的身份、数据授权和跨应用执行被放入统一平台。

**风险与限制**：全球扩展是渐进推出；minis及数据连接能力含预览，OpenAI模型尚未在当天推出。

### 5.2 模型 & 技术｜[Can Your Agent's Memory Find the Answer? Introducing recall-eval（你的智能体记忆能找到答案吗？介绍 recall-eval）](https://huggingface.co/blog/recall-eval)

北京时间：2026-12-09 08:00:00｜来源类型：官方博客｜事件状态：已公开。

**事实**：Hugging Face 发布面向真实编码智能体会话的 recall-eval：6组数据、676个问题，覆盖英中葡语言，提供消息级ground truth、标准轨迹和评分器。除found@8、hit@k、MRR外同时报告返回文本长度。

**重要性**：把工具调用密集的编码历史与普通聊天记忆区分，便于评价跨会话检索的实际成本。

**风险与限制**：数据存在来源和语言分布边界；开发者自己的funes结果不是跨产品通用排名。

### 5.3 深度洞见｜[How much water and electricity does AI use?（AI 使用多少水和电？）](https://openai.com/index/how-much-water-and-electricity-does-ai-use)

北京时间：2026-12-09 17:00:00｜来源类型：官方博客｜事件状态：已公开。

**事实**：OpenAI 公布基于2026年7月真实ChatGPT/Codex请求及数据中心记录的资源研究：单请求电耗中位数0.33 Wh、平均2.9 Wh，并分别列出直接用水与发电间接用水。

**重要性**：说明长时复杂任务拉高平均资源成本，资源测量需要保留请求边界与统计分布。

**风险与限制**：这是厂商研究；间接水耗与排放只覆盖美国站点，不能把单请求中位数外推全行业或加总成同一次请求。

### 5.4 工具 & 产品｜[Agents That Wake Up: How CUGA Listens, Acts and Reports Back（会醒来的智能体：CUGA 如何监听、行动并回报）](https://huggingface.co/blog/ibm-research/cuga-agents-that-wake-up)

北京时间：2026-12-10 01:04:49｜来源类型：官方博客｜事件状态：已公开。

**事实**：IBM Research 公开CUGA events/channels路径：CRON、PUSH与POLL触发智能体，并将结果发回聊天线程。运行时事件服务在模型之外处理触发、去重、调度和凭据；GitHub Watcher示例采用只读权限。

**重要性**：展示把确定性检查和模型回合分离的可运行集成方法。

**风险与限制**：文章以演示与部署指南为主；当前每个automation是一触发一回合，多触发长流程仍在开发。

### 5.5 工具 & 产品｜[Solve NCCL Communication Issues Faster with Runtime Diagnostics（利用运行时诊断更快解决 NCCL 通信问题）](https://developer.nvidia.com/blog/solve-nccl-communication-issues-faster-with-runtime-diagnostics/)

北京时间：2026-12-10 02:09:51｜来源类型：官方博客｜事件状态：已公开。

**事实**：NVIDIA 说明 NCCL 2.32 新增同NIC/跨NIC的ib_write_bw带宽验证，以及PCIe配置、Xid/SXid、驱动一致性和实际通信路径诊断；区分初始化时主动检查与运行中RAS诊断。

**重要性**：为分布式训练中的节点配置漂移和网络争用提供具体定位信息。

**风险与限制**：框架及示例中的部分检查始于2.31；诊断只提供信息，不自动中止通信器，内核日志采集需权限。

### 5.6 行业 & 人事｜[OpenAI and Moonshot partner to introduce earlier interventions to help prevent violence-related harm（OpenAI 与 Moonshot 合作，引入更早期的干预，帮助预防暴力相关伤害）](https://openai.com/index/violence-interventions-in-chatgpt)

北京时间：2026-12-10 02:00:00｜来源类型：官方博客｜事件状态：已公开。

**事实**：OpenAI 公布与在线安全机构 Moonshot 合作的新干预：聊天警告、结束持续高风险对话，以及跨对话风险持续时暂时暂停账号24小时；这些措施与原有拒绝和账号处置并行。

**重要性**：把安全干预从单次回答扩展至对话与账号层。

**风险与限制**：Moonshot指在线安全机构；43%下降是厂商在推出期间比较的潜在伤害风险消息指标，不能视为现实暴力减少43%。

## 六、总结与趋势观察

1. **矩阵扩展的验证正在细化到编译阶段和提交边界。** [Buddy AME 的负向测试议题](https://github.com/buddy-compiler/buddy-mlir/issues/1111)要求在形状、类型与初始化阶段给出诊断；[香山 GEM5 的 CUTE 命令提交](https://github.com/OpenXiangShan/GEM5/pull/1370)则区分错误路径、架构提交与后端完成。二者分别暴露编译契约和模拟器执行顺序的验证需求。

2. **部署支持需要构建、加载和数值验证共同闭环。** [TileLang-RISC-V](https://github.com/RuyiAI-Stack/tilelang-riscv/pull/10)明确区分 gem5、K3 实机与 SG2044 交叉编译结果；[ExecuTorch Zephyr 运行器](https://github.com/pytorch/executorch/pull/26008)将模型加载和参考输出校验纳入板级运行路径。两者支持范围都由具体设备与验证阶段限定。

3. **智能体基础设施把记忆与运行控制变成可单独检查的组件。** [recall-eval](https://huggingface.co/blog/recall-eval)同时测量检索结果和返回文本长度；[CUGA](https://huggingface.co/blog/ibm-research/cuga-agents-that-wake-up)把确定性触发、去重和凭据管理放在模型外；[Bianbu Agentic 集成说明](https://github.com/spacemit-com/docs-ai/pull/181)公开独立记忆服务与固定组件提交的系统组织方式。这些进展为检索质量、运行状态和部署复现分别提供了检查入口。

## 附录：信源说明

主要采用 PyTorch 与 LLVM 原始论坛主题及具体回复，Buddy、IREE、Torch-MLIR、ONNX-MLIR、Triton、TileLang、RISC-V 和厂商项目的公开议题、PR、主干提交及集成文档；行业事件采用 Google、OpenAI、NVIDIA、Hugging Face 和 IBM Research 的原始文章，产业合作采用 MIPS 与芯明的公司公告。

公开问题报告代表报告者的复现与建议，尚未确认的内容保留其状态；文档公开不等同于新硬件或产品发行。性能与测试数字为原作者给出的配置和结果，未独立复测；仿真、实机、编译检查和计划交付分别适用，不能相互替代。

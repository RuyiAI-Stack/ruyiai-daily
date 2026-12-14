# Codex 技术情报每日动态（2026-12-15）

调研窗口：北京时间（2026-12-14 05:03:58.059，2026-12-15 06:00:25]。
覆盖方向：PyTorch 生态、LLVM／MLIR、Triton／TileLang、RISC-V 软硬件与 AI 业界。
信息口径：公告和报道按首次公开时间，讨论按具体主题或回复时间，工程变更按正式发行或合入时间。

## 今日要闻

- [DeepSeek 切换到 V4.1-Flash-1214 并开放权重，支持更强的并行工具调用与长程电脑操作。](https://api-docs.deepseek.com/zh-cn/news/news261214/)
- [Google 在四个国家开始推出消费者版 Gemini Agent，将主动提醒和后台网页任务放进持续会话。](https://blog.google/innovation-and-ai/products/gemini-app/new-gemini-agent/)
- [OpenAI 开始在 ChatGPT macOS 端推出 Skydive，支持语音和文字交互式操作电脑。](https://openai.com/index/meet-skydive/)
- [ChatGPT 开始合并 Chat 与 Work，Plus、Pro 和 Business 用户分批获得统一入口。](https://help-lb.openai.com/en/articles/6825453-chatgpt-release-notes#:~:text=Chat%20and%20Work%20are%20now%20in%20one%20place)
- [海光公开 DCU-4G 和超节点方案，已开始向部分客户提供工程样片。](https://www.thepaper.cn/newsDetail_forward_34697304)
- [商汤发布 SenseNova 6.9 Flash，演示可编辑三维预演与代码生成视频。](https://sensetime.com/cn/news/sensenova-6-9-flash-launch-20261214-1902)
- [算能为 SG2044 和 SG2042 发布 3.1.0 固件，按机型配置 BMC 设置并提供可下载镜像。](https://github.com/sophgo/sophgo-edk2/releases/tag/sg2044_sophgo-edk2_v3.1.0)
- [LLVM 的 Julia GC 相关 RFC 撤回拟新增的指针标志，转向收紧不稳定指针的全局常量语义。](https://discourse.llvm.org/t/93173/4)

## 今日索引

- **一、PyTorch 生态核心动态**　TorchTitan 捕获含优化器的训练步，PyTorch 新增 MXFP4 量化并改进连续 GEMM，ExecuTorch Arm 扩展动态形状。
- **二、LLVM/MLIR 最新进展**　LLVM 讨论不稳定指针和单体动态库默认配置。IREE 扩展模型导入器，并更新 Arm 与 Apple GPU 代码生成。
- **三、Triton & TileLang 技术动态**　Helion 发布 1.6.3，Triton 为 gfx1250 增加 wave 内原子归约，TileLang 加入 Ascend 片上容量检查并修复目标作用域，Intel XPU 保留浮点负零。
- **四、RISC-V 核心新闻**　算能与 openRuyi 更新服务器固件，进迭发布 Spine Runtime 和 ONNX Runtime 制品，RISE 上架 tinker 的 riscv64 wheel。
- **五、AI 业界重磅**　DeepSeek、Google、OpenAI、商汤和可灵发布模型或工具更新。海光披露 DCU-4G 已送样，NVIDIA 拆解强化学习 rollout 的时延约束。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[Capture the full training step, optimizer included, in GraphTrainer（在 GraphTrainer 中捕获包含优化器的完整训练步）](https://github.com/pytorch/torchtitan/pull/5626)

北京时间：2026-12-14 13:32:33｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　TorchTitan 的 GraphTrainer 可选择把梯度裁剪、非有限值检查和优化器更新放进与前向、反向相同的 SPMD 图，并让图直接读取设备上的步数和学习率。

**重要性**　整步训练编译可同时观察参数梯度、优化器状态和更新，便于研究跨阶段优化。

**风险与限制**　目前需显式开启。流水线并行、梯度累积和步钩子等组合仍受限。

### 1.2 模型 & 技术｜[Add MXFP4 support to tensor quantization APIs (#208144)（为张量量化 API 添加 MXFP4 支持（#208144））](https://github.com/pytorch/pytorch/commit/2a88c6a110fad0faec4bef56e351306a60d135ca)

北京时间：2026-12-15 01:30:52｜来源类型：官方 GitHub 主干提交｜事件状态：已进入主干。

**事实**　PyTorch 的 quantize_tensor 和 quantize_tensor_dual 支持 MXFP4，使用 E8M0 缩放，将两个 FP4 值打包到一个元素中。作者报告 B200 大输入上单输出和双输出路径分别接近 6.5 和 5.8 TB/s。

**重要性**　MXFP4 打包和量化可以经由统一的张量 API 表达。

**风险与限制**　数字来自 B200、BF16 输入及指定布局的单算子测试。

关联来源　[Add MXFP4 support to tensor quantization APIs](https://github.com/pytorch/pytorch/pull/208144)。

### 1.3 模型 & 技术｜[\[Inductor\] Use native 16-bit tl.dot operands in B2B GEMM templates (#206851)（\[Inductor\] 在 B2B GEMM 模板中使用原生 16 位 tl.dot 操作数（#206851））](https://github.com/pytorch/pytorch/commit/25d764bde56ebb13095b87900f009dcf6bf389ab)

北京时间：2026-12-14 14:38:13｜来源类型：官方 GitHub 主干提交｜事件状态：已进入主干。

**事实**　TorchInductor 的两类连续 GEMM 模板直接读取 FP16/BF16 操作数，并在外层点积前转换 FP32 中间结果。RTX A4000 所列左结合测试中，时延改善约 1.34–1.92 倍。

**重要性**　减少不必要的升精度，让融合模板使用原生低精度点积路径。

**风险与限制**　数字来自选定形状的融合内核微基准。不同硬件、矩阵尺寸和精度需求需分别验证。

关联来源　[\[Inductor\] Use native 16-bit tl.dot operands in B2B GEMM templates](https://github.com/pytorch/pytorch/pull/206851)。

### 1.4 模型 & 技术｜[\[compile\] add fake impl for \`ctc\_loss\` so it can be captured with dynamic output shapes (#203983)（\[compile\] 为 \`ctc\_loss\` 添加 fake 实现，使其可在动态输出形状下被捕获（#203983））](https://github.com/pytorch/pytorch/commit/cabca72c57f10f2fcd5b4b493663058464c34170)

北京时间：2026-12-14 14:37:39｜来源类型：官方 GitHub 主干提交｜事件状态：已进入主干。

**事实**　PyTorch 为 CTC 损失补充 fake 实现，使测试中包含 CTC 损失的函数可在 torch.compile 的 fullgraph 模式中被捕获为一张图，结果与 eager 对照匹配。

**重要性**　减少 Wav2Vec2、HuBERT 等 CTC 模型训练链路中的图中断。

**风险与限制**　此改动覆盖基础 CTC 路径，cuDNN fake 实现由另一个改动处理。

关联来源　[\[compile\] add fake impl for \`ctc\_loss\` so it can be captured with dynamic output shapes](https://github.com/pytorch/pytorch/pull/203983)。

### 1.5 模型 & 技术｜[\[DTensor\] Redistribute tensor kwargs to the placements the strategy picks (#209107)（\[DTensor\] 将张量关键字参数重新分布到策略选定的布局（#209107））](https://github.com/pytorch/pytorch/commit/dc739c5312b4c70dfa287d3ffe9df905cad8dd72)

北京时间：2026-12-15 05:54:29｜来源类型：官方 GitHub 主干提交｜事件状态：已进入主干。

**事实**　DTensor 按选定分片策略重分布输入张量关键字参数。伪逆的张量 atol/rtol 因此可按策略先处理跨 rank 的部分归约或批维分片。

**重要性**　修复张量参数局部值与声明布局不一致时可能出现的静默数值错误。

**风险与限制**　覆盖参与计算的关键字参数。输出缓冲区沿用原有分派规则。

关联来源　[\[DTensor\] Redistribute tensor kwargs to the placements the strategy picks](https://github.com/pytorch/pytorch/pull/209107)。

### 1.6 模型 & 技术｜[Arm backend: Support symbolic slice and pool（Arm 后端：支持符号化切片和池化）](https://github.com/pytorch/executorch/pull/26645)

北京时间：2026-12-14 18:30:45｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　ExecuTorch Arm 后端规范化符号切片边界并约束 view 传播，能够解析可证明为常量的最大池化填充。

**重要性**　动态形状模型可保留更多可下沉的切片和池化操作。

**风险与限制**　要求非自适应池化时，仍拒绝无法证明为固定值的填充。


## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[\[RFC\] A datalayout flag for pointers that must stay in their original memory（\[RFC\] 为必须留在原始内存中的指针增加一个 datalayout 标志）](https://discourse.llvm.org/t/93173/4)

北京时间：2026-12-14 21:36:46｜来源类型：项目官方论坛｜事件状态：讨论新进展。

**事实**　RFC 原拟增加 m 标志，禁止优化把特定指针放进原先未存放这类指针的位置。作者在新回复中撤下 m，改提把不稳定指针定义为不可构造重定位常量，并让 SimplifyCFG 避免生成含这些值的查找表。

**重要性**　Julia GC 的真实失败场景把提案范围收敛到全局初始化与查找表优化。

**风险与限制**　衍生指针的一般性落栈（spill）和 alloca 合并规则仍在讨论，语言参考尚未改定。

### 2.2 模型 & 技术｜[\[RFC\] Default LLVM\_LINK\_LLVM\_DYLIB and LLVM\_BUILD\_LLVM\_DYLIB\_VIS on Posix platforms（\[RFC\] 在 POSIX 平台上默认启用 LLVM\_LINK\_LLVM\_DYLIB 和 LLVM\_BUILD\_LLVM\_DYLIB\_VIS）](https://discourse.llvm.org/t/93163/8)

北京时间：2026-12-15 01:31:30｜来源类型：项目官方论坛｜事件状态：讨论新进展。

**事实**　RFC 提议在 POSIX 上默认链接单体 libLLVM 并启用隐藏可见性。新回复对照多共享库构建，发现单体配置的 check-llvm 中位耗时约降 15%，但包含 ClangIR 和 Flang 的断言构建出现 27 个 offload 测试崩溃。

**重要性**　新增数据把默认构建的资源权衡与 ClangIR/MLIR 符号重复问题联系起来。

**风险与限制**　性能数据来自单台 Linux/GCC 机器及特定配置，子项目联动和崩溃的结构性修复仍待定。

### 2.3 模型 & 技术｜[\[Python\] Add model importer API and plugin registry（\[Python\] 添加模型导入器 API 和插件注册表）](https://github.com/iree-org/iree/pull/25445)

北京时间：2026-12-14 20:44:56｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　IREE 在 Python 侧引入模型导入器抽象、按名称查找的注册表与可动态加载的导入插件机制。

**重要性**　编译驱动可以为不同前端使用统一的导入入口，便于衔接 PyTorch、ONNX 等前端后续集成。

**风险与限制**　本次合入提供接口和注册机制，具体框架支持取决于各导入插件。

### 2.4 模型 & 技术｜[\[TorchToLinalg\] Fix GridSample nearest ties and out-of-bounds grids（\[TorchToLinalg\] 修复 GridSample 的最近邻中点与越界网格）](https://github.com/llvm/torch-mlir/pull/4944)

北京时间：2026-12-14 10:25:16｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　torch-mlir 的 Linalg lowering 将最近邻中点改为舍入到偶数，并让越界邻点按零填充处理，避免越界提取张量。

**重要性**　使视觉模型的 MLIR 降级更接近 PyTorch eager 与 ONNX 的相应语义。

**风险与限制**　FX 导入的近中点用例仍标为预期失败，其上游分解使用不同计算次序。

### 2.5 模型 & 技术｜[\[mlir\]\[mem2reg\] Support whole-buffer vector.load/store promotion（\[mlir\]\[mem2reg\] 支持提升全缓冲区的 vector.load/store）](https://github.com/llvm/llvm-project/pull/224182)

北京时间：2026-12-15 00:58:02｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　MLIR Mem2Reg 支持把满足条件的整缓冲区向量读写提升为 SSA 值，包括部分静态 subview 与按 vscale 分配的一维可伸缩缓冲区。

**重要性**　可减少向量 lowering 中可消除的内存读写。

**风险与限制**　要求类型完全匹配且索引为常量零。部分访问或通过动态形状 subview 的普通读写仍会阻止提升。

### 2.6 模型 & 技术｜[\[Codegen\] Data-tile i8 convolutions on AArch64 with dotprod（\[Codegen\] 在支持 dotprod 的 AArch64 上对 i8 卷积进行数据分块）](https://github.com/iree-org/iree/pull/25416)

北京时间：2026-12-14 23:24:48｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　IREE 在 AArch64 +dotprod 上增加有符号 i8×i8→i32 的分块卷积。Cortex-A55 的三种模型相对 im2col 加 mmt4d 获得 1.01–1.25 倍整模加速。

**重要性**　量化模型在 Arm CPU 上可选用直接的数据分块卷积路径。

**风险与限制**　部分独立卷积层变慢。无符号卷积和缺少 dotprod 的目标沿用原布局。

### 2.7 模型 & 技术｜[\[SPIRV\] Use shared memory promotion for Apple matmuls（\[SPIRV\] 为 Apple 矩阵乘法使用共享内存提升）](https://github.com/iree-org/iree/pull/25474)

北京时间：2026-12-15 02:16:35｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　IREE 对 Metal-SPIR-V 矩阵乘启用 MatmulPromoteVectorize。在 M5 的 1024×3072×768 测试中，FP32 从 9.6 ms 降至 2.4 ms，FP16 从 3.15 ms 降至 1.29 ms。

**重要性**　线程组内存复用可显著减少特定矩阵形状的 GPU 内存访问。

**风险与限制**　同一报告中小批量矩阵乘收益较小，iOS 尚未实测。


## 三、Triton & TileLang 技术动态

### 3.1 工具 & 产品｜[v1.6.3](https://github.com/pytorch/helion/releases/tag/v1.6.3)

北京时间：2026-12-14 20:26:56｜来源类型：官方 GitHub Release｜事件状态：已发布。

**事实**　Helion 1.6.3 发布。Triton 后端现可在 HIP 上将静态跨循环流水线转换为低层表示（lowering）。发行说明还列出新的 megakernel 同步修复，以及 SM120 注意力路径对 Q4 KV 池的支持。

**重要性**　同一 DSL 发行版扩展 AMD 内核融合与 NVIDIA 量化缓存的执行路径。

**风险与限制**　发行说明列出覆盖范围和关联提交，未给出跨硬件的端到端性能对照。

### 3.2 模型 & 技术｜[\[AMD\] Enable intra-wave atomic reduction on gfx1250（\[AMD\] 在 gfx1250 上启用 wave 内原子归约）](https://github.com/triton-lang/triton/pull/13193)

北京时间：2026-12-14 22:14:03｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　Triton AMD 后端在 gfx1250 对结果未使用、目标地址相同的原子操作实施 wave 内并行归约，由每个地址的代表 lane 执行原子操作。

**重要性**　可减少热点地址的原子争用，并处理 gfx1250 的 wave 宽度和可用跨 lane 指令。

**风险与限制**　仅适用于可归约且返回值未使用的操作，收益取决于地址分布。

### 3.3 模型 & 技术｜[\[FPSan\] Fence emulated shared reads before signaling completion（\[FPSan\] 在发出完成信号前对模拟的共享内存读取加栅栏）](https://github.com/triton-lang/triton/pull/13071)

北京时间：2026-12-15 05:31:32｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　FPSan 在 warp 专化分区模拟 MMA 的共享内存读之后、完成通知之前插入代理栅栏。GB300 的 TMA 重填回归用例在修复后通过 FPSan 与 ConSan 联合检查。

**重要性**　补足异步重填和模拟读之间的顺序约束，使插桩结果更可信。

**风险与限制**　变化针对相关分区和私有调用路径，未插桩 MMA 保持原执行路径。

### 3.4 模型 & 技术｜[\[Ascend\] Reject on-chip memory overflow in MergeUBAllocations（\[Ascend\] 在 MergeUBAllocations 中拒绝片上内存溢出）](https://github.com/tile-ai/tilelang/pull/3655)

北京时间：2026-12-14 15:02:25｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　TileLang 在合并分配后检查 Ascend UB、L1、L0A/B/C 的物理容量，对可证明的超限在 lowering 阶段给出所需字节和容量。

**重要性**　把片上内存打包造成的潜在错算或设备故障提前变成编译诊断。

**风险与限制**　符号大小只有在分析器能证明越界或常量部分已超限时才报错。

### 3.5 模型 & 技术｜[\[Backend\] Establish target scope for lowering pipelines（\[Backend\] 为 lowering 流水线建立目标作用域）](https://github.com/tile-ai/tilelang/pull/4055)

北京时间：2026-12-14 15:00:38｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　TileLang 由共享后端上下文在 lowering 期间设置当前目标，并在退出时恢复调用方上下文。显式 Ascend lowering 即使外层处在 LLVM 目标作用域也能完成该测试。

**重要性**　跨后端工具直接调用 lowering 时，布局推导可读到实际目标。

**风险与限制**　原件验证了 Ascend 源码 lowering，CUDA、ROCm 和 Metal 的设备执行仍待覆盖。

### 3.6 模型 & 技术｜[\[Intel\] Keep the shuffle scan for floating-point add（\[Intel\] 为浮点加法保留 shuffle 扫描）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9243)

北京时间：2026-12-14 20:49:42｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　Intel Triton XPU 对浮点加法扫描回退到 shuffle 路径，避免全子组硬件扫描把负零变成正零。

**重要性**　保持 torch.cumsum 与 Triton XPU 的带符号零行为一致。

**风险与限制**　PVC Max 1100 的寄存器密集微基准中若干长轴耗时上升，文中大规模带宽受限用例基本持平。


## 四、RISC-V 核心新闻

### 4.1 工具 & 产品｜[Ruyi Firmware 20261214（Ruyi 固件 20261214）](https://github.com/openRuyi-Project/ruyifirmware/releases/tag/20261214)

北京时间：2026-12-15 00:31:56｜来源类型：官方 GitHub Release｜事件状态：预发行。

**事实**　openRuyi 发布 20261214 版固件。与前一发行标签的差异显示，SG2042 增加 supervisor 定时器访问并准备 SBI TIME 回退，同时更新 UEFI 的 PCIe 枚举和显卡 Option ROM 重试路径。

**重要性**　对 SG2042/Pioneer 的启动、计时和外设 bring-up 有直接影响。

**风险与限制**　制品覆盖多个板型，SG2042 的上述变化只适用于相关平台。材料未提供全板型硬件实测。

### 4.2 工具 & 产品｜[v0.7.3](https://github.com/spacemit-com/spine-runtime/releases/tag/0.7.3)

北京时间：2026-12-14 16:19:01｜来源类型：官方 GitHub Release｜事件状态：已发布。

**事实**　Spine Runtime 提供 AI 核枚举、架构 ID、TCM 大小和 RVV/IME/AME/VME 能力查询。共享内存分配改用固定 2 KiB 粒度并保证 2 KiB 对齐。

**重要性**　运行时可以查询硬件特征后再选择内核与缓冲区策略。

**风险与限制**　发行版收缩了导出符号。直接依赖私有 C++ 符号的程序需要迁移。

### 4.3 工具 & 产品｜[sg2044\_sophgo-edk2\_v3.1.0](https://github.com/sophgo/sophgo-edk2/releases/tag/sg2044_sophgo-edk2_v3.1.0)

北京时间：2026-12-14 19:46:07｜来源类型：官方 GitHub Release｜事件状态：已发布。

**事实**　算能发布 SG2044 UEFI/BIOS 3.1.0，改由板级配置控制 BMC 设置页面，并由各板 DSDT 描述设备可见性。同期 SG2042 3.1.0 统一启用 ACPI 构建并更新 ZSBL。

**重要性**　带管理控制器的 RISC-V 服务器和开发板可以使用按机型拆分、带校验和的固件。

**风险与限制**　应匹配具体板型及对应镜像。发行说明未给出所有板型的实机回归结果。

关联来源　[sg2042\_sophgo-edk2\_v3.1.0](https://github.com/sophgo/sophgo-edk2/releases/tag/sg2042_sophgo-edk2_v3.1.0)。

### 4.4 工具 & 产品｜[v1.31.1+spacemit.a0](https://github.com/spacemit-com/onnxruntime/releases/tag/1.31.1%2Bspacemit.a0)

北京时间：2026-12-14 13:10:44｜来源类型：官方 GitHub Release｜事件状态：已发布。

**事实**　进迭时空发布 ONNX Runtime 1.31.1 基础库，提供 RISC-V Linux、RISC-V OpenHarmony 和 x86-64 Linux 归档，并说明修复了 OpenHarmony 推理路径中的线程栈溢出。

**重要性**　模型部署可按平台获取基础库，SpacemiT 执行提供程序拥有独立制品。

**风险与限制**　基础库包不含厂商执行提供程序。归档涵盖的系统与 Python wheel 支持范围各自限定。

### 4.5 工具 & 产品｜[Version 0.4.0（版本 0.4.0）](https://github.com/espressif/esp-riscv-trace/releases/tag/v0.4.0)

北京时间：2026-12-15 03:32:24｜来源类型：官方 GitHub Release｜事件状态：已发布。

**事实**　Espressif 的 RISC-V 跟踪解码器 0.4.0 新增对第 2 版 esptrace 容器流的解码。

**重要性**　可以用新版工具读取这一格式的执行跟踪，衔接芯片与固件调试。

**风险与限制**　本次发布说明确认解码器能力，具体设备的采集支持由固件和硬件决定。

### 4.6 工具 & 产品｜[tinker-v0.43.0](https://github.com/riseproject-dev/python-wheels/releases/tag/tinker-v0.43.0-20261214135405)

北京时间：2026-12-14 21:54:12｜来源类型：官方 GitHub Release｜事件状态：已发布。

**事实**　RISE Python 包索引列出 tinker 0.43.0 的 riscv64 wheel，文件标记 cp311-abi3，并列出 manylinux_2_34 与 manylinux_2_39 平台标签。

**重要性**　RISC-V Linux 上的 Tinker Python 客户端有了可核验的二进制分发。

**风险与限制**　已确认索引条目和 Release 资产，端到端安装及服务调用未实测。

### 4.7 模型 & 技术｜[ggml-spacemit: fuse dense Q4\_1 and Q4\_K short batches（ggml-spacemit：融合稠密 Q4\_1 和 Q4\_K 短批次）](https://github.com/spacemit-com/llama.cpp/pull/105)

北京时间：2026-12-14 11:53:03｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　进迭 llama.cpp 后端在 K3 的 IME2 路径为 Q4_1/Q4_K 融合 2–4 行短批次。K=2048、N=4096、4 行与 4 workers 的图计算用例约由 0.94 ms 降至 0.32 ms，相关用例与逐行结果逐位一致。

**重要性**　面向短批推理的量化内核可以复用权重并保留相同的数值结果。

**风险与限制**　测试来自 K3、Bianbu 4.0、GCC 15.2 与 Spert 0.6.3 的特定图计算形状，整模收益需独立测量。

### 4.8 模型 & 技术｜[Interrupts: hypervisor interrupt gaps (VSEI from hgeip, WFI wake, VS enables, trap-value zeroing)（中断：Hypervisor 中断覆盖缺口（来自 hgeip 的 VSEI、WFI 唤醒、VS 使能、陷阱值清零））](https://github.com/riscv/riscv-arch-test/pull/3319)

北京时间：2026-12-14 23:24:02｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　RISC-V 架构测试新增访客外部中断来源、WFI 定时唤醒、VS 中断屏蔽以及陷阱值清零覆盖。同批 H 扩展测试还增加了 VS/VU 模式下的 Zawrs 等待与委派场景。

**重要性**　扩展虚拟化组件和 CPU 实现的规范一致性验证范围。

**风险与限制**　不同测试要求 H、Sstc 或访客外部中断支持，部分 QEMU 配置已有显式排除项。

关联来源　[Zawrs: add group H, the WRS tests in VS-mode and VU-mode](https://github.com/riscv/riscv-arch-test/pull/3036)。

### 4.9 模型 & 技术｜[Fix 32-bit AMOs on the upper word of a 64-bit bus（修复 64 位总线高半字上的 32 位原子内存操作）](https://github.com/openhwfoundation/cva6/pull/3876)

北京时间：2026-12-15 05:51:34｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　CVA6 把 32 位原子操作数在 LSU 对齐到正确字节通道，统一 HPDcache 和 OBI 路径的数据位置，修复 OBI 高半字操作可能写入错误值的问题。

**重要性**　能避免使用该总线配置时的原子更新破坏数据。

**风险与限制**　本项为已合入的 RTL 修复，须由各下游配置集成。


## 五、AI 业界重磅

### 5.1 重磅｜[DeepSeek V4.1 Flash 进阶更新：自主执行，一步到位](https://api-docs.deepseek.com/zh-cn/news/news261214/)

北京时间：2026-12-14 19:39:37｜来源类型：DeepSeek 官方发布说明与模型仓库｜事件状态：已发布。

**事实**　DeepSeek 将网页端、App 与 API 切换到 V4.1-Flash-1214，调用方式延续。官方称这一版由 NVIDIA GPU 与昇腾 950DT 联合训练，针对并行工具调用、长程电脑操作与任务耗时作了优化，并公开模型权重。

**重要性**　同一 API 可用新检查点，团队可以对照旧版复测编程和工具编排的质量及耗时。

**风险与限制**　电脑操作依赖相应框架和权限。官方基准结论受测试任务和框架配置限制。

### 5.2 重磅｜[Meet the new Gemini agent, built to stay steps ahead（认识全新的 Gemini 智能体，旨在始终领先几步）](https://blog.google/innovation-and-ai/products/gemini-app/new-gemini-agent/)

北京时间：2026-12-15 01:00:00｜来源类型：官方博客｜事件状态：开始推出。

**事实**　Google 面向美国、加拿大、澳大利亚和韩国开始推出 Gemini Agent，将主动提醒、跨应用操作与后台网页任务放进同一持续会话。后台网页任务使用 Google Cloud Agent Compute Engine 的独立隔离虚拟机。Gemini Live 新能力覆盖 70 多种语言。

**重要性**　消费者智能体可以在持续上下文中组合个人应用和异步任务执行。

**风险与限制**　Agent 首批地区有限。Google Messages 接入还处在即将推出的 Android beta 阶段，部分商务操作限美国。

### 5.3 重磅｜[Meet Skydive（认识 Skydive）](https://openai.com/index/meet-skydive/)

北京时间：2026-12-15 02:00:00｜来源类型：官方博客｜事件状态：开始推出。

**事实**　OpenAI 在 ChatGPT 的 macOS 桌面端开始推出 Skydive。用户可用语音或文字让它操作桌面应用，并在执行时补充指令或改变方向。官方称速度超过原有 ChatGPT 电脑操作能力的 10 倍。

**重要性**　将电脑操作纳入低延迟的人机协作，便于在任务执行途中校正方向。

**风险与限制**　首批面向部分地区的 Pro 用户及全球 Business Premium 用户。速度比较沿用 OpenAI 自身测试口径。

### 5.4 重磅｜[Chat and Work are now in one place（Chat 和 Work 现已集中在一处）](https://help-lb.openai.com/en/articles/6825453-chatgpt-release-notes#:~:text=Chat%20and%20Work%20are%20now%20in%20one%20place)

北京时间：2026-12-15 02:00:00｜来源类型：OpenAI 官方发行说明｜事件状态：开始推出。

**事实**　OpenAI 开始合并 ChatGPT 的 Chat 与 Work 标签页。用户可在同一对话使用问答、云端文件与浏览器操作。Plus、Pro、Business 分批上线，ChatGPT 与 Codex 共享使用额度。

**重要性**　长任务和日常对话使用同一入口，用量边界会影响同时使用 ChatGPT 和 Codex 的用户。

**风险与限制**　Enterprise 列为后续推出。桌面应用继续保留独立 Codex 入口，Instant 文本聊天不计共享额度。

### 5.5 重磅｜[海光信息发布新一代DCU产品“深算四号”，已向重点客户送样验证](https://www.thepaper.cn/newsDetail_forward_34697304)

北京时间：2026-12-14 21:14:30｜来源类型：澎湃新闻原创报道｜事件状态：公开披露，已送样。

**事实**　澎湃新闻报道，海光正式披露新一代多芯粒加速器 DCU-4G 与超节点设计。海光称该方案支持 CPU 与 DCU 一致性互联，并已向部分客户和合作伙伴提供工程样片。

**重要性**　配套超节点方案瞄准大模型训练和预填充、解码分离的云端推理。

**风险与限制**　产品还在客户验证及生态适配阶段，尚无规模化销售收入，发行披露未给出可独立对照的性能数值。

### 5.6 模型 & 技术｜[SenseNova 6.9 Flash 正式发布：让创作走向立体，让智能迈向现实](https://sensetime.com/cn/news/sensenova-6-9-flash-launch-20261214-1902)

北京时间：2026-12-14 18:50:58｜来源类型：商汤官方公告｜事件状态：已发布。

**事实**　商汤发布 SenseNova 6.9 Flash，演示与 Blender 协同生成可编辑的三维场景，以及通过代码生成动态影像。商汤称 Seko 已接入该模型，城市方舟巡飞智控平台也已接入自部署的 SenseNova 6.9 Flash。

**重要性**　同一个模型把空间理解、可编辑的三维预演与动态内容生成接到实际应用流程。

**风险与限制**　场景效果来自官方演示。Seko 的 3D 导演台仍在内测，2027 年的国产芯片推理比例是目标。

### 5.7 模型 & 技术｜[Kling 4.5 Preview is Now Live! Subscribers Get Early Access（Kling 4.5 Preview 已上线！订阅用户可抢先体验）](https://kling.ai/blog/kling45preview-is-now-live-subscribers-get-early-access)

北京时间：2026-12-14 23:11:08｜来源类型：官方博客｜事件状态：预览版开放。

**事实**　可灵向订阅用户开放 Kling 4.5 Preview，支持单次生成最长 45 秒的视频，带对白、音乐及音效。部分企业及开发者可访问 API，另提供 Draft Mode 供先行预览。

**重要性**　时长和草稿模式改变了多镜头视频的制作与试错流程。

**风险与限制**　当前为预览版，API 开放范围有限，复杂镜头一致性仍应按实际项目复测。

### 5.8 深度洞见｜[60 Minutes Transcript: Anthropic CEO Dario Amodei on the promises and perils of AI（《60 分钟》访谈实录：Anthropic CEO Dario Amodei 谈 AI 的前景与风险）](https://www.cbsnews.com/news/anthropic-ceo-dario-amodei-on-promises-and-perils-of-ai-60-minutes-transcript/)

北京时间：2026-12-14 08:00:00｜来源类型：CBS《60 分钟》原始访谈实录｜事件状态：实录发布。

**事实**　CBS 发布《60 分钟》节目访谈实录。Amodei 谈到模型难以解释以及行业加速研发的压力。据 CBS 主持人转述，Amodei 称自己已放缓 Anthropic 的 AI 研发步伐，并呼吁政府监管。

**重要性**　节目原始对话提供了 Anthropic CEO 如何解释能力评估和治理难题的上下文。

**风险与限制**　关于模型和行业竞争的分析是受访者的观点。访谈在节目发布前录制。

### 5.9 深度洞见｜[NVIDIA TensorRT LLM Delivers Fastest MLPerf v6.1 RL Training on NVIDIA Vera Rubin（NVIDIA TensorRT LLM 在 NVIDIA Vera Rubin 上实现最快的 MLPerf v6.1 RL 训练）](https://developer.nvidia.com/blog/nvidia-tensorrt-llm-delivers-fastest-mlperf-v6-1-rl-training-on-nvidia-vera-rubin/)

北京时间：2026-12-15 01:00:00｜来源类型：官方博客｜事件状态：发布工程复盘。

**事实**　NVIDIA 的新技术文章拆解了已发布的 MLPerf Training v6.1 GRPO 结果。64 卡配置的典型 rollout 约 140 秒，解码占一半以上，工具约占 5%。文章说明了如何用训练步时延反推 rollout 并发与 prefill/decode 资源。

**重要性**　强化学习的 rollout 服务需要让生成节奏跟上训练器，并支持训练时在线更新权重。

**风险与限制**　基准结果在 11 月已发布。本次新增的是工程拆解，数字来自特定的 Qwen3.5 397B GRPO 工作负载。

## 六、总结与趋势观察

1. **导入与编译需要覆盖更多真实模型形状。** IREE 提供前端导入插件入口，ExecuTorch Arm 的符号化切片和池化支持则扩大了可编译范围。两处变化分别落在模型导入和降低阶段。 [2.3](https://github.com/iree-org/iree/pull/25445)、[1.6](https://github.com/pytorch/executorch/pull/26645)
2. **低精度内核的收益取决于具体形状和硬件。** TorchInductor 在 RTX A4000 上对选定矩阵形状测量了原生 16 位融合连续 GEMM 内核。K3 IME2 的数据来自特定矩阵形状、量化格式和短批宽度的推理图计算用例。 [1.3](https://github.com/pytorch/pytorch/commit/25d764bde56ebb13095b87900f009dcf6bf389ab)、[4.7](https://github.com/spacemit-com/llama.cpp/pull/105)
3. **电脑操作逐步进入可用产品。** Gemini Agent 把后台网页工作置于隔离环境，Skydive 面向桌面交互，DeepSeek 新检查点通过框架调用电脑操作。三者分别限定了可用地区、套餐或执行环境。 [5.2](https://blog.google/innovation-and-ai/products/gemini-app/new-gemini-agent/)、[5.3](https://openai.com/index/meet-skydive/)、[5.1](https://api-docs.deepseek.com/zh-cn/news/news261214/)

## 附录：信源说明

正文采用项目官方仓库、官方论坛、官方发布说明、原始访谈实录和媒体原创报道，涉及 PyTorch、ExecuTorch、LLVM、IREE、Triton、TileLang、RISC-V 架构测试及相关软硬件项目。性能数据沿用原来源的设备、软件配置与测试负载，预览版和讨论状态以各自原件为准。

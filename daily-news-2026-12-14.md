# Codex 技术情报每日动态（2026-12-14）

调研窗口：北京时间（2026-12-13 04:07:02，2026-12-14 06:00:25]。
覆盖方向：PyTorch 生态、LLVM／MLIR、Triton／TileLang、RISC-V 软硬件与 AI 业界。
信息口径：公告与报道按首次发布时间记载，技术讨论标明具体回复时间，项目变更以公开发行或合入时间为准。

## 今日要闻

- [Scientific American 报道 OpenAI 数学手稿的外部复核，Michael Rubinstein 公布核验结果，扩展黎曼假设的 Lean 形式化通过检查。](https://www.scientificamerican.com/article/math-war-erupts-as-openai-undercuts-anthropic-proof-claims/)
- [RISE 的 Python 索引开始提供 vLLM 0.31.0 和 0.32.0 的 riscv64 wheel。](https://github.com/riseproject-dev/python-wheels/releases/tag/vllm-v0.32.0-20261213113446)
- [Clang 的 OpenCL MXFP4/MXFP8 提案明确了 ABI 命名和 LLVM 转换路径。](https://discourse.llvm.org/t/93120/3)

## 今日索引

- **一、PyTorch 生态核心动态**　TorchInductor 调整双索引内核的工作区分配，ExecuTorch 扩展量化视觉导出并修复外部权重加载。
- **二、LLVM/MLIR 最新进展**　Clang 进一步明确 MXFP4/MXFP8 的转换路径。MLIR 更新分片缺陷记录，扩展 Mem2Reg，并讨论 fast-math 的标志传递。
- **三、Triton & TileLang 技术动态**　RuyiAI 正式发布带 fork 提交标识的 Triton-RISC-V wheel，Intel XPU 改进别名分析和循环界限推理。
- **四、RISC-V 核心新闻**　RISE 提供 vLLM、SAPIEN 和 Megatron Core 的 riscv64 wheel。Linux、CVA6 和香山各有内核或验证进展。
- **五、AI 业界重磅**　OpenAI 数学手稿获独立报道，扩展黎曼假设的 Lean 形式化通过具名检查。算能更新 CV84X6 推理服务，ACE Music 改进本地客户端运行配置。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[\[inductor\] dual\_index\_dtype\_kernels: allocate what only the int64 version uses in its branch (#208537)（\[inductor\] dual\_index\_dtype\_kernels：在 int64 版本的分支内分配仅该版本使用的内容（#208537））](https://github.com/pytorch/pytorch/commit/8f7b4eabdf8df8d8f5751646ac91b595bda3e669)

北京时间：2026-12-14 03:18:14｜来源类型：官方 GitHub 主干提交｜事件状态：已进入主干。

**事实**　TorchInductor 把仅由 int64 索引内核使用的中间缓冲和工作区移到该分支分配。提交说明中，GB200 上强制让两个索引分支选择不同归约策略时，旧代码使 int32 路径比关闭双版本慢 11%–16%。

**重要性**　此改动让常见尺寸的 int32 路径保留寄存器归约，减少额外的中间结果写回。

**风险与限制**　数字来自特意分开归约策略的受带宽限制的用例，适用范围限于这组实验。

关联来源　[\[inductor\] dual\_index\_dtype\_kernels: allocate what only the int64 version uses in its branch](https://github.com/pytorch/pytorch/pull/208537)。

### 1.2 模型 & 技术｜[CUDA: enable vision with TorchAO 8da4w Solo and DFlash exports（CUDA：让 TorchAO 8da4w Solo 和 DFlash 导出支持视觉输入）](https://github.com/pytorch/executorch/pull/26607)

北京时间：2026-12-13 15:39:15｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　ExecuTorch 的 CUDA 图外投机解码导出可以为 TorchAO 8da4w 的 Solo 和 DFlash 挂载 GGUF 视觉编码器。A100 上两个合成用例均跑通图像预填充与同会话后续解码。配套 PR 增加 CUDA 对 GGUF Q4_1、Q8_0 线性权重的打包与降级路径。

**重要性**　图像预填充可与量化解码器和投机草稿共用导出链路。

**风险与限制**　CUDA DFlash 仍用 BF16 KV 缓存。原件给出功能测试，吞吐和真实模型质量仍待验证。

关联来源　[CUDA: lower packed Q4\_1 and Q8\_0 GGUF linear weights](https://github.com/pytorch/executorch/pull/26606)。

### 1.3 模型 & 技术｜[Fix program lifetime and .ptd loading bugs in Module（修复 Module 中的 Program 生命周期和 .ptd 加载错误）](https://github.com/pytorch/executorch/pull/25412)

北京时间：2026-12-13 08:07:48｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　ExecuTorch 让共享的 Program 持有其加载器，捆绑模型的缓冲区也由共享所有权保护。以现有 Program 创建 Module 时，加载流程会读取外部 .ptd，失败后可重新加载修复过的文件。

**重要性**　同一 Program 可跨 Module 生命周期复用，降低外部权重部署中的错误和资源生命周期风险。

**风险与限制**　使用 BufferDataLoader 借用外部内存的调用方仍需维持底层缓冲区有效。

### 1.4 模型 & 技术｜[\[MLX\] Support GGUF Q4\_1 and Q8\_0 linear weights（\[MLX\] 支持 GGUF Q4\_1 和 Q8\_0 线性权重）](https://github.com/pytorch/executorch/pull/26605)

北京时间：2026-12-13 13:21:44｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　MLX 后端将 GGUF Q4_1、Q8_0 线性权重降为现有的 32 元素分组仿射量化矩阵乘。PR 作者报告在 Metal 上通过了三个合成文件的 PTE 导出和执行对比。

**重要性**　Apple GPU 路径可以保留这两种 GGUF 线性权重的打包表示。

**风险与限制**　验证基于合成线性层。嵌入权重仍沿用原路径。

### 1.5 模型 & 技术｜[Add Cadence w8a32 split GRU operator (#25195)（添加 Cadence w8a32 拆分 GRU 算子（#25195））](https://github.com/pytorch/executorch/pull/25195)

北京时间：2026-12-14 00:20:43｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　ExecuTorch 增加 Cadence 的拆分 GRU 单步算子，两个独立 GRU 分别读取交错输入和各一半隐藏状态。融合路径采用 int8 权重及偏置和 FP32 激活。

**重要性**　Cadence 模型导出可以在单帧递归网络中用量化算子覆盖这段计算。

**风险与限制**　融合条件为 batch 与序列长度都为 1，且每个分组的输入和隐藏尺寸为 4 的倍数。其他形状会展开为两个 FP32 aten.gru。

### 1.6 模型 & 技术｜[Keep the threadpool when a new one cannot be created（无法创建新线程池时保留原线程池）](https://github.com/pytorch/executorch/pull/25416)

北京时间：2026-12-13 08:08:10｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　ExecuTorch 的线程池重置会先尝试创建新线程池。若 pthreadpool 的创建调用返回空指针，重置返回 false 并保留已有线程池。重置与销毁中的相关日志移出锁区。

**重要性**　创建调用返回空指针时，已有线程池得以保留，避免后续推理因线程池被清空而中止。

**风险与限制**　工作线程未能启动时，重置仍可返回 true。ThreadPool::run 内部仍有持锁日志，回调查询同一线程池仍需留意重入。


## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[\[RFC\]\[OpenCL\] Support for cl\_ext\_ocp\_mxfp4\_mxfp8\_types (OCP MXFP4/MXFP8 types) in Clang（\[RFC\]\[OpenCL\] 在 Clang 中支持 cl\_ext\_ocp\_mxfp4\_mxfp8\_types（OCP MXFP4/MXFP8 类型））](https://discourse.llvm.org/t/93120/3)

北京时间：2026-12-14 05:03:58｜来源类型：LLVM 官方论坛｜事件状态：讨论新进展。

**事实**　提案为 OpenCL C 3.0 增加 E2M1、E4M3、E5M2、E8M0 四种 OCP MX 存储类型及其向量形式。haorxie 在最新回复中说明，拟沿用 Itanium ABI 名称改编规则，数值转换直接走现有 LLVM arbitrary.fp intrinsic，初案无需 pragma。

**重要性**　前端 ABI 和转换路径具体化后，低精度存储可沿 Clang 到 SPIR-V 的路径评审实现。

**风险与限制**　仍处 RFC 阶段。提案支持加载、存储、位解释和显式转换，MX 算术未列入。

### 2.2 模型 & 技术｜[Reporting about 25 bugs in MLIR's shard partitioning and MPI lowering（报告 MLIR 分片划分与 MPI 降级中的约 25 个缺陷）](https://discourse.llvm.org/t/93025/4)

北京时间：2026-12-14 01:01:55｜来源类型：LLVM 官方论坛｜事件状态：讨论新进展。

**事实**　讨论用未分片结果对照分片后经 MPI/LLVM 执行的结果，覆盖 Linalg、TOSA、halo 和不均匀分片。本次作者公开逐项状态表，确认早期四项修补已合并，并给 C8 提交单独修补。

**重要性**　显式分片与 MPI 降级可以按状态表区分错误代码、崩溃和验证器问题。

**风险与限制**　原作者区分了已提交问题、重复报告和尚未复测项目。状态表记录的最新主干哈希仅供查阅，未在该主干重跑全部样例。

关联来源　[Status](https://github.com/KushagraGupta02/mlir-shard-mpi-bug-reports/blob/main/STATUS.md)、[\[mlir\]\[tosa\] Partition tosa.matmul in shard-partition](https://github.com/llvm/llvm-project/pull/252007)。

### 2.3 模型 & 技术｜[\[RFC\]\[mlir\]\[Linalg\]\[Vector\] Fast-math flags on Linalg and Vector ops（\[RFC\]\[mlir\]\[Linalg\]\[Vector\] Linalg 和 Vector 算子上的 fast-math 标志）](https://discourse.llvm.org/t/92764/35)

北京时间：2026-12-13 20:24:48｜来源类型：LLVM 官方论坛｜事件状态：讨论新进展。

**事实**　RFC 提议统一 Linalg 与 Vector 的 fast-math 语义及变换中的标志传递。FedericoBruzzone 在最新回复中提出，命名算子可内部携带标志列表，由各自的变换检查并传播，暂不写入文本 IR，默认沿用 reassoc 和 contract。

**重要性**　方案涉及 Linalg 转 Vector 时归约重排和乘加融合的语义，也涉及下游是否会看到文本 IR 变化。

**风险与限制**　回复是待讨论的实现方向，接口和默认语义仍需评审。

关联来源　[\[RFC\]\[mlir\]\[Linalg\]\[Vector\] Fast-math flags on Linalg and Vector ops](https://discourse.llvm.org/t/92764)。

### 2.4 模型 & 技术｜[\[mlir\]\[memref\]\[mem2reg\] Support expand\_shape and collapse\_shape aliases（\[mlir\]\[memref\]\[mem2reg\] 支持 expand\_shape 和 collapse\_shape 别名）](https://github.com/llvm/llvm-project/pull/232535)

北京时间：2026-12-14 03:04:00｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　MLIR Mem2Reg 现在可提升经 memref.expand_shape 和 memref.collapse_shape 访问的缓冲区，并使用 vector.shape_cast 转换别名槽。支持与静态或动态子视图组合。

**重要性**　带 reshape 视图的缓冲区有机会消除内存往返，保留 SSA 数据流。

**风险与限制**　元素映射或数量无法保持的重排会被拒绝，动态子视图写入范围之外的元素会保留。

### 2.5 模型 & 技术｜[\[LAA\] Use bidirectional diff checks for accesses not covering the step.（\[LAA\] 为覆盖步长不足的访问采用双向差值检查）](https://github.com/llvm/llvm-project/pull/235509)

北京时间：2026-12-13 04:53:35｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　LLVM Loop Access Analysis 在访问宽度小于步长且两侧大小不同时，沿两个方向检查跨迭代重叠。

**重要性**　这修正了交错访问组改变 lane 顺序时的依赖漏判，关系到含不同宽度内存访问的循环向量化正确性。

**风险与限制**　影响集中在这条差值检查路径。未观察到全局性能数据。

### 2.6 模型 & 技术｜[\[RISCV\]\[GISel\] Support icmp of scalable pointer vectors（\[RISCV\]\[GISel\] 支持可伸缩指针向量的 icmp）](https://github.com/llvm/llvm-project/pull/251909)

北京时间：2026-12-14 03:22:35｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　RISC-V GlobalISel 将可伸缩指针向量上的 G_ICMP 设为合法，在选指令时以整数向量形式比较。配套改动也允许这类向量的 G_IMPLICIT_DEF。

**重要性**　两项改动覆盖 RVV 指针向量构造和比较，减少相关 IR 回退到 SelectionDAG 的情况。

**风险与限制**　此支持覆盖这两类节点，其他指针向量操作仍依赖各自的选指令实现。

关联来源　[\[RISCV\]\[GISel\] Make G\_IMPLICIT\_DEF of scalable pointer vectors legal](https://github.com/llvm/llvm-project/pull/251929)。

### 2.7 模型 & 技术｜[Import distinct named sharding meshes deterministically in ImportShardingsPass.（在 ImportShardingsPass 中确定性地导入不同的命名分片网格。）](https://github.com/openxla/xla/commit/f1a578fbbacc8c90381645dffadad8665efda100)

北京时间：2026-12-13 15:00:27｜来源类型：官方 GitHub 主干提交｜事件状态：已进入主干。

**事实**　XLA 的 ImportShardingsPass 按 IR 首次出现顺序保留各个 NamedSharding 网格。单设备分片优先处理，并为相应设备保留网格。

**重要性**　混用多种设备排序的模块可避免设备 ID 选择随哈希种子变化，也可保留各自的网格身份。

**风险与限制**　改动发生在分片导入阶段。后续通信开销由具体设备布局和编译策略决定。

### 2.8 工具 & 产品｜[\[mlir\]\[python\] Make the source install directory configurable（\[mlir\]\[python\] 让源文件安装目录可配置）](https://github.com/llvm/llvm-project/pull/251338)

北京时间：2026-12-13 12:27:19｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　MLIR 增加 MLIR_PYTHON_SOURCE_INSTALL_DIR，同时控制实际安装与 CMake 导出的路径。默认仍为 src/python。

**重要性**　Conda 等打包流程可以用一个设置协调 Python 绑定源码目录与消费端的 CMake 配置。

**风险与限制**　自定义目录需由下游打包参数显式设置。默认行为及既有路径保持一致。


## 三、Triton & TileLang 技术动态

### 3.1 工具 & 产品｜[triton-riscv 2026-12-13-11b5b8d（triton-riscv 2026-12-13-11b5b8d）](https://github.com/RuyiAI-Stack/triton-riscv/releases/tag/release/20261213-11b5b8d)

北京时间：2026-12-13 16:54:45｜来源类型：官方 GitHub Release｜事件状态：已发布。

**事实**　RuyiAI 在 GitHub 发布基于 11b5b8d 的常规版本，附 x86_64 和 riscv64 的 CPython 3.12 abi3 wheel。此前的 nightly 指向同一提交，本次 wheel 版本后缀从日期标记改为 riscv11b5b8d。

**重要性**　常规发行的 wheel 带有 fork 提交标识，便于下游按版本和架构锁定制品。

**风险与限制**　这一条记录的是发行状态变化。riscv64 资产的标签为 manylinux_2_39，发行入口是 RuyiAI 自己的 GitHub。

关联来源　[Nightly 2026-12-12-11b5b8d](https://github.com/RuyiAI-Stack/triton-riscv/releases/tag/nightly/20261212-11b5b8d)。

### 3.2 模型 & 技术｜[\[AliasAnalysis\] Locate memory ops through the operands their effects name（\[AliasAnalysis\] 通过内存效应指明的操作数定位内存操作）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9068)

北京时间：2026-12-13 19:14:25｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　Intel XPU 后端按操作声明的全局内存读写效应追踪指针。未指明具体操作数的效应保守视为可能与所有全局内存访问别名，多指针操作可通过原先会失败的分析。

**重要性**　默认缓存控制分析能处理这类 IR，避免漏记某些全局内存访问。

**风险与限制**　没有精确效应的操作会令分析更保守，并可能让部分加载失去缓存提示。

### 3.3 模型 & 技术｜[\[Analysis\] Handle divui and signed overflow in symbolic bounds.（\[Analysis\] 在符号界限分析中处理 divui 和有符号溢出。）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9132)

北京时间：2026-12-13 17:03:20｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　Intel Triton 后端扩展符号界限推理以识别无符号 divui，并在成立时利用有符号加法不会溢出的事实。

**重要性**　对于带 K > 0 假设的 GEMM，分析可以据此证明某些向上取整的循环至少执行一次。

**风险与限制**　结论依赖实际符号约束；原件没有给出端到端加速数据。


## 四、RISC-V 核心新闻

### 4.1 模型 & 技术｜[Re: \[PATCH\] ACPI: RISC-V: Fix false warning in cppc\_read\_ffh() for same-CPU reads（回复：\[PATCH\] ACPI：RISC-V：修复 cppc\_read\_ffh() 在同一 CPU 上读取时的误告警）](https://lore-kernel.gnuweeb.org/linux-riscv/20261213205300.GA3779338@ax162/)

北京时间：2026-12-14 04:53:00｜来源类型：Linux RISC-V 原始邮件｜事件状态：讨论新进展。

**事实**　初始补丁修正 CPPC 在调度 tick 内读取同 CPU 的 FFH 计数器时被误告警的问题。Nathan Chancellor 在新回复中确认 Clang 的 linux-next 构建仍因此失败，建议只在跨 CPU 调用的分支内检查其返回值，并把修正并回原补丁以便 stable 回移。

**重要性**　反馈明确了 RISC-V ACPI 频率计量修复的 Clang 构建与回移风险。

**风险与限制**　邮件给出建议差异，尚待维护者决定是否合入及回移。

### 4.2 工具 & 产品｜[vllm-v0.32.0（vllm-v0.32.0）](https://github.com/riseproject-dev/python-wheels/releases/tag/vllm-v0.32.0-20261213113446)

北京时间：2026-12-13 19:34:52｜来源类型：官方 GitHub Release｜事件状态：已发布。

**事实**　RISE 发布 vLLM 0.32.0 的 riscv64 wheel。其 Python 包索引同时列出 0.31.0 和 0.32.0 的 cp311-abi3、manylinux_2_39 构建，并链接到各自的发行资产。

**重要性**　依赖 RISC-V 软件分发的推理环境可以固定已公布的 ABI 和包版本。

**风险与限制**　索引与资产可以确认分发。可运行的模型、算子覆盖和实机性能仍以部署环境为准。

关联来源　[Links for vllm](https://pypi.riseproject.dev/simple/vllm/)、[vllm-v0.31.0](https://github.com/riseproject-dev/python-wheels/releases/tag/vllm-v0.31.0-20261213113408)。

### 4.3 工具 & 产品｜[sapien-v3.0.3（sapien-v3.0.3）](https://github.com/riseproject-dev/python-wheels/releases/tag/sapien-v3.0.3-20261213125723)

北京时间：2026-12-13 20:57:33｜来源类型：官方 GitHub Release｜事件状态：已发布。

**事实**　RISE 为 SAPIEN 3.0.3 发布 CPython 3.11 至 3.14 的 manylinux_2_39 riscv64 wheel，并在公开索引列出四种构建。构建使用针对 riscv64 适配的 PhysX 源码。

**重要性**　为 RISC-V 上的机器人仿真提供可获取的 Python 制品。

**风险与限制**　支持边界以四个解释器标签为准。发行记录没有给出机器人物理仿真的实机性能。

关联来源　[Links for sapien](https://pypi.riseproject.dev/simple/sapien/)、[sapien: add riscv64 build workflow](https://github.com/riseproject-dev/python-wheels/pull/5105)。

### 4.4 工具 & 产品｜[megatron-core-v0.20.1（megatron-core-v0.20.1）](https://github.com/riseproject-dev/python-wheels/releases/tag/megatron-core-v0.20.1-20261213092823)

北京时间：2026-12-13 17:28:27｜来源类型：官方 GitHub Release｜事件状态：已发布。

**事实**　RISE 为 Megatron Core 0.20.1 发布 CPython 3.12 和 3.13 的 manylinux_2_39 riscv64 wheel。其配方构建 pybind11 的 helpers_cpp 数据集扩展，并使用索引中的 Triton 做导入验证。

**重要性**　分发覆盖了包含原生数据集扩展的训练依赖，适合核查 RISC-V 上的软件栈可装配性。

**风险与限制**　现有记录证明 wheel 分发和导入检查。分布式训练及具体加速器支持仍需另外验证。

关联来源　[Links for megatron-core](https://pypi.riseproject.dev/simple/megatron-core/)、[megatron-core: add riscv64 build workflow](https://github.com/riseproject-dev/python-wheels/pull/5119)。

### 4.5 模型 & 技术｜[Route read responses by the arbiter grant index（按仲裁器的授权索引分发读响应）](https://github.com/openhwfoundation/cva6/pull/3849)

北京时间：2026-12-14 01:47:48｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　CVA6 的 HPDcache AXI 读响应改用仲裁器返回的授权索引区分指令和数据缓存。原先用请求内容推测来源，可能把数据缓存回填送到指令缓存。

**重要性**　响应归属现在与实际仲裁结果一致，涉及共享 AXI 端口的 RTL 正确性。

**风险与限制**　现有 RV64 回归结果保持一致，提交者说明这组回归未覆盖触发错误的竞争场景。

### 4.6 模型 & 技术｜[Test that a wrong-path fetch never reads a non-idempotent region（测试错误路径取指绝不读取非幂等区域）](https://github.com/openhwfoundation/cva6/pull/3840)

北京时间：2026-12-14 01:50:49｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　CVA6 为错误路径取指增加 Verilator 回归和前端断言，验证不应发出对非幂等区域的取指请求。原有的权限修复已由更早变更引入。

**重要性**　这项新增验证覆盖了投机取指与具有副作用的区域之间的边界，可防止后续 RTL 回归。

**风险与限制**　报告的结果来自 fpga_linux_cv32a6 配置的验证环境。此次合入增加测试和断言。

### 4.7 模型 & 技术｜[docs: memory-safety 新增 RISC-V CFI 扩展测试脚本](https://github.com/OpenXiangShan/XiangShanLab/pull/210)

北京时间：2026-12-13 22:27:45｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　XiangShanLab 的 NEMU 验证入口增加四种配置，可对照测试无 CFI、仅 Zicfiss、仅 Zicfilp 与同时启用两项扩展，四种配置共享客户机内核。项目将 12 月 10 日的测量作为基线记录，本次合入的是测试入口与结果对照。

**重要性**　同一仿真环境中可以分别核对影子栈和 landing pad 的防护表现。

**风险与限制**　结果仅适用于项目给定的软件与模拟器。不同 C 库及链接方式也会造成部分差异。

### 4.8 工具 & 产品｜[fix(xspdb): use self.dut in the interactive run loop（fix(xspdb)：在交互运行循环中使用 self.dut）](https://github.com/OpenXiangShan/XiangShan/pull/7171)

北京时间：2026-12-13 11:46:04｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　香山 kunminghu-v3 的 XSPdb 调试器修复交互模式从首个提示符继续执行时的 NameError，继续后会通过当前实例推进被测设计。

**重要性**　恢复昆明湖验证和单步调试的一条交互路径。

**风险与限制**　作者以替身 DUT 核验继续执行，尚未提供完整 Picker DUT 构建与实机结果。


## 五、AI 业界重磅

### 5.1 重磅｜[Math war erupts as OpenAI undercuts Anthropic proof claims（OpenAI 削弱了 Anthropic 的证明主张，引发数学较量）](https://www.scientificamerican.com/article/math-war-erupts-as-openai-undercuts-anthropic-proof-claims/)

北京时间：2026-12-13 08:20:00｜来源类型：Scientific American 原始采访报道｜事件状态：报道已刊发，独立 Lean 检查已完成。

**事实**　Scientific American 刊出对外部数学家的独立采访，报道部分证明已获复核，另一些证明仍有待解决的问题。滑铁卢大学的 Michael Rubinstein 公布了对 Dedekind ζ 函数扩展黎曼假设 Lean 形式化的独立检查。最后一项检查于北京时间 12 月 13 日 06:16:44 通过，完成记录于 06:19:08 提交。作为背景，OpenAI 的 12 份模型生成手稿已于北京时间 12 月 13 日 01:28:30 随 PR 合入公开主干，涉及 abc 猜想、Schanuel 猜想和扩展黎曼假设。

**重要性**　公开日志和提交记录把这项独立复核落实到可以重跑的形式化文件。

**风险与限制**　机器检查的结果适用于 Lean 文件中的形式化陈述。形式化陈述与手稿中的数学命题是否完全对应，仍需专家核读。

关联来源　[OpenAI 手稿合入记录](https://github.com/openai/math/pull/8)、[Rubinstein 的核验日志](https://mrubinst.github.io/openai-erh-lean-check/)、[核验完成记录](https://github.com/mrubinst/openai-erh-lean-check/commits/main.atom)。

### 5.2 模型 & 技术｜[cv84x6-llm-server v0.6.72（cv84x6-llm-server v0.6.72）](https://github.com/sophgo/sophon-tools/releases/tag/cv84x6-llm-server-v0.6.72)

北京时间：2026-12-13 22:14:00｜来源类型：官方 GitHub Release｜事件状态：已发布。

**事实**　算能发布 CV84X6 推理服务 0.6.72，修复 Qwen3.6-35B-A3B 在长上下文预填充中的设备卡死，并为 Qwen3.8-27B 加入可选的自适应 MTP-1 门控。发行说明记录了指定实机上的原生与 HTTP 回归结果。

**重要性**　这版针对实时推理服务中长输入和投机解码的稳定性，既有 DFSS 模型卷可继续用在这次服务端升级中。

**风险与限制**　发布资产为 arm64 服务程序。验证和吞吐数据来自厂商指定板卡、模型及组合。

### 5.3 工具 & 产品｜[v0.1.2（v0.1.2）](https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/tag/v0.1.2)

北京时间：2026-12-13 16:16:37｜来源类型：官方 GitHub Release｜事件状态：已发布。

**事实**　ACE Music v0.1.2 的本地客户端可查看正在使用的后端、设备与内存限制，调整音频预算和 vLLM 缓存。Turing GPU 默认用 FP16，规划阶段在三个后端统一过滤音乐 token。

**重要性**　改动让本地音乐模型的运行配置更透明，并对旧一代 GPU 给出明确的默认精度。

**风险与限制**　这次更新发布的是本地工具。作为背景，ACE Music 已于北京时间 12 月 11 日公开模型权重。各平台性能取决于实际后端、显存与配置。

关联来源　[ACE Music 模型卡](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash)、[DiT 权重文件提交历史](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/commits/main/dit/weights.safetensors)。

## 六、总结与趋势观察

- **量化模型的部署路径继续细分。** ExecuTorch 在 CUDA 图外投机解码中加入 GGUF 视觉编码器，并为 Apple GPU 保留更多打包权重格式。两条路径支持的模型形态和验证设备各有边界。 [CUDA 视觉导出](https://github.com/pytorch/executorch/pull/26607)、[MLX 权重降级](https://github.com/pytorch/executorch/pull/26605)。
- **RISC-V 的可分发制品扩展到推理、仿真和训练依赖。** vLLM、SAPIEN 和 Megatron Core 已有独立的 riscv64 wheel，解释器版本和平台标签仍随包而异。 [vLLM](https://github.com/riseproject-dev/python-wheels/releases/tag/vllm-v0.32.0-20261213113446)、[SAPIEN](https://github.com/riseproject-dev/python-wheels/releases/tag/sapien-v3.0.3-20261213125723)、[Megatron Core](https://github.com/riseproject-dev/python-wheels/releases/tag/megatron-core-v0.20.1-20261213092823)。
- **分片与向量变换更依赖显式语义。** XLA 保留不同网格的设备排序。MLIR 的 fast-math 讨论正在明确归约重排和融合权限如何传到向量化结果。 [XLA 网格导入](https://github.com/openxla/xla/commit/f1a578fbbacc8c90381645dffadad8665efda100)、[MLIR fast-math](https://discourse.llvm.org/t/92764/35)。

## 附录：信源说明

技术记录来自 PyTorch、LLVM／MLIR、OpenXLA、Intel XPU、CVA6、香山和 Linux RISC-V 邮件列表，发行与软件包信息以项目 Release 和 RISE 索引为准。行业信息来自正式发行、Scientific American 的原始采访报道。实验数字适用于原来源列明的设备、输入和配置。RFC 与邮件讨论反映当时的设计状态。

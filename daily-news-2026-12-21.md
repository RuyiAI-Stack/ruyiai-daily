# Codex 技术情报每日动态（2026-12-21）

调研窗口为北京时间 2026-12-20 04:43:40.789 至 2026-12-21 06:00:27.156722，左开右闭。  
覆盖方向包括 PyTorch 生态、LLVM/MLIR、Triton & TileLang、RISC-V 软硬件和 AI 业界。  
信息口径以正式发行、原始报道、技术讨论及项目合入记录为准。性能数据与故障复现均标明适用条件。

## 今日要闻

- [Linux 7.4 正式发布，RISC-V KVM 在释放内存管理锁之前刷新已撤销映射的地址翻译。](https://kernel.googlesource.com/pub/scm/linux/kernel/git/torvalds/linux/+/refs/tags/v7.4)
- [据 CNBC 报道，美国参议院通过包含 AI 芯片出口管制措施的立法，仍待众议院审议。](https://www.cnbc.com/2026/12/20/senate-passed-chip-export-control-bills-nvidia-scandal-china.html)
- [LLD 的 COFF 优化分支在一个 181 GB 输入的游戏客户端上将链接时间从 602 秒降至 158 秒，作者正征求上游意见。](https://discourse.llvm.org/t/93248)

## 今日索引

- **一、PyTorch 生态核心动态**　Inductor 修正视图与原地写入的冲突，ExecuTorch 补齐量化注意力参数检查。
- **二、LLVM/MLIR 最新进展**　LLD 公布 COFF 链接优化实验，StableHLO 简化构图，RISC-V 后端加入可伸缩向量浮点比较。
- **三、Triton & TileLang 技术动态**　Triton 收到 TMA 对齐与 Blackwell 编译问题报告，Intel 后端按运行时行距选择块读取路径。
- **四、RISC-V 核心新闻**　Linux 7.4 发布，香山 XSAI 接入五种低精度格式，进迭时空公开本地意图决策 SDK。
- **五、AI 业界重磅**　美国参议院通过芯片出口管制立法，AICon 披露淘宝研发团队引入智能体后的交付数据。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[\[CPU\] \`scaled\_dot\_product\_attention\` is wrong when the queries are sliding windows (\`unfold\`) and keys/values are not（\[CPU\] 查询为滑动窗口（\`unfold\`）而键和值不是时，\`scaled\_dot\_product\_attention\` 结果错误）](https://github.com/pytorch/pytorch/issues/210496)

北京时间 2026-12-21 04:56:14｜来源类型 项目问题报告｜事件状态 作者报告，待确认

报告者用 unfold 从序列中取出重叠窗口作为查询，键和值保持连续。在 Apple M4 上，PyTorch 2.16.0 的 CPU 注意力结果与只把查询改成连续布局的对照相差最大约 1.76。

用同一组数值改变内存布局，就能检查模型导入前后的注意力结果是否一致。报告还列出了 x86-64 复现环境。根因尚待确认，不能外推到 GPU 实现。

### 1.2 模型 & 技术｜[\[FSDP2\] Rank-divergent execution order of nested fully\_shard modules silently mixes parameter shards during all-gather（\[FSDP2\] 嵌套 fully\_shard 模块在不同秩上的执行顺序不一致，会在 all-gather 时静默混合参数分片）](https://github.com/pytorch/pytorch/issues/210490)

北京时间 2026-12-21 03:03:24｜来源类型 项目问题报告｜事件状态 作者报告，待确认

两张 A100 上的复现使用两个独立分片的子模块。两个进程调用顺序相反，参数总数与类型却相同。报告者称两次聚合均完成，两个权重均值都成了 1.5，预期分别为 1 和 2。

分布式训练中，通信顺利完成仍可能掩盖模块顺序不一致。复现基于 2.16.0+cu132，跟帖者还在索取自包含示例。

### 1.3 模型 & 技术｜[\[inductor\] Keep no-ops on views of buffers the graph mutates (#209911)（\[inductor\] 保留图会修改的缓冲区视图上的空操作 (#209911)）](https://github.com/pytorch/pytorch/commit/2a659a6cec501cdbac221e14a8d551f2cd7b31b3)

北京时间 2026-12-21 05:49:32｜来源类型 主干提交｜事件状态 已进入主干

Inductor 删除乘 1、加 0 等操作前，会检查视图和被原地改写的缓冲区是否共享存储。原先先复制视图再更新 KV 缓存时，编译结果可能静默返回更新后的值。

torch.compile 和 AOTInductor 都需要保留读取旧值的语义。检查没有区分写入先后，部分本可消除的计算也会保留。

### 1.4 模型 & 技术｜[Custom SDPA checks its inputs before the kernel reads them, and its PyTorch wrappers report its failures (#27024)（自定义 SDPA 在内核读取前检查输入，其 PyTorch 包装函数报告失败 (#27024)）](https://github.com/pytorch/executorch/pull/27024)

北京时间 2026-12-21 04:16:09｜来源类型 项目 PR｜事件状态 已合并

ExecuTorch 补齐量化注意力对 V 缩放因子、零点及布局的检查。三个 PyTorch 包装函数现在检查内核返回状态，失败时抛出 RuntimeError，避免返回未初始化或过期的张量。

此前部分缺参输入会导致程序中止，错误布局也可能导致越界读取。每行传入多组 KV 参数的调用会被拒绝，现有调用方需检查量化粒度。

### 1.5 模型 & 技术｜[\[inductor\] make lowerings accept SymInts for magic methods (#209425)（\[inductor\] 让魔术方法的降级过程接受 SymInt (#209425)）](https://github.com/pytorch/pytorch/commit/ebe6272a1b947b14158b75c6ad662c3be82813fd)

北京时间 2026-12-20 16:44:09｜来源类型 主干提交｜事件状态 已进入主干

Inductor 允许通过 symint_args 选择直接从 FX 节点元数据读取 SymInt，并让魔术方法的降级逻辑采用这条路径。

追查动态形状在 FX 和后端之间的传递时，可以区分原始符号整数与转换后的表达式。当前仅处理符号标量参数，返回值仍转回 SymPy。

### 1.6 模型 & 技术｜[\[PyObject dispatch\] Hand calls to \_\_torch\_dispatch\_\_ handlers directly (#203661)（\[PyObject 分派\] 将调用直接交给 \_\_torch\_dispatch\_\_ 处理程序 (#203661)）](https://github.com/pytorch/pytorch/commit/de268c7708b0143066180781e049a8a9186205ab)

北京时间 2026-12-21 02:47:53｜来源类型 主干提交｜事件状态 已进入主干

在 TorchDispatchMode 或带有张量子类参数的顶层自定义算子调用中，PyObject 快速路径直接调用 Python 处理程序，省去经 C++ 分派器往返转换的步骤。作者测得单次调用约从 6.5 微秒降到 4 微秒。[同系列还在快速路径中直接记录 RecordFunction 事件，减少开启性能分析时的回退。](https://github.com/pytorch/pytorch/commit/e36f18a30d315072d808c125ecbabc22fea1c4a2)

小算子密集的程序更容易受益于减少分派开销。数字只对应作者的调用测试，不能直接换算为整网提速。

### 1.7 模型 & 技术｜[\[reland\]\[inductor\]\[rocm\] Share the static launcher's static-LDS check with AOTI HIP launches (#210118)（\[重新合入\]\[inductor\]\[rocm\] 让 AOTI HIP 启动共用静态启动器的静态 LDS 检查 (#210118)）](https://github.com/pytorch/pytorch/commit/1069c6a803ceca957febd4008595fb3cd44ce6c3)

北京时间 2026-12-20 07:23:17｜来源类型 主干提交｜事件状态 已进入主干

AOTInductor 保存 HIP 内核时，与静态启动器共用版本和内核描述符检查。若代码对象已预留所需的片上共享内存，启动时就不再重复申请。

这解决了回移静态分配机制的 fbTriton 3.9 上，GEMM 等内核因双重预留而限制并发的问题。版本检查通过后，若能从 AMDGCN 汇编或代码对象中读出静态 LDS 预留量，还要确认它足以满足内核需求。若两处都读不到预留量，则沿用版本检查结果。

## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[LLD (COFF) performance optimizations to upstream（拟提交上游的 LLD（COFF）性能优化）](https://discourse.llvm.org/t/93248)

北京时间 2026-12-21 05:08:15｜来源类型 技术社区｜事件状态 作者提出上游合入方案

aganea 提议让 LLD 并行合并符号，在合并调试信息时流式写出 PDB。其分支在含 2 万个目标文件、181 GB 输入的非 Unity 构建游戏客户端上，将链接时间从 602 秒降至 158 秒，峰值工作集从 109.7 GB 降至 37.3 GB。

这组实验显示，大型 Windows 构建可以同时压低链接时间与内存峰值。归档成员选择将向 MSVC 靠拢，旧行为需用兼容选项。clang.exe 的 ThinLTO 样例仅从 179.2 秒降至 176.6 秒。

### 2.2 模型 & 技术｜[\[RFC\] Freestanding Support in libc++ and libc++abi（\[RFC\] libc++ 和 libc++abi 的独立环境支持）](https://discourse.llvm.org/t/93246)

北京时间 2026-12-21 03:22:21｜来源类型 技术社区｜事件状态 RFC 征求意见

提案为 libc++ 与 libc++abi 分别增加可配合使用的 freestanding 构建开关，默认关闭共享库和线程等依赖，在配置阶段拒绝与文件系统、本地化等选项冲突的组合。

裸机目标可以用一套明确的构建约定减少下游补丁。方案仍要求使用方提供必要的 C 库实现，并链接两个 C++ 静态库。

### 2.3 模型 & 技术｜[The generic MLIR mem2reg pass doesn't seem work on non-flattened ClandIR（通用 MLIR mem2reg pass 似乎无法用于未展平的 ClandIR）](https://discourse.llvm.org/t/93240/2)

北京时间 2026-12-21 01:41:54｜来源类型 技术社区｜事件状态 讨论新进展

原帖希望在保留 CIR 结构化循环的同时把局部内存访问提升到 SSA。bruteforceboy 解释，直接复用通用 mem2reg 可能需要让 CIR 操作实现 PromotableRegionOpInterface，也可考虑专用变换。

需要在结构化 IR 上做数据流分析时，先展平会改变后续变换可见的结构。回复者将其列为个人技术判断，尚无上游实施承诺。

### 2.4 模型 & 技术｜[Add shape-inferred and typed-scalar overloads to StablehloBuilder.（为 StablehloBuilder 添加形状推断和带类型标量的重载。）](https://github.com/openxla/stablehlo/pull/3106)

北京时间 2026-12-20 11:13:19｜来源类型 项目 PR｜事件状态 已合并

StablehloBuilder 允许按目标形状构造广播、省略全为 1 的切片步长，并可直接用 MLIR 类型指定点积的首选元素类型或构造标量常量。

手工把模型操作映射到 StableHLO 时，可以少写一层类型和形状转换。变动位于构图接口，后端仍需支持生成的操作和数据类型。

### 2.5 模型 & 技术｜[\[mlir\]\[affine\] Implement ValueBoundsOpInterface for affine.parallel（\[mlir\]\[affine\] 为 affine.parallel 实现 ValueBoundsOpInterface）](https://github.com/llvm/llvm-project/pull/254556)

北京时间 2026-12-20 18:21:49｜来源类型 项目 PR｜事件状态 已合并

MLIR 根据各个归纳变量的上下界映射和步长推导并行循环边界，复用 affine.for 的计算逻辑。

后续重写可以据此证明某个 affine.if 条件在所有迭代中成立，进而消除冗余判断。当前推导跳过归约结果。

### 2.6 模型 & 技术｜[\[PJRT\] Support dynamic shape metadata and tail padding alignment in chunked transfers.（\[PJRT\] 在分块传输中支持动态形状元数据和尾部填充对齐。）](https://github.com/openxla/xla/pull/55786)

北京时间 2026-12-20 06:42:01｜来源类型 项目 PR｜事件状态 已合并

PJRT 让带有对齐元数据前缀的有界动态张量和需要尾部填充的布局，在主机与设备之间双向分块传输。元数据和填充可随原有 DMA 处理。

这类张量此前会退回整张量暂存，影响大张量传输时的内存需求。适用范围取决于布局与前缀的对齐条件，未给出统一的吞吐增幅。

### 2.7 模型 & 技术｜[\[RISCV\]\[GISel\] Support scalable vector fcmp（\[RISCV\]\[GISel\] 支持可伸缩向量 fcmp）](https://github.com/llvm/llvm-project/pull/254441)

北京时间 2026-12-20 17:58:57｜来源类型 项目 PR｜事件状态 已合并

RISC-V GlobalISel 允许把可伸缩浮点向量比较翻译成 G_FCMP。oeq、olt、ole 和 une 使用导入的模式，ogt 和 oge 通过交换操作数处理。

针对 RVV 生成代码时，这几种比较可进入 GlobalISel 的指令选择路径。还要检查具体元素类型的向量支持，其他谓词尚未合法化。

### 2.8 模型 & 技术｜[\[RISCV\] Experimentally support worlds extensions（\[RISCV\] 实验性支持 Worlds 扩展）](https://github.com/llvm/llvm-project/pull/254427)

北京时间 2026-12-20 14:00:36｜来源类型 项目 PR｜事件状态 已合并

LLVM 在机器码层加入 Smwid、Smlwid、Smlwidlist、Smwiddeleg 和 Sswid 的实验性支持，配套更新目标特性、汇编测试和 Clang 扩展列表。

工具链可以开始按 Worlds 0.9 草案检查扩展标记和汇编输入。这仍是实验性接口，不能据此推断处理器或操作系统已经实现完整隔离机制。

### 2.9 模型 & 技术｜[\[mlir\]\[sparse\] Do not treat an index-only kDenseOp as single-condition（\[mlir\]\[sparse\] 不将仅含索引的 kDenseOp 视为单一条件）](https://github.com/llvm/llvm-project/pull/251095)

北京时间 2026-12-21 00:43:05｜来源类型 项目 PR｜事件状态 已合并

当 Linalg 操作体只由 linalg.index 构成时，稀疏化器曾因没有输入操作数而错误进入稠密存储路径，构建 memref.store 时崩溃。新判断排除了这一情形。

从索引生成稀疏输出的模型可避开这条编译崩溃路径。修正针对特定表达式分类，其他稀疏布局仍需分别验证。

## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[\[triton\_kernels\] is\_tma\_compliant accepts views with misaligned data pointers（\[triton\_kernels\] is\_tma\_compliant 接受数据指针未对齐的视图）](https://github.com/triton-lang/triton/issues/13357)

北京时间 2026-12-21 00:59:38｜来源类型 项目问题报告｜事件状态 作者报告，待确认

在 H100 的复现中，BF16 矩阵按列偏移一个元素后，行步长仍满足 16 字节对齐，首地址却偏移了 2 字节。矩阵乘法选中 TMA 路径，随后在主机创建 TensorDescriptor 时触发断言。

接收切片张量的内核需要分别检查步长和首地址，否则无法及时回退。作者用主干 triton_kernels 搭配 3.6.0 运行时和导入兼容代码验证。建议的检查仍待上游确认。

### 3.2 模型 & 技术｜[\[Blackwell\] \`TritonGPUHoistTMEMAlloc\` fails without a diagnostic when a loop's last iteration does a second \`tl.dot\` on the accumulator and then resets it（\[Blackwell\] 当循环最后一次迭代对累加器执行第二次 \`tl.dot\` 再将其重置时，\`TritonGPUHoistTMEMAlloc\` 失败且未给出诊断）](https://github.com/triton-lang/triton/issues/13351)

北京时间 2026-12-20 16:48:40｜来源类型 项目问题报告｜事件状态 作者报告，待确认

报告者在主干 73f70d61b48b 上做了编译对照。末次迭代再次执行点积并清零累加器时，sm_100 在提升张量内存分配的 pass 中失败。去掉清零后编译通过，sm_90 两种情况都通过。

最小用例把问题缩小到累加器生命周期和编译目标的组合。测试只编译内核，没有测量 Blackwell 硬件运行表现。

### 3.3 模型 & 技术｜[\[MaterializeBlockPointer\] Check a runtime stride's pitch for block IO loads（\[MaterializeBlockPointer\] 检查块 I/O 加载中运行时步长对应的行距）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9181)

北京时间 2026-12-20 14:54:23｜来源类型 项目 PR｜事件状态 已合并

Intel 后端在进入循环前验证运行时行距的对齐、24 位范围和整行宽度。若条件不满足，执行不带块 I/O 标记的循环副本。

此前带提示的零步长、负步长或过大步长可能产生错误结果，甚至令 GPU 挂起。行首地址仍需满足独立的对齐要求，符合行距条件并不保证启用块读取。

### 3.4 模型 & 技术｜[\[triton\] Keep the logical row width for statistics beside padded factories（\[triton\] 统计运算与填充后的工厂操作并存时保留逻辑行宽）](https://github.com/pytorch/helion/pull/5602)

北京时间 2026-12-20 15:16:22｜来源类型 项目 PR｜事件状态 已合并

Helion 修正 Triton 和 TileIR 路径中把填充宽度当成样本数的情况。例如 96 列扩至 128 个物理通道后，均值仍应除以 96。作者在 B200 上测得，宽度 96 时 RMSNorm 输入梯度最大误差从 0.392 降至 0.000001 以下。

填充影响的不只是尾部元素，还可能改变整行的归一化梯度。修正覆盖能证明切片宽度的调用，显式范围和部分多轴场景仍沿用既有布局。

### 3.5 模型 & 技术｜[\[Intel\] Fix OptimizeReductionLocality and make it a per-kernel option（\[Intel\] 修复 OptimizeReductionLocality 并将其设为逐内核选项）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9337)

北京时间 2026-12-20 22:40:45｜来源类型 项目 PR｜事件状态 已合并

Intel 后端改用精确保持行主序的 reshape，使归约局部性优化通过验证。作者报告在 B580 上，头维度为 128 的非因果 FP8 FlashAttention 前向测试快了 16% 至 20%。

内核和自动调优器可以独立选择是否启用该优化。头维度为 64 的 FP16 前向样例反而慢了 4% 至 12%，开关默认关闭。

## 四、RISC-V 核心新闻

### 4.1 重磅｜[Linux 7.4（Linux 7.4）](https://kernel.googlesource.com/pub/scm/linux/kernel/git/torvalds/linux/+/refs/tags/v7.4)

北京时间 2026-12-21 04:38:16｜来源类型 内核正式标签｜事件状态 正式版已发布

Linus Torvalds 发布 Linux 7.4。该版本的 RISC-V KVM 在撤销客户机物理地址映射时，会[先刷新已处理范围的 TLB，再释放 mmu_lock](https://github.com/torvalds/linux/commit/20bca73f7af4c9eae0e3a0c52a45549c9c910523)。

这样可避免并发失效操作看到页表项已清空，却仍有旧地址翻译留在缓存中。这项修正针对二阶段映射的失效顺序，发行版内核是否包含它取决于具体版本。

### 4.2 模型 & 技术｜[\[RFC PATCH 0/7\] RISC-V: KVM: Migrate SBI PMU hardware counter state（\[RFC PATCH 0/7\] RISC-V：KVM：迁移 SBI PMU 硬件计数器状态）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107401.html)

北京时间 2026-12-20 22:46:27｜来源类型 Linux RISC-V 邮件列表｜事件状态 RFC 补丁征求意见

作者在客户机运行 perf stat 时迁移虚拟机，迁移后读取计数器触发非法指令。方案通过 ONE_REG 让虚拟机管理器在源端停下 vCPU，保存计数器绑定、计数值、快照页地址和运行状态，再在目的端恢复。

持续采集性能数据的工作负载需要在迁移后保持计数器与事件的对应关系。接口仍在讨论，现有管理器需增加保存与恢复逻辑。

### 4.3 模型 & 技术｜[\[PATCH 0/7\] RISCV: KVM: add SBI SSE extension support（\[PATCH 0/7\] RISCV：KVM：增加 SBI SSE 扩展支持）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107388.html)

北京时间 2026-12-20 22:07:18｜来源类型 Linux RISC-V 邮件列表｜事件状态 补丁提议

七个补丁为 KVM 增加 SBI 监管者软件事件支持，调整 vCPU 重置和事件初始化时机，并允许事件处理结束后直接恢复客户机执行。

客户机启用对应事件后，可通过 LOCAL_PMU_OVERFLOW 接收性能计数器溢出通知。该系列仍处于评审阶段，事件可用性还取决于 vCPU 配置。

### 4.4 模型 & 技术｜[\[PATCH v2\] riscv: dts: spacemit: k3: Mark the ACLINT SSWI and MSWI nodes as reserved（\[PATCH v2\] riscv：dts：spacemit：k3：将 ACLINT SSWI 和 MSWI 节点标为保留）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107383.html)

北京时间 2026-12-20 20:22:16｜来源类型 Linux RISC-V 邮件列表｜事件状态 补丁提议

K3 同时提供 IMSIC 和 ACLINT 核间中断设备。补丁作者指出，内核选择受设备树顺序影响，互换两个节点可能令 IMSIC 初始化失败，连带影响下游设备中断。

第二版提议把 SSWI 和 MSWI 节点标为 reserved，让监管模式与机器模式统一使用 IMSIC。MTIMER 节点保持不变，方案只针对 K3 的设备树。

### 4.5 工具 & 产品｜[Release v2026.12.r12（发布 v2026.12.r12）](https://github.com/OpenXiangShan/NEMU/releases/tag/v2026.12.r12)

北京时间 2026-12-20 17:51:36｜来源类型 项目发行记录｜事件状态 正式版已发布

香山 NEMU 发布八个预编译共享库，覆盖 xs、xs-dual、xs-kmhv2 和 xs-kmhv2-dual，每种配置都有 ref 与 ref-debug 两个变体。

使用差分测试的团队可以按核配置选择普通或调试参考库，固定复现环境。发行说明列出的构建平台是 Ubuntu 20.04，参考库不提供实芯片性能结论。

### 4.6 工具 & 产品｜[mpich-v5.0.3（mpich-v5.0.3）](https://github.com/riseproject-dev/python-wheels/releases/tag/mpich-v5.0.3-20261220212853)

北京时间 2026-12-21 05:28:59｜来源类型 项目发行记录｜事件状态 正式版已发布

RISE 发布面向 riscv64 的 MPICH 5.0.3 wheel，文件标签为 py3-none-manylinux_2_39_riscv64。

采用匹配 Linux 用户空间的分布式计算环境可以直接评估这份二进制包。平台标签限定了系统兼容范围，不能据此认定多节点通信或特定网络互连已经通过验证。

### 4.7 模型 & 技术｜[feat(matrix): integrate five block-scaled MMA formats and scale transfers（feat(matrix)：集成五种分块缩放 MMA 格式和缩放因子传输）](https://github.com/OpenXiangShan/XSAI/pull/205)

北京时间 2026-12-20 11:55:39｜来源类型 项目 PR｜事件状态 已合并

香山 XSAI 将分块缩放矩阵操作数接入译码、计算、写回和差分测试。数据与缩放因子分开加载到同一编号的寄存器，mmacc 读取两部分并用 FP32 累加。新增格式包括 NVFP4、MXFP4、MXINT4 和两种 MXFP8。

低精度矩阵软件现在需要同时管理数据和缩放因子。原 mla.whole 编码已对应 mlascale.whole，含整寄存器搬运的旧二进制需要用更新后的汇编器重新汇编。

### 4.8 模型 & 技术｜[feat(intent): provide the native intent SDK and Python wheel（feat(intent)：提供原生意图 SDK 和 Python wheel）](https://github.com/spacemit-com/model-zoo-intent/commit/000566a79c878841d751f8fc8af13dad8377d7a1)

北京时间 2026-12-21 00:04:21｜来源类型 主干提交｜事件状态 已进入主干

进迭时空公开意图决策 SDK，C++ 和 Python 共用 IntentEngine 接口。默认多语言 Laya 通过 ONNX Runtime 和 SpaceMIT EP 推理，Kev 则使用 GGUF 和 llama-server。Go2 使用单独的微调权重。[Robot SDK 清单已注册 Intent 和 VoiceKit，二者分组独立。](https://github.com/spacemit-robotics/manifest/pull/37)

机器人应用可以复用请求解析和结果解码，在本地切换后端并校验离线模型缓存。仓库中的 K3 测量来自 10 月 29 日，不能作为 Go2 微调权重的验收数据。该提交也没有证明公共包索引已上架。

### 4.9 模型 & 技术｜[feat(software): integrate xsai-blas, standalone ggml-xsai and PP256 validation（feat(software)：集成 xsai-blas、独立 ggml-xsai 和 PP256 验证）](https://github.com/OpenXiangShan/xsai-env/pull/9)

北京时间 2026-12-20 18:53:05｜来源类型 项目 PR｜事件状态 已合并

xsai-env 将 xsai-blas、llama.cpp 后端和性能模拟器固定到配套版本，提供主机、RISC-V Linux 与裸机的构建测试入口，并区分 Linux PP256 和合成图回放。

这使算子测试和整图回放可以共用同一版本的模拟器。零权重合成图的周期数不能换算成板端吞吐量，完整客户机启动与物理映射首次写入仍未验证。

### 4.10 模型 & 技术｜[Vector exclusions: skip the test data of an excluded test（向量排除规则：跳过被排除测试的测试数据）](https://github.com/riscv/riscv-arch-test/pull/3477)

北京时间 2026-12-20 12:23:36｜来源类型 项目 PR｜事件状态 已合并至 act4 分支

架构测试在排除超出 ELEN 或 VLEN 的向量用例时，现在同时推进测试数据指针。作者估计，在 ELEN 为 32 的目标上，此前有约 1.5 万个用例读取了错位的标量输入。

Sail 运行的是同一段测试程序，即使双方结果一致，原定的边界值组合也可能没有被测到。这影响测试覆盖的可信度，无法由此推断处理器执行有误。

### 4.11 模型 & 技术｜[perf(oceanus): admit Directory and Data Storage reads early（perf(oceanus)：提前接收目录和数据存储区的读取请求）](https://github.com/OpenXiangShan/XSCache/pull/134)

北京时间 2026-12-20 17:31:39｜来源类型 项目 PR｜事件状态 已合并至开发分支

香山 XSCache 的 dev-oceanus-draft 分支允许分配请求时提前读目录，确认命中时提前申请数据读取。两项机制独立配置，默认均开启。

在作者给出的无争用、本地 ReadShared 命中时序中，首个 32 字节数据块从第 10 周期提前到第 8 周期。计时起点是 L2 接受请求的时刻。该时序要求权限充足且没有上游客户端，不能当作 CPU 端到端实测。

### 4.12 模型 & 技术｜[H: write test PTEs after the guest identity map（H：在客户机恒等映射之后写入测试页表项）](https://github.com/riscv/riscv-arch-test/pull/3329)

北京时间 2026-12-20 12:37:10｜来源类型 项目 PR｜事件状态 已合并至 act4 分支

RISC-V 架构测试调整了页表写入顺序，避免恒等映射覆盖专门构造的页表项。此前在 K3 对应布局中，部分用例即使通过，也可能触发了 VS 阶段页故障，而非目标客户机页故障。

修正让虚拟化测试检查预期的异常路径，降低误判处理器实现的风险。作者以链接地址 0x110000000 的 Sail 配置验证了 Shtvala 隐式访问用例。

### 4.13 模型 & 技术｜[feat(asr): expose local thread count and K3 A100 core selection（feat(asr)：开放本地线程数和 K3 A100 核心选择）](https://github.com/spacemit-com/model-zoo-asr/pull/29)

北京时间 2026-12-20 23:56:45｜来源类型 项目 PR｜事件状态 已合并

进迭时空的 AsrConfig 新增线程数和 A100 逻辑核心列表，支持该功能的 SenseVoice、Zipformer 构建会把选择传给每个 SpaceMIT EP 会话。[语音合成侧也为 Matcha 和 Kokoro 增加了会话级选核。](https://github.com/spacemit-com/model-zoo-tts/pull/28)

语音识别和合成同时运行时，应用可以分别指定计算资源，空列表沿用默认分配。作者在 Bianbu 4.0.6 与 SpaceMIT EP 2.0.8 上做了原生构建和离线配置验证，未测实际线程放置或推理延迟。

### 4.14 模型 & 技术｜[fix(ext): remove EBREAK-only breakpoint params from Sstvala and Shvstvala（fix(ext)：从 Sstvala 和 Shvstvala 移除仅适用于 EBREAK 的断点参数）](https://github.com/riscv/riscv-unified-db/pull/3054)

北京时间 2026-12-20 16:11:38｜来源类型 项目 PR｜事件状态 已合并

RISC-V 统一数据库撤销了两项强制参数约束。这些参数只决定 ebreak 和 c.ebreak 是否记录虚拟地址，原约束会让合法配置无法通过扩展校验。

配置工具可把软件断点与触发器断点的要求分开处理。改动限于 YAML 约束，异常处理模型对两类断点的区分仍有后续工作。

## 五、AI 业界重磅

### 5.1 重磅｜[Senate approves AI chip export control bills amid Nvidia scandal, sends to House（美国参议院在英伟达丑闻之际批准 AI 芯片出口管制法案，送交众议院）](https://www.cnbc.com/2026/12/20/senate-passed-chip-export-control-bills-nvidia-scandal-china.html)

北京时间 2026-12-21 01:39:54｜来源类型 CNBC 原始报道｜事件状态 参议院通过，待众议院审议

据 CNBC 报道，美国参议院以一致同意方式通过芯片出口管制立法。参议员沃伦办公室称，文本纳入了 AI Overwatch、Chip Security 和 MATCH 三项法案的部分内容。

这让先进 AI 芯片出口审查与执行措施进入众议院审议阶段。报道发布时完整文本尚未公开，具体适用范围和生效时间仍不确定。

### 5.2 深度洞见｜[AICon 2026 北京站落幕：近 90 位嘉宾共探 AI Agent 规模化落地与工程边界](https://www.infoq.cn/article/KXiE4f3RDyxdaekZcblZ)

北京时间 2026-12-20 15:33:42｜来源类型 InfoQ 主办方报道｜事件状态 主办方发布会议回顾

InfoQ 发布 AICon 北京站回顾。淘宝在会上介绍了两个团队的研发实践。淘宝从代码、配置和运行日志中提取可核验的事实，再按业务场景整理成规则供智能体取用。智能体在隔离的仿真环境中测试并验证修复。需求文档、技术方案、代码和用例逐项达标后才进入下一阶段。

团队报告，数百个需求的交付实践中，周期从 21 天缩短到 5.97 天，AI 需求覆盖度为 62%。这是团队披露的流程改造结果，仍有人参与评审和纠错，不能把全部变化归因于模型。

### 5.3 深度洞见｜[a16z’s Martin Casado has been so successful in AI, he’s building his own Westworld（a16z 的 Martin Casado 在 AI 领域如此成功，以至于他正在打造自己的《西部世界》）](https://techcrunch.com/2026/12/20/a16zs-martin-casado-has-been-so-successful-in-ai-hes-building-his-own-westworld/)

北京时间 2026-12-21 00:10:00｜来源类型 TechCrunch 采访｜事件状态 原始采访已刊发

Martin Casado 在 TechCrunch 采访中介绍了一款持续运行的像素游戏。他希望玩家离线后角色仍能自行活动，以此评估智能体能否长期维持行为。实验中，角色会逐渐偏离任务，定时任务也会出问题，还缺少与第三方服务的集成。

这类测试可以把一次回答的质量与长时间保持状态、按计划执行的能力分开观察。这是个人原型和受访者的经验，尚无可供模型横向比较的标准化成绩。

## 六、总结与趋势观察

- **相同的形状和数值也可能走出不同的执行结果。** PyTorch 的滑动窗口案例只改变查询张量的连续性，注意力结果就发生偏移（1.1）。Triton 的列切片仍满足行步长对齐，却在创建描述符时失败（3.1）。

- **低精度矩阵验证需要同时固定指令编码和软件版本。** XSAI 复用了旧搬运指令的编码（4.7），xsai-env 则将算子库、推理后端和模拟器成组固定（4.9）。若沿用旧二进制，测试可能在加载数据时就已偏离预期，之后的数值比对也难以定位问题。

- **智能体在长任务中可能逐步偏离目标。** 淘宝把需求、设计和测试产物作为进入下一阶段的条件（5.2）。Casado 的持续游戏实验则暴露了任务偏移和调度失效（5.3）。

## 附录：信源说明

- Linux 正式标签、RISC-V 内核邮件、NEMU 和 RISE 发行记录分别说明内核版本、拟议接口和可获取的二进制产物。模拟器结果与实机数据分开解读。
- PyTorch、LLVM、StableHLO、XLA、Triton、Helion、香山和进迭时空的项目记录用于核对变更。主干合入不代表下游发行包已经包含该功能。论坛提案与问题报告反映作者的设计或复现环境。
- CNBC、InfoQ 和 TechCrunch 分别提供立法进展、主办方会议回顾和原始采访。立法阶段以报道发布时为准，企业和个人案例不代表行业平均水平。

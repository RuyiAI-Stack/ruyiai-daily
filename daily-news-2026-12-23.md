# Codex 技术情报每日动态（2026-12-23）

调研窗口为北京时间 2026-12-22 05:51:34 至 2026-12-23 06:00:27.396802，左开右闭。  
覆盖方向包括 PyTorch、LLVM/MLIR、Triton & TileLang、RISC-V 软硬件和 AI 业界。  
信息口径以项目公告、发行记录、技术讨论、主干与分支变更及媒体原始报道为准。性能数字适用于各自披露的配置。

## 今日要闻

- [openRuyi 27 LTS RC0 纳入 RuyiAI 的 PyTorch、TileLang 包和 buddy-mlir 0.1.4。](https://openruyi.cn/zh-Hans/news/2026-12/27-lts-rc0-release)
- [SGLang 1.0.1 支持推理时重复执行模型中间层，并为稠密模型加入在线 NVFP4 量化。](https://github.com/sgl-project/sglang/releases/tag/v1.0.1)
- [Linux 主线接收 RISC-V 更新，hwprobe 按用户态可用性报告扩展，并加入性能计数器委派。](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107531.html)
- [月之暗面推出 Kimi K3.2 Flash，支持百万 token 上下文，API 与权重开放仍在计划中。](https://www.ithome.com/1/045/486.htm)
- [TorchTitan 0.5.0 对齐 PyTorch 2.16，加入 Qwen3.8-Flash-Next 和 Kimi K3.1 Pro。](https://github.com/pytorch/torchtitan/releases/tag/v0.5.0)
- [Buddy Compiler 提议把 AtenOps 的 IR 断言与数值对照配对，区分过时的 IR 断言与数值错误。](https://github.com/buddy-compiler/buddy-mlir/issues/1133)
- [Intel 发布 Triton XPU 后端 3.9.1，新增 CRI 支持并将 Python 最低版本提高到 3.11。](https://github.com/intel/intel-xpu-backend-for-triton/releases/tag/v3.9.1)

## 今日索引

- **一、PyTorch 生态核心动态**　TorchTitan 更新训练模型，Torch-TensorRT 保留显式循环，Inductor 推迟编译 64 位索引内核。
- **二、LLVM/MLIR 最新进展**　Buddy 提议联合验证 IR 与数值，MLIR 出现向量化误算报告，IREE 调整 sm_86 资源上限。
- **三、Triton & TileLang 技术动态**　Intel XPU 后端发布 3.9.1，Triton 调整初始化栅栏，TileLang 修正稀疏 GQA 示例。
- **四、RISC-V 核心新闻**　openRuyi 发布 RC0，Linux 调整扩展探测，RISE 提供两组 torch CPU 包，QEMU 讨论 K3 启动模型。
- **五、AI 业界重磅**　SGLang 和 DeepSpeed 发布新版，Kimi 推出 Flash 模型，混元展示可编辑的三维场景。

## 一、PyTorch 生态核心动态

### 1.1 重磅｜[v0.5.0（v0.5.0）](https://github.com/pytorch/torchtitan/releases/tag/v0.5.0)

北京时间 2026-12-22 20:58:45｜来源类型 项目发行记录｜事件状态 正式版已发布

TorchTitan 0.5.0 对齐 PyTorch 2.16，加入 Qwen3.8-Flash-Next 125B-A6B 的按行分片逐层嵌入和静态形状稀疏选块，并为 Kimi K3.1 Pro 引入 Gated DSA。

同一训练框架现在可以试验这两类注意力设计。项目验证使用 CUDA 13.2 版 PyTorch 2.16.0，MXFP8 和 NVFP4 路径依赖 TorchAO 每夜构建。

### 1.2 模型 & 技术｜[\[inductor\] index\_put\_ with randperm-slice indices gives wrong results when the values read self（\[inductor\] 当值读取自身时，使用 randperm 切片索引的 index\_put\_ 会产生错误结果）](https://github.com/pytorch/pytorch/issues/210782)

北京时间 2026-12-22 22:38:21｜来源类型 项目问题报告｜事件状态 作者报告，待确认

报告者在 CPU 上用同一张图生成随机排列切片，再用输入张量的相邻元素计算写回值。按每次实际返回的索引重建参照，编译执行有 20 个元素与预期不符，直接执行的 64 个元素全部吻合。

索引没有重复，也可能在读完之前覆盖原值。复现针对 2.16.0 和 2.17.0.dev20261221，具体错误数量取决于排列和执行顺序。

### 1.3 模型 & 技术｜[A view of the output of torch.cond reads memory that is never written（torch.cond 输出的视图读取了从未写入的内存）](https://github.com/pytorch/executorch/issues/27177)

北京时间 2026-12-22 20:32:04｜来源类型 项目问题报告｜事件状态 作者报告，待确认

ExecuTorch 的复现中，分支通过 MoveCall 让条件节点的输出指向实际分支结果。默认消除视图复制后，视图仍指向原计划分配的存储，示例读出了零。

控制流导出需要同时验证输出和所有别名的存储关系。报告涉及 remove_view_copy 开启时的特定图，尚未确认其他后端的影响。

### 1.4 模型 & 技术｜[feat(dynamo): convert explicit scan and while loops to TensorRT（feat(dynamo)：将显式 scan 和 while 循环转换到 TensorRT）](https://github.com/pytorch/TensorRT/pull/5133)

北京时间 2026-12-22 13:01:28｜来源类型 项目 PR｜事件状态 已合并

Torch-TensorRT 将显式 scan 和 while_loop 节点转换为 TensorRT ILoop。循环体只构建一次，while_loop 在入口条件为假时返回初始值。

这让导入器能保留循环结构，避免逐轮复制网络层。scan 要求静态且非零的迭代次数。已展开的 Python 循环不会自动还原。

### 1.5 模型 & 技术｜[\[inductor\] dual\_index\_dtype\_kernels: compile the int64 version on its first launch (#209096)（\[inductor\] dual\_index\_dtype\_kernels：在首次启动时编译 int64 版本 (#209096)）](https://github.com/pytorch/pytorch/commit/9b4b6a2b4a95ae3340b80c8067aa55f3c6fc75a0)

北京时间 2026-12-23 04:41:35｜来源类型 主干提交｜事件状态 已进入主干

Inductor 将动态尺寸内核的 64 位索引版本推迟到首次调用时编译。在 GB200 的 GPT-2 动态序列训练步测试中，开启双索引产生的冷编译额外开销由 7.3% 降至 1.6%。[随后合入的改动让两个版本共用一次内核主体生成，再分别替换索引类型。](https://github.com/pytorch/pytorch/commit/2762f46e475992feaebedbaa50a76b74643473e2)

常见的小尺寸输入可以避开未使用版本的编译成本。数据是清空缓存后三次交替测试的中位数，首次越过 32 位范围仍有编译成本。

### 1.6 模型 & 技术｜[Arm backend: Limit RESCALE fusion to exact pairs（Arm 后端：把 RESCALE 融合限制在精确配对上）](https://github.com/pytorch/executorch/pull/27190)

北京时间 2026-12-23 05:50:37｜来源类型 项目 PR｜事件状态 已合并

ExecuTorch 收紧 Arm 后端的连续缩放融合。即便比例都是 1，从 INT32 缩窄到 INT8 仍可能饱和。补丁只在能证明中间结果可精确表示的条件下保留相应融合。

例如每步量化的 (127 + 127) + (−127) 应为 0，绕过中途饱和会得到 127。仍可融合的最小值和最大值路径要求匹配的有符号类型、零点和单位比例。

### 1.7 模型 & 技术｜[\[OpenReg\] Add minimal implementation for inductor integration in openreg (#185486)（\[OpenReg\] 为 openreg 添加 Inductor 集成的最小实现 (#185486)）](https://github.com/pytorch/pytorch/commit/9892f07dca357a454d25a30fc3f5a0817906372d)

北京时间 2026-12-22 20:00:05｜来源类型 主干提交｜事件状态 已进入主干

OpenReg 参考设备通过两个注册接口接入 Inductor，复用 CppScheduling 并添加内存保护包装。提交列出了加法、融合运算和输出设备检查。

新设备开发者可据此区分后端注册与自定义代码生成各自需要完成的工作。示例沿用 C++ 调度器，没有给出专用硬件上的执行性能。

### 1.8 模型 & 技术｜[\[distributed\] Add mlx5 queue export for GPU-initiated RDMA (#208874)（\[distributed\] 添加用于 GPU 发起 RDMA 的 mlx5 队列导出 (#208874)）](https://github.com/pytorch/pytorch/commit/f36926f130ebd8cd6c74beb69f8fb54666412a53)

北京时间 2026-12-23 01:58:16｜来源类型 主干提交｜事件状态 已进入主干

PyTorch 分布式模块为 mlx5 增加队列导出接口。导出前检查完成队列是否独占，以及主机是否已提交工作请求，随后把数据通路交给外部使用者。

所有权转换可阻止主机在外部接管后继续提交或轮询同一队列。该实现依赖 Linux 下的 mlx5 运行库，不能推及所有网卡。

## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[\[Testing\] Link FileCheck IR assertions with numeric validation to classify dependency-drift failures（\[测试\] 将 FileCheck IR 断言与数值验证关联，对依赖变化导致的失败进行分类）](https://github.com/buddy-compiler/buddy-mlir/issues/1133)

北京时间 2026-12-22 23:51:19｜来源类型 Buddy Compiler 设计提案｜事件状态 设计提案

Buddy Compiler 提案要求 AtenOps 测试同时检查 FileCheck 的 IR 模式和相对 PyTorch 参考输出的数值误差。只有结构检查失败而数值一致时，才建议迁移预期模式。无论结构是否吻合，数值不符都归为正确性回归。[在 buddy-mlir 9ba2f0b 和 torch 2.16.0+cpu 上，softshrink 分解后生成了 arith.select，测试却仍在查找 tosa.abs。](https://github.com/buddy-compiler/buddy-mlir/issues/1131)

双重检查还能暴露结构断言通过却算错的情况。此次复现只展示了结构差异。这是复用 run_numeric.py 的方案，尚未成为默认测试流程。

### 2.2 模型 & 技术｜[Planning bug reports from a model-based search for alias-analysis miscompiles（计划报告通过基于模型的搜索发现的别名分析误编译问题）](https://discourse.llvm.org/t/93269)

北京时间 2026-12-22 20:01:30｜来源类型 技术社区｜事件状态 主题已发布

研究者用 Lean 描述 BasicAA 答复依赖的条件，再用手写用例检查。他们提出两条待报告路径，一条涉及 OpenCL C++ 的非空假设，另一条涉及 MemorySSA 跨越循环回边后仍沿用单次迭代的判断。

在部分 GPU 地址空间中，零地址可能对应有效对象。把地址直接视作空指针会影响优化。作者称第一条可在默认 O2 复现，第二条涉及非默认优化选项。两者仍在讨论报告方式。

### 2.3 模型 & 技术｜[Seeking advice on reporting ~100 MLIR bugs found by an automated testing tool（征求关于报告自动化测试工具发现的约 100 个 MLIR 缺陷的建议）](https://discourse.llvm.org/t/92920/24)

北京时间 2026-12-22 11:42:40｜来源类型 技术社区｜事件状态 讨论新进展

原主题讨论如何分批提交自动化测试发现的问题。wildoranges 新列出五份报告，涵盖可伸缩向量、Linalg 规约、Neon 矩阵乘法、张量拼接和 TOSA 循环转换。[规约用例在 IREE CPU 后端得到 4、6、8、10，VMVX 则得到预期的 28。](https://github.com/llvm/llvm-project/issues/255124)[在 QEMU 模拟的 AArch64 上，启用 Neon 选项后，8×8 矩阵乘单位矩阵有 63 个元素不符。](https://github.com/llvm/llvm-project/issues/255127)

两个有数值对照的用例把排查范围缩小到向量化或目标指令降级。结果来自报告者指定的编译版本，Neon 用例运行在模拟器上。

### 2.4 模型 & 技术｜[\[RFC\]\[AMDGPU\] Performance-driven expansion of f32 atomic RMW on gfx12（\[RFC\]\[AMDGPU\] 在 gfx12 上按性能需求展开 f32 原子读改写）](https://discourse.llvm.org/t/92833/4)

北京时间 2026-12-22 19:59:33｜来源类型 技术社区｜事件状态 讨论新进展

提案考虑在 gfx12 上把全局 FP32 原子加展开为比较交换循环。dhuang3-amd 撤去逐操作控制，改为仅对第 12 代 ISA 设置子目标特征，并保留原有合法性检查。[arsenm 指出结果依赖具体负载，对用子目标特征控制软件策略持保留意见。](https://discourse.llvm.org/t/92833/5)

目标是减少密集原子操作对同卡其他写入的干扰。低争用时原生原子操作仍可能更快。

### 2.5 模型 & 技术｜[\[BOLT\] In-place data reordering（\[BOLT\] 原地数据重排）](https://discourse.llvm.org/t/93140/5)

北京时间 2026-12-22 15:01:29｜来源类型 技术社区｜事件状态 讨论新进展

方案把共享重定位边界的相邻对象作为一组，在原节内移动。Temantium 新增 48 轮配对试验。相对非原地重排，AArch64 的 libwebp 去符号文件缩小 4.57%，模拟 x86-64 的 FFmpeg 样本缩小 12.85%。

这组测试中，文件尺寸的收益比执行时间更一致。测试在 Apple Silicon 上的单虚拟 CPU 环境完成，x86-64 经 QEMU 模拟，部分任务变慢。

### 2.6 模型 & 技术｜[\[RISCV\]\[GISel\] Legalize the remaining scalable vector fcmp predicates（\[RISCV\]\[GISel\] 将余下的可伸缩向量 fcmp 谓词合法化）](https://github.com/llvm/llvm-project/pull/254620)

北京时间 2026-12-23 02:07:29｜来源类型 项目 PR｜事件状态 已合并

LLVM 的 RISC-V GlobalISel 将 one、ord 和 uno 展开为两次比较及掩码操作，并用有序比较取反实现相应无序谓词。

这补齐了含 NaN 语义的可伸缩向量比较路径。此次还调整了 vmnot.m 的模式表示，SelectionDAG 输出保持不变。

### 2.7 模型 & 技术｜[\[mlir\]\[xegpu\] Lower masked transfer\_read/write to load\_nd/store\_nd（\[mlir\]\[xegpu\] 将带掩码的 transfer\_read/write 降级到 load\_nd/store\_nd）](https://github.com/llvm/llvm-project/pull/252093)

北京时间 2026-12-23 05:58:14｜来源类型 项目 PR｜事件状态 已合并

MLIR 在能证明掩码仅屏蔽越界元素时，改用 XeGPU 描述符的边界检查，允许不完整的末尾分块继续降级。

之前 VectorToXeGPU 会拒绝这类带掩码的传输。读取时被屏蔽位置必须允许填零或 poison。高于二维的描述符还有最内维限制。

### 2.8 模型 & 技术｜[\[Codegen\]\[GPU\] Cap NVIDIA sm\_86 max shared memory at 99 KB（\[Codegen\]\[GPU\] 将 NVIDIA sm\_86 最大共享内存限制为 99 KB）](https://github.com/iree-org/iree/pull/25550)

北京时间 2026-12-22 23:24:47｜来源类型 项目 PR｜事件状态 已合并

IREE 把 sm_86 的每工作组共享内存上限从共用的 163 KB 下调至 99 KB，并为相应 RTX 30 系列目标拆出独立配置。

超限内核此前可能通过编译检查，却在加载可执行文件时收到 CUDA_ERROR_INVALID_VALUE。99 KB 是单个线程块约束，不能套用到其他 Ampere 目标或整个多处理器。

## 三、Triton & TileLang 技术动态

### 3.1 重磅｜[v3.9.1（v3.9.1）](https://github.com/intel/intel-xpu-backend-for-triton/releases/tag/v3.9.1)

北京时间 2026-12-22 18:45:50｜来源类型 项目发行记录｜事件状态 正式版已发布

Intel 的 Triton XPU 后端 3.9.1 增加 CRI 架构识别，启用 Proton 插桩模式，并为 Python 3.12 及以上提供 abi3 wheel。

最低 Python 版本升至 3.11，仍使用 3.10 的构建环境需要调整。CRI 的 160 和 192 两种 GRF 模式不适用于长期支持版驱动。

### 3.2 模型 & 技术｜[\[TritonGPU\]\[Blackwell\] dot operand with num\_ctas=2 uses the wrong CGA layout in ReduceDataDuplication（\[TritonGPU\]\[Blackwell\] ReduceDataDuplication 中 num\_ctas=2 的点积操作数使用错误的 CGA 布局）](https://github.com/triton-lang/triton/issues/13383)

北京时间 2026-12-22 14:56:48｜来源类型 项目问题报告｜事件状态 作者报告，待确认

报告者针对 Blackwell 构造双 CTA 点积，发现 ReduceDataDuplication 为共享存储选择了源张量的线程块排列，而目标 MMA 操作数要求另一种排列。[转置用例还报告 OptimizeDotOperands 在布局转换后为 local_alloc 选错排列。](https://github.com/triton-lang/triton/issues/13385)

两个不同的降级步骤都需要核对布局转换后的数据归属。两个用例均为 Triton 3.9.0 的编译检查，尚不能据此认定真实 GPU 已产生错误数值。

### 3.3 模型 & 技术｜[\[NVIDIA\] Emit the mbarrier initialization fence unconditionally（\[NVIDIA\] 无条件发出 mbarrier 初始化栅栏）](https://github.com/triton-lang/triton/pull/13379)

北京时间 2026-12-22 19:29:26｜来源类型 项目 PR｜事件状态 已合并

Triton 在 Gluon 和 warp 专门化路径中保留有条件的 mbarrier 初始化，但让所有线程在宽松的集群同步前执行初始化栅栏。

栅栏只约束同一线程发出的初始化操作，再选一次线程可能漏掉真正的初始化者。变动针对初始化顺序，没有改变其他同步操作的保证。

### 3.4 模型 & 技术｜[\[BugFix\]\[Example\] Fix split-KV empty split combine and KV-head mask indexing in sparse GQA decode（\[缺陷修复\]\[示例\] 修复稀疏 GQA 解码中 split-KV 空分片合并和 KV 头掩码索引）](https://github.com/tile-ai/tilelang/pull/5326)

北京时间 2026-12-22 16:37:04｜来源类型 项目 PR｜事件状态 已合并

TileLang 的变长稀疏解码示例改用负无穷标记空分片，合并时跳过它们，所有分片均为空时输出零。块掩码改按实际 KV 头索引。

旧写法会把空分片计入 softmax 分母，还可能在多组查询头共享 KV 时取错掩码。改动范围是示例内核及其回归测试，不能外推到全部注意力实现。

### 3.5 模型 & 技术｜[\[Intel\] Add a \`dot\_b\_load\_one\_k\_step\` option that loads DPAS B one K step at a time（\[Intel\] 添加每次按一个 K 步加载 DPAS B 的 \`dot\_b\_load\_one\_k\_step\` 选项）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9362)

北京时间 2026-12-22 22:34:17｜来源类型 项目 PR｜事件状态 已合并

Intel 后端允许对非转置的 DPAS B 操作数分步加载。在 B580 的 SGLang extend attention 测试中，批量为 16 和 64、头维度为 128 时，作者报告加速 3.6% 至 4.3%。

一次只加载一个 K 步，可以改变这条内核的寄存器占用方式。该选项需要显式启用。作者把类似限制扩大到其他内核时，部分 FlexAttention 测试反而变慢。

### 3.6 模型 & 技术｜[\[release/3.9.x\] Add ptxas-rubin 13.5.79 for Vera Rubin（\[release/3.9.x\] 为 Vera Rubin 添加 ptxas-rubin 13.5.79）](https://github.com/triton-lang/triton/pull/13305)

北京时间 2026-12-22 12:51:54｜来源类型 项目 PR｜事件状态 已合入 release/3.9.x

Triton 把 Rubin 混合 FP16/BF16 乘法误编译的处理回移到 3.9.x 发行分支，另行加入 ptxas-rubin 13.5.79。

工具选择精确匹配 arch == 107，使其他架构继续使用原汇编器。本次是分支回移，尚不能据此认定已有包含此改动的正式安装包。

## 四、RISC-V 核心新闻

### 4.1 重磅｜[openRuyi 27 LTS RC0 发布](https://openruyi.cn/zh-Hans/news/2026-12/27-lts-rc0-release)

北京时间 2026-12-22 08:00:00｜来源类型 openRuyi 官方公告｜事件状态 RC0 预览版已发布

openRuyi 发布首个长期支持版本的预览版。RC0 新增 python-torch-ruyiai、python-tilelang-ruyiai 和 buddy-mlir 0.1.4。公告还列出 Triton 3.9.0 的适配进度，CPU 后端接入 Buddy LLVM 工具链，与 GPU 后端统一 LLVM/MLIR 源码基线。[对应的 openRuyi Zero 预览版提供基础文件系统、7.3.8 和 6.18.67 两套内核及配套模块。](https://github.com/openRuyi-Project/openRuyi-zero/releases/tag/v27-LTS-Preview-RC0)

模型导入、算子编译和目标端测试可以对照同一套发行版组件排查版本差异。RC0 仍是预览版，最长 15 个月维护是正式版的预期安排。

### 4.2 重磅｜[\[GIT PULL\] RISC-V updates for v7.5-rc1（\[GIT PULL\] 面向 v7.5-rc1 的 RISC-V 更新）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107531.html)

北京时间 2026-12-23 01:12:45｜来源类型 Linux RISC-V 邮件列表｜事件状态 合并请求已获主线接收

Paul Walmsley 提交的 Linux RISC-V 更新让 hwprobe 只报告用户态可用的 ISA 扩展，并改进 RVA23 标识。更新还支持由固件向 Linux 委派性能计数器。[内核合并跟踪器确认该批更新已进入 torvalds/linux。](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107532.html)

运行库按扩展分派代码时，探测结果更贴近用户进程实际可用的指令。这是面向 7.5-rc1 的主线合并，具体发行版是否包含取决于内核版本和回移情况。

### 4.3 模型 & 技术｜[torch-v2.14.0+cpu（torch-v2.14.0+cpu）](https://github.com/riseproject-dev/python-wheels/releases/tag/torch-v2.14.0%2Bcpu-20261222155227)

北京时间 2026-12-22 23:52:42｜来源类型 项目发行记录｜事件状态 CPU wheel 已发布

RISE 发布 torch 2.14.0+cpu 的 manylinux_2_39_riscv64 wheel，覆盖 CPython 3.11 至 3.14，另有 3.14 的自由线程构建。[同一构建流程还发布了 torch 2.13.0+cpu 的对应五组 wheel。](https://github.com/riseproject-dev/python-wheels/releases/tag/torch-v2.13.0%2Bcpu-20261222155116)

仍依赖旧版 PyTorch 的 RISC-V 环境可直接核对解释器与平台标签。这些是 CPU 构建。torchvision 等扩展仍需单独匹配。

### 4.4 模型 & 技术｜[\[PATCH v3 0/9\] Add Spacemit K3 Machine（\[补丁第 3 版 0/9\] 添加 Spacemit K3 机型）](https://lore-kernel.gnuweeb.org/qemu-devel/20261221-spacemit_k3-v3-0-aa515cbd887b@oss.tenstorrent.com/)

北京时间 2026-12-22 06:09:32｜来源类型 QEMU 开发邮件列表｜事件状态 第 3 版补丁提议

QEMU 的 K3 提案面向固件开发，模拟 8 个 X100 硬件线程，支持加载实机启动 ROM 或模拟其引导过程。第 3 版补齐 CPU 扩展，并修正 Linux 和上游 U-Boot 中的 QSPI AHB 读取。

固件开发者可在模型上检查多核唤醒和不同启动介质的引导流程。补丁未覆盖 A100、PCIe、I²C 或网络。Linux 下的 UFS 路径仍有问题。

### 4.5 模型 & 技术｜[\[PATCH v3 0/2\] EDAC: Add RISC-V RERI error bank driver（\[补丁第 3 版 0/2\] EDAC：添加 RISC-V RERI 错误记录组驱动）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107516.html)

北京时间 2026-12-22 20:25:05｜来源类型 Linux RISC-V 邮件列表｜事件状态 第 3 版补丁提议

该系列为使用设备树启动、由内核管理错误记录的系统提出通用绑定和 EDAC 驱动。作者在 JHB100 EVB1 上检查了五组记录，并在 DDRSS 上注入可纠正及不可纠正错误。

驱动可让内核从标准记录接口上报 SRAM ECC 与数据通路奇偶校验错误。本轮不包含 JHB100 的设备树节点或时钟驱动，记录组仍依赖持续供时。

### 4.6 模型 & 技术｜[Document XXTSmsic for direct IPI delivery to hosts and guests（记录用于向主机和客户机直接投递 IPI 的 XXTSmsic）](https://github.com/XUANTIE-RV/xuantie-extension-spec/pull/83)

北京时间 2026-12-22 15:50:31｜来源类型 规范仓库 PR｜事件状态 扩展规范已合并

玄铁扩展规范描述了用一次 32 位存储向目标硬件线程发送处理器间中断的方式。每个控制器提供一个监管态中断文件和最多 511 个客户机中断文件。

在虚拟机管理器映射目标页并指定接收方文件后，客户机之间可直接发送和认领中断，减少虚拟机退出。这是玄铁 RV64 扩展的规范说明，具体处理器和虚拟化软件仍需适配。

### 4.7 模型 & 技术｜[Add EF\_RISCV\_RVY to the e\_flags layout and merge policy（将 EF\_RISCV\_RVY 加入 e\_flags 布局和合并策略）](https://github.com/riscv-non-isa/riscv-elf-psabi-doc/pull/541)

北京时间 2026-12-22 14:31:54｜来源类型 规范仓库 PR｜事件状态 草案修订已合并

RISC-V ELF psABI 草案明确把 e_flags 第 6 位用于采用纯能力 ABI 的 RVY 目标，并要求链接器在输入对象的 RVY 标记不一致时报告错误。

链接器可以据此识别不兼容的目标文件。草案仍未定义纯能力 RVY 的调用约定，并保留全零标记且无可执行节等例外。

### 4.8 行业 & 人事｜[From RISC-V Advocate to RISC-V Ambassador: Guodong Xu Looks Back on 2026（从 RISC-V 倡导者到 RISC-V 大使：Guodong Xu 回顾 2026 年）](https://riscv.org/blog/riscv-advocate-ambassador-guodong-xu/)

北京时间 2026-12-22 18:48:59｜来源类型 官方博客｜事件状态 2027 年任命已公布

RISC-V International 宣布 Guodong Xu 将担任 2027 年 RISC-V 大使。同期公布的倡导者申请条件包括持有 RVFA 认证及举办过 RISC-V 活动。

2026 年活动主办者或参与筹办 2027 年 2 月世界 RISC-V 日的人员可申请免费参加认证考试。申请通道将于 2027 年 3 月关闭，考试资格与最终入选分开。

### 4.9 模型 & 技术｜[feat(NTL): support Zihintntl（feat(NTL)：支持 Zihintntl）](https://github.com/OpenXiangShan/XiangShan/pull/7237)

北京时间 2026-12-22 11:12:51｜来源类型 项目 PR｜事件状态 已合入 kunminghu-v3

香山 kunminghu-v3 将非时序局部性提示绑定到下一条被接收的架构指令。提示在流水线停顿时保留，发生重定向时清除。

数据缓存会把命中的那一路标记为 PLRU 算法下一次要替换的对象，减少短期不再访问的数据占位。当前实现处理 P1、PALL 和 ALL，忽略 S1、原子操作和缓存管理操作。

### 4.10 模型 & 技术｜[feat(go2): add stereo person following with obstacle avoidance and navigation priority（feat(go2)：添加带避障和导航优先级的双目人员跟随）](https://github.com/spacemit-robotics/unitree-go2/pull/20)

北京时间 2026-12-22 20:15:02｜来源类型 项目 PR｜事件状态 已合并

Go2 集成可选双目跟随功能，导航接管时释放双目管线。控制器会拒绝来自旧会话或依据至少 250 毫秒前的观测生成的速度指令。[配套 K3 指南说明了双目配置、预览恢复和导航优先级。](https://github.com/spacemit-com/docs-ros/pull/254)

这将感知结果的时效与运动控制权交接明确分开。作者报告 K3 上通过 14 项测试，避障响应使用合成深度回放，尚未进行实机行走和避障测试。前向相机还有近场和后方盲区。

### 4.11 模型 & 技术｜[lib: sbi: dbtr: release all triggers on hart warm start（lib: sbi: dbtr：在硬件线程热启动时释放所有触发器）](https://github.com/riscv-software-src/opensbi/commit/2770875baf4c70d419fbcf9cbfe87009f27c9a0a)

北京时间 2026-12-22 12:56:50｜来源类型 主干提交｜事件状态 已进入主干

OpenSBI 主干在硬件线程停止后重新启动时清除硬件调试触发器，并重置软件映射和可用计数。

旧监管程序留下的触发器可能在新实例中继续触发，导致可用数量与实际状态不一致。适用范围是 HSM 停止后再启动的路径，已部署固件需要包含这次变更才会生效。

## 五、AI 业界重磅

### 5.1 重磅｜[v1.0.1（v1.0.1）](https://github.com/sgl-project/sglang/releases/tag/v1.0.1)

北京时间 2026-12-22 13:08:06｜来源类型 项目发行记录｜事件状态 正式版已发布

SGLang 1.0.1 支持 CUDA 13.4 对应的 PyTorch 2.15。新增选项可在推理时重复执行模型中间层，无需再训练。发行说明还加入稠密模型在线 NVFP4 量化。

服务端可以分别调整推理计算量和权重存储格式。项目在低推理强度的 gpt-oss-20b 上报告，重复中间层使 AIME 2025 得分提高 7.6 分，同时多消耗约 40% 的推理 token。

### 5.2 重磅｜[月之暗面首个 Flash 模型 Kimi K3.2 Flash 发布：百万 Tokens 上下文，针对国产芯片优化适配](https://www.ithome.com/1/045/486.htm)

北京时间 2026-12-22 10:28:54｜来源类型 IT之家｜事件状态 分批推出

月之暗面开始向 Kimi Work、Kimi Code、网站和应用用户推出 Kimi K3.2 Flash。模型提供百万 token 上下文及原生图片、视频输入，已针对昇腾 950DT 等芯片适配。

较长上下文与多模态输入可用于文档抽取及浏览器交互。月之暗面表示，更难的任务上 K3.1 Pro 仍较强。API 和模型权重计划在未来数周开放。

### 5.3 模型 & 技术｜[腾讯混元推出Hy World 3：一张图生成可自由探索、能单独挪动物体的3D世界](https://tech.ifeng.com/c/8z4CYkWDf6T)

北京时间 2026-12-22 17:43:02｜来源类型 凤凰网科技｜事件状态 媒体报道

据凤凰网科技报道，腾讯混元 Hy World 3 可从文字或单张图片生成可探索的三维场景。系统从 8K 全景图合成多视角画面，再把物体从背景分离，通过 Hy3D 生成带纹理的网格。

编辑者可以在 Blender 中单独移动物体，无需重新生成整个房间。8K 对应中间全景图，不能据此推断几何精度或所有视角的细节质量。

### 5.4 模型 & 技术｜[v0.20.4（v0.20.4）](https://github.com/deepspeedai/DeepSpeed/releases/tag/v0.20.4)

北京时间 2026-12-23 02:48:18｜来源类型 项目发行记录｜事件状态 正式版已发布

DeepSpeed 0.20.4 增加从 ZeRO 存储到张量并行推理副本的逐分片权重同步组件，并用 DeepNVMe 加快 AutoEP ZeRO-1/2 检查点向通用格式转换。

训练参数交给推理进程时，框架提供了更细粒度的数据传输手段。同步组件有适用条件，发行说明未给出各类模型从训练到推理的整体加速倍数。

### 5.5 深度洞见｜[An update on OpenAI’s approach to safety cases（OpenAI 安全论证方法更新）](https://openai.com/index/openai-safety-cases-update)

北京时间 2026-12-22 20:00:00｜来源类型 官方博客｜事件状态 内部流程已披露

OpenAI 表示，所有涉及推理的内部研究任务在运行前都必须有获批的安全论证。Control Room 自动检查任务是否已获覆盖，审查内容包括模型对齐、运行环境隔离与行为监测。

新训练任务和工具接入需要在启动前明确防护依据和责任。这是 OpenAI 披露的内部流程，审批本身无法排除全部异常行为。

### 5.6 深度洞见｜[How we got Gemini back to the frontier（我们如何让 Gemini 重回前沿）](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/gemini-post-training-qa-melvin-johnson/)

北京时间 2026-12-23 03:20:00｜来源类型 官方博客｜事件状态 官方访谈已刊发

Google DeepMind 的 Melvin Johnson 在访谈中介绍，团队先在较小的 Flash 模型上快速迭代后训练方法，再把经验应用到新基座模型。工程师每天盲测，暴露的问题会转成后续训练任务。

团队同时跟踪过早结束和超出授权两类失败，单独观察任务完成率容易掩盖后者。这些结论来自 Google 内部工作流，跨组织应用时仍需按自身任务验证。

### 5.7 工具 & 产品｜[The new ChatGPT for Financial Services gets smarter with GPT‑6.3 Astra（全新金融服务版 ChatGPT 借助 GPT‑6.3 Astra 变得更智能）](https://openai.com/index/chatgpt-financial-services-updates)

北京时间 2026-12-23 03:00:00｜来源类型 官方博客｜事件状态 产品更新

OpenAI 更新金融服务版 ChatGPT，加入公司筛选工具，扩展金融检索，并引入 LSEG 一致预期数据与 Grata Intelligence 私营企业数据。

用户可以在筛选公司后继续追查经营表现的驱动因素。机构需要取得相应访问权限，并在工作区配置数据和工具的使用范围。

### 5.8 工具 & 产品｜[GM is building its new in-car OnStar assistant with Google Cloud and Gemini（通用汽车正使用 Google Cloud 和 Gemini 构建新一代车载 OnStar 助手）](https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/gm-onstar-gemini-cadillac-lyriq/)

北京时间 2026-12-23 00:00:00｜来源类型 官方博客｜事件状态 集成方案已公布

通用汽车将 Gemini 接入 OnStar 助手，结合车辆上下文处理空调、设置、目的地和娱乐请求，计划首先搭载于 2027 款凯迪拉克 LYRIQ。

混合架构旨在让车辆驶入弱网或无网区域时仍能维持对话。公告没有逐项列出离线可执行的操作，后续车型仍按计划推进。

## 六、总结与趋势观察

- **图结构检查需要数值对照。** Buddy 提案把 IR 模式与参考输出分开比较（2.1）。MLIR 规约在两个 IREE 后端的结果差异（2.3），以及 Arm 量化融合遗漏中间饱和的例子（1.6），说明即使生成了可执行代码，仍需核对数值语义。
- **RISC-V 部署的兼容性细化到了软件包和进程。** openRuyi 把框架和编译器组合交付（4.1），RISE 为多个解释器版本分别提供 CPU 包（4.3）。在运行时，Linux 又进一步限定了用户进程可探测到的指令扩展（4.2）。
- **推理优化的成本发生在不同阶段。** Inductor 把部分编译成本移至第一次使用大索引时（1.5）。SGLang 则允许在运行时追加中间层计算，特定测试的得分和推理 token 消耗一起上升（5.1）。

## 附录：信源说明

本期引用 openRuyi、Google、OpenAI 等机构的公告与访谈，TorchTitan、SGLang、RISE 等项目的发行记录，LLVM 论坛、Linux 与 QEMU 开发邮件、项目问题报告和代码变更，以及 IT之家、凤凰网科技的报道。

发行记录说明特定版本的交付内容。补丁、分支合并与正式发行分别标注。性能和正确性结果来自原作者，模拟器、合成数据、板级测试与整机运行各有适用范围。

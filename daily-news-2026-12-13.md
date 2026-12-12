# Codex 技术情报每日动态（2026-12-13）

调研窗口：北京时间（2026-12-12 05:49:52，2026-12-13 06:00:24]。
覆盖方向：PyTorch 生态、LLVM／MLIR、Triton／TileLang、RISC-V 软硬件与 AI 业界。
信息口径：采用官方发布、原始项目记录、技术讨论和媒体一手报道，按首发、具体回复或合入时间记载。

## 今日要闻

- [NVIDIA 发布 Nemotron 3.5 Lightning 的自投机解码适配器与配套树评分头。](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec)
- [Linux RISC-V 维护者将 RVA23U64 用户态探测及已禁用扩展过滤排入 Linux 7.5。](https://lore-kernel.gnuweeb.org/linux-riscv/5de4e7a4-37c6-ce3e-c2d5-6fb82595fe4a@kernel.org/)
- [华为在昇腾开源软件大会披露，多家模型厂商正共同开展算子、训练、推理或超节点适配。](https://www.mrjjxw.com/articles/2026-12-12/4677022.html)
- [RISE 发布 MuJoCo 4.1.0 的 riscv64 wheel，并已在自有包索引列出。](https://github.com/riseproject-dev/python-wheels/releases/tag/mujoco-core-v4.1.0-20261212190847)
- [MLIR 征询是否移除向量元素 memref/tensor 的 transfer 支持，单元素用例有现成的 load/store 路径。](https://discourse.llvm.org/t/93177)
- [RuyiAI-Stack 的 Triton nightly 发布了 riscv64 wheel，构建切换到 GCC 15.2.1。](https://github.com/RuyiAI-Stack/triton-riscv/releases/tag/nightly/20261212-11b5b8d)

## 今日索引

- **一、PyTorch 生态核心动态**　Torch-TensorRT 扩大 Triton 内核共享内存范围并简化权重映射，PyTorch 主干更新 FSDP2、DTensor、FX、NIXL 和 Muon。
- **二、LLVM/MLIR 最新进展**　两项 RFC 分别涉及向量传输和 GC 指针位置约束。运行时共享 ADT 有了原型，XeGPU 新增预取 pass。
- **三、Triton & TileLang 技术动态**　RuyiAI 发布 riscv64 nightly wheel，Intel XPU 更新 SYCL 构建和 tensor descriptor gather，TritonBench 支持打包序列。
- **四、RISC-V 核心新闻**　RVA23U64 探测进入 Linux 7.5 队列，SG2042 PCIe 和 K3 中断有新实机记录，RISE 提供 MuJoCo riscv64 wheel。
- **五、AI 业界重磅**　NVIDIA 发布 SoloSpec 适配器，昇腾披露模型厂商合作，Google Cloud 公开多智能体编程对照试验，FlashInfer 发布候选版。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[feat(kernels): run triton\_op kernels that need more than 48 KiB of shared memory in TensorRT（feat(kernels)：在 TensorRT 中运行需要超过 48 KiB 共享内存的 triton\_op 内核）](https://github.com/pytorch/TensorRT/pull/5134)

北京时间：2026-12-12 16:24:08｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　Torch-TensorRT 增加 CompiledKernel 原生插件，允许超过 48 KiB 动态共享内存的 Triton 内核在 TensorRT 引擎里执行。提交者在 H100 上对 64 和 96 KiB 的矩阵乘内核验证了与 Triton 直接启动逐位一致。

**重要性**　原先因 48 KiB 上限无法注册的 Hopper 分块有了原生部署路径。

**风险与限制**　精简 ExecuTorch delegate、CUDA 12.8 以下和 TensorRT-RTX 构建不包含该插件。设备的逐块内存上限仍生效。

### 1.2 模型 & 技术｜[\[FSDP2\] Add opt-in allocation of sharded gradients and reduce-scatter temporaries on the current stream (#208170)（\[FSDP2\] 添加在当前流上分配分片梯度和 reduce-scatter 临时缓冲区的可选功能（#208170））](https://github.com/pytorch/pytorch/commit/a5bb9593ce12bdfc80d1084df096434c6ebdc30d)

北京时间：2026-12-12 09:44:43｜来源类型：官方 GitHub 主干提交｜事件状态：已进入主干。

**事实**　FSDP2 可选择在当前流分配分片梯度和 reduce-scatter 缓冲区，以复用前向释放的激活内存。两张 GPU 上的 Llama 3 8B 单微批次 CUDA Graph 测试中，峰值保留显存从 91.09 GiB 降到 79.31 GiB。

**重要性**　把通信缓冲区的分配位置与内存复用需求对齐，能减少特定训练配置的保留显存。

**风险与限制**　接口仍属实验性，默认关闭。同一测试的四微批次、提前清理梯度配置下保留显存略有增加。

关联来源　[\[FSDP2\] Add opt-in allocation of sharded gradients and reduce-scatter temporaries on the current stream](https://github.com/pytorch/pytorch/pull/208170)。

### 1.3 模型 & 技术｜[\[DTensor\] Fix loss\_parallel backward for 4D inputs and weighted ignore\_index (#208948)（\[DTensor\] 修复 4D 输入及带权重 ignore\_index 的 loss\_parallel 反向传播（#208948））](https://github.com/pytorch/pytorch/commit/bb56cff30c352b8de9ad826375c5d0b8e2852169)

北京时间：2026-12-12 13:23:36｜来源类型：官方 GitHub 主干提交｜事件状态：已进入主干。

**事实**　类别维分片时，loss_parallel 用 movedim 保留 H、W 的顺序，并在查询类别权重前处理 ignore_index。此前 4D 输入可在反传产生错误梯度，权重与默认忽略索引共用时可触发越界错误。

**重要性**　影响使用分片交叉熵的图像和密集预测训练，部分形状下错误会直接改变输入梯度。

**风险与限制**　回归验证覆盖所记录的 4D 和带权重忽略标签场景。

关联来源　[\[DTensor\] Fix loss\_parallel backward for 4D inputs and weighted ignore\_index](https://github.com/pytorch/pytorch/pull/208948)。

### 1.4 模型 & 技术｜[\[fx\] Fix make\_fx crash on compressed sparse and quantized inputs (#209024)（\[fx\] 修复 make\_fx 在压缩稀疏及量化输入上的崩溃（#209024））](https://github.com/pytorch/pytorch/commit/baee9fdf968b24ba0c29f1c3cdd4741af43af78e)

北京时间：2026-12-12 11:18:39｜来源类型：官方 GitHub 主干提交｜事件状态：已进入主干。

**事实**　make_fx 为可用的稠密张量创建 fake value 元数据，遇到 CSR、CSC、BSR、BSC 或量化输入时跳过该步骤，避免读取不可用 stride 或请求缺失的 QuantizedMeta 内核。

**重要性**　依赖 FX 图捕获的模型导入链可继续处理这类输入，适用于评估 Buddy Compiler 和 RuyiAI 的导入前端。

**风险与限制**　这些节点可能缺少 val 元数据，后续 lowering 仍需支持对应算子和布局。

关联来源　[\[fx\] Fix make\_fx crash on compressed sparse and quantized inputs](https://github.com/pytorch/pytorch/pull/209024)。

### 1.5 模型 & 技术｜[feat(dynamo): single-block low\_memory with map\_weights, model\_weights\_on\_meta, and Hub checkpoints（feat(dynamo)：带 map\_weights、model\_weights\_on\_meta 和 Hub 检查点的单块 low\_memory）](https://github.com/pytorch/TensorRT/pull/5005)

北京时间：2026-12-12 09:24:49｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　Torch-TensorRT 把模型构造、权重映射和编译纳入同一 low_memory 上下文。可将参数先构造在 meta 设备上，将检查点按 64 MiB 分块写入文件，并以 CPU 侧映射视图供编译使用。

**重要性**　大模型可在权重装载阶段减少内存峰值，再按编译设置划分子图和卸载权重。

**风险与限制**　仍需可写缓存及足量磁盘空间。实际峰值受模型结构、分区及卸载设置影响。

### 1.6 模型 & 技术｜[\[Transport\] Add prepared batches to NIXL (#207661)（\[Transport\] 为 NIXL 添加预准备批次（#207661））](https://github.com/pytorch/pytorch/commit/ad511670b9051df70b7dd189d289aecb834ac669)

北京时间：2026-12-12 09:27:34｜来源类型：官方 GitHub 主干提交｜事件状态：已进入主干。

**事实**　PyTorch Transport 新增批次准备接口，NIXL 可预先加载远端注册元数据、建立分组传输句柄，再在重复读写时复用。

**重要性**　迭代式训练或推理数据搬运可省去每步重建描述符的工作。

**风险与限制**　每批次同时只允许一个在途提交。超时后须等后端收敛，传输或分派失败会使句柄失效。

关联来源　[\[Transport\] Add prepared batches to NIXL](https://github.com/pytorch/pytorch/pull/207661)。

### 1.7 模型 & 技术｜[\[muon\] Add multi-tensor (foreach) Muon (#206816)（\[muon\] 添加多张量（foreach）Muon（#206816））](https://github.com/pytorch/pytorch/commit/19394371eea21c2fa0ca0dfae91f72fc628e9ac4)

北京时间：2026-12-12 14:11:22｜来源类型：官方 GitHub 主干提交｜事件状态：已进入主干。

**事实**　Muon 获得可批量处理参数的 foreach 路径，部分迭代前后的张量操作被合并，中间缓冲区也更早释放。提交者公开了 GH200、GB200 和 Vera Rubin 上的微基准。

**重要性**　参数较多时可减少优化器步骤的启动开销。

**风险与限制**　单一或少量参数可能略慢，foreach 仍需要更多峰值内存。微基准与完整训练速度有差异。

关联来源　[\[muon\] Add multi-tensor (foreach) Muon](https://github.com/pytorch/pytorch/pull/206816)。


## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[\[RFC\]\[Vector\] Do you require "transfers" to/from memref/tensors of vectors?（\[RFC\]\[Vector\] 是否需要向向量元素的 memref 或 tensor 写入或从中读出的“transfer”？）](https://discourse.llvm.org/t/93177)

北京时间：2026-12-13 03:31:46｜来源类型：官方论坛｜事件状态：RFC，讨论中。

**事实**　MLIR RFC 提议取消 vector.transfer_read/write 对向量元素 memref 或 tensor 的支持。提案清点到四个树内测试文件使用该形态，未发现树内 pass 生成它。可直接降为 LLVM load/store 的单元素情况已有 vector.load/store 替代。

**重要性**　这会改变 Vector Dialect 验证器接受的 IR，影响保留此表示的下游。

**风险与限制**　提案仍在征求树外用例。现有掩码限制和替换路径适用于提案列出的具体形态。

### 2.2 模型 & 技术｜[\[RFC\] A datalayout flag for pointers that must stay in their original memory（\[RFC\] 为必须留在原始内存中的指针设置一个 datalayout 标记）](https://discourse.llvm.org/t/93173)

北京时间：2026-12-12 15:00:51｜来源类型：官方论坛｜事件状态：RFC，讨论中。

**事实**　LLVM RFC 建议添加 datalayout 标记 m，约束优化 pass 将某类指针装入原程序未存放这类指针的内存。Julia 的非整型地址空间 GC 指针是动机，现行 SimplifyCFG 常量查表优化可能让 GC verifier 无法追溯指针来源。

**重要性**　让 IR 明示 GC 与优化之间的内存位置契约，避免各下游依赖 pass 的偶然行为。

**风险与限制**　标记含义、旧 datalayout 兼容以及 NVPTX 的适用方式仍待讨论。

关联来源　[\[IR\] Add a datalayout flag for pointers with restricted memory locations](https://github.com/llvm/llvm-project/pull/251813)、[\[SimplifyCFG\] Look through addrspacecast when building pointer lookup tables](https://github.com/llvm/llvm-project/pull/251817)。

### 2.3 模型 & 技术｜[\[RFC\] Top-level ADT resource without C++ runtime dependency（\[RFC\] 不依赖 C++ 运行时的顶层 ADT 资源）](https://discourse.llvm.org/t/91304/16)

北京时间：2026-12-12 19:16:21｜来源类型：官方论坛｜事件状态：讨论新进展。

**事实**　提案希望为 OpenMP、Flang 等运行时提供无需 C++ 运行时依赖的共享 ADT。讨论新进展是 ro-i 公开 runtimes/support 原型，抽出 StringRef 与 SmallVector，并将 OpenMP 和 Flang runtime 接为示例使用方。

**重要性**　设计讨论可以对照真实构建、可见性和依赖边界。

**风险与限制**　共享库布局和接口仍属 RFC，Flang 原型把依赖该私有头文件的 array.h 移入内部。

关联来源　[\[runtimes\]\[RFC\] Add shared runtimes support library](https://github.com/llvm/llvm-project/pull/251842)。

### 2.4 模型 & 技术｜[\[MLIR\]\[XeGPU\] Add xegpu-insert-prefetch pass（\[MLIR\]\[XeGPU\] 添加 xegpu-insert-prefetch pass）](https://github.com/llvm/llvm-project/pull/248642)

北京时间：2026-12-12 10:18:58｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　XeGPU 新增 pass，可为工作组级 scf.for 中的 xegpu.load_nd 插入预取。循环或载入可指定预取提前量，pass 为符合目标形状的载入生成前导和循环内预取。

**重要性**　自动调优器可在 IR 按循环或载入选择提前量，减少内核手工维护预取的负担。

**风险与限制**　无属性时保持原行为，目标不支持二维块预取的形状会跳过。

### 2.5 模型 & 技术｜[\[mlir\]\[acc\] Add OpenACC parallelism planner and plan verifier（\[mlir\]\[acc\] 添加 OpenACC 并行规划器和方案校验器）](https://github.com/llvm/llvm-project/pull/251586)

北京时间：2026-12-12 06:16:28｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　MLIR 增加 OpenACC 并行规划工具，收集 acc.compute_region 的嵌套循环，按映射模式计算并行级别，并验证这些级别的嵌套关系。

**重要性**　把并行映射约束从 GPU lowering 的局部逻辑抽成可验证接口。

**风险与限制**　后续仍需 pass 写入 acc.par_dims 并计算 gpu.launch 的尺寸。

### 2.6 模型 & 技术｜[\[InstCombine\] Fix miscompile in foldFDivSqrtDivisor（\[InstCombine\] 修复 foldFDivSqrtDivisor 中的错误编译）](https://github.com/llvm/llvm-project/pull/251752)

北京时间：2026-12-12 19:22:14｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　InstCombine 改为检查内层浮点除法自身的 allow-reciprocal 标志，同时保留其重结合和单用途要求。原检查误读外层指令的标志。

**重要性**　在除法与平方根的组合折叠中，正确遵守 IR 对倒数变换的授权。

**风险与限制**　修复覆盖该组合折叠，是否命中依赖输入 IR 的 fast-math 标志与使用关系。


## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[Nightly 2026-12-12-11b5b8d（夜间构建 2026-12-12-11b5b8d）](https://github.com/RuyiAI-Stack/triton-riscv/releases/tag/nightly/20261212-11b5b8d)

北京时间：2026-12-12 18:26:52｜来源类型：官方 Release｜事件状态：已发布 nightly。

**事实**　RuyiAI-Stack 发布 Triton nightly，Release 附带 CPython 3.12 abi3 的 x86_64 和 manylinux_2_39_riscv64 wheel。RISC-V 构建切换到镜像内 GCC 15.2.1，绕过此前在 AMD 代码生成翻译单元出现的 GCC 14.4.1 间歇性编译器内部错误。

**重要性**　riscv64 恢复获得这一批可分发的 nightly 二进制，方便继续做 RuyiAI 编译栈集成。

**风险与限制**　产物是项目 nightly。关联变更限于打包工具链，本条发行资产位于 GitHub。

关联来源　[\[CI\] Build the riscv64 wheel with the image's GCC 15 toolset](https://github.com/RuyiAI-Stack/triton-riscv/pull/156)。

### 3.2 模型 & 技术｜[\[XPU\] Build the SYCL helpers against the runtime PyTorch has loaded（\[XPU\] 使用 PyTorch 已加载的运行时构建 SYCL 辅助模块）](https://github.com/intel/intel-xpu-backend-for-triton/pull/8289)

北京时间：2026-12-12 20:07:56｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　Intel XPU Triton 后端读取 PyTorch XPU 库声明的 SYCL 运行时版本并据此选择辅助模块工具链。此前，辅助模块可能链接 libsycl.so.8，而 PyTorch 队列在同进程使用 libsycl.so.9，首次调用就崩溃。

**重要性**　解决并存不同 oneAPI 版本时阻断 XPU 推理部署的问题。

**风险与限制**　无法判定或两份 PyTorch 库报告不一致时会警告并回到原搜索路径。

### 3.3 模型 & 技术｜[Enable the fast path of descriptor gathering by unify the lowering for both fast path and default path.（通过统一快速路径和默认路径的 lowering，启用描述符 gather 快速路径。）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9214)

北京时间：2026-12-12 09:48:49｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　Intel 后端的原生 tensor descriptor gather 可在子组通道间重排地址、加载连续片段，再恢复要求的布局。补丁同时验证了交错通道布局的回退行为。

**重要性**　可为相容 DPAS A 和 blocked 布局降低 gather 的加载开销，适用范围包含非 MoE 用例。

**风险与限制**　对齐、分块、子组宽度和布局决定是否走快路径。LTS、VNNI 等走默认路径。

关联来源　[Reject interleaved lane mappings in the block I/O tile.](https://github.com/intel/intel-xpu-backend-for-triton/pull/9245)。

### 3.4 模型 & 技术｜[\[Intel\] Probe more device features instead of trusting target properties（\[Intel\] 将更多设备特性的判定方式从信赖目标属性改为探测）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9150)

北京时间：2026-12-12 23:54:06｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　当设备目标未报告相应能力时，后端用小型 SPIR-V 模块探测 16 位原子操作、scaled DPAS、BF8 DPAS 及 FP8/FP4 转换。JIT 探测在辅助进程运行，部分结果按设备和驱动版本缓存。

**重要性**　后端可辨认驱动实际可编译的低精度及访存能力。

**风险与限制**　目标显式值仍优先，新增探测跳过 LTS 驱动。未缓存的探测可增加冷启动开销。

### 3.5 模型 & 技术｜[Run AutoWS GDPA directly on packed sequences (#1357)（直接在打包序列上运行 AutoWS GDPA（#1357））](https://github.com/meta-pytorch/tritonbench/pull/1357)

北京时间：2026-12-13 02:02:32｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　TritonBench 的 AutoWS GDPA 为打包输入建立张量描述符，按序列段推进 query tile。提交说明给出对越过 key 边界的填充值进行掩码时保持 FastGELU 收缩的验证依据。

**重要性**　不等长 attention 的性能实验可直接用打包序列，减少把填充成本掺入测量。

**风险与限制**　这是 TritonBench 中的实现，合并记录未给出端到端吞吐收益。

### 3.6 模型 & 技术｜[\[FRONTEND\] Require at least 32 K elements for E8M0 dot scales（\[FRONTEND\] E8M0 点积缩放要求 K 至少有 32 个元素）](https://github.com/triton-lang/triton/pull/13207)

北京时间：2026-12-12 09:29:59｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　Triton 前端对采用 E8M0 缩放的 tl.dot_scaled 增加逻辑 K 维检查，按 FP4 打包后的真实元素数计算。

**重要性**　低精度点积在 lowering 前即可得到明确的输入约束。

**风险与限制**　检查限于 E8M0 缩放路径，16 字节的打包 FP4 对应 32 个逻辑元素。


## 四、RISC-V 核心新闻

### 4.1 模型 & 技术｜[Re: \[PATCH v10 0/4\] riscv: hwprobe: Expose RVA23U64 base behavior（回复：\[PATCH v10 0/4\] riscv：hwprobe：公开 RVA23U64 基础行为）](https://lore-kernel.gnuweeb.org/linux-riscv/5de4e7a4-37c6-ce3e-c2d5-6fb82595fe4a@kernel.org/)

北京时间：2026-12-13 04:07:02｜来源类型：官方邮件列表｜事件状态：讨论新进展，已排入 Linux 7.5。

**事实**　补丁系列使 Linux 用户态可用一次 hwprobe 查询判断 RVA23U64，检查 PMLEN 可选值和必需扩展。讨论新进展是维护者 Paul Walmsley 确认排入 Linux 7.5。另一封邮件确认只报告所查询 hart 上用户态可用扩展的配套系列也已排队。

**重要性**　运行时可按内核实际启用的特性选择二进制或快速路径。

**风险与限制**　目前处于维护者队列，尚待主线合并及正式发行。

关联来源　[Re: \[PATCH v2 0/6\] riscv: hwprobe: do not report disabled extensions](https://lore-kernel.gnuweeb.org/linux-riscv/d543cbb4-d746-52df-2a07-fc0731f64f25@kernel.org/)。

### 4.2 模型 & 技术｜[\[PATCH v2 0/2\] PCI: Disable native PCIe port services on and below Sophgo SG2042 root ports（\[PATCH v2 0/2\] PCI：禁用 Sophgo SG2042 根端口及其下游的原生 PCIe 端口服务）](https://lore-kernel.gnuweeb.org/linux-riscv/20261212-b4-sg2042-port-services-v2-0-1743d0a56c9a@iscas.ac.cn/)

北京时间：2026-12-12 21:40:45｜来源类型：官方邮件列表｜事件状态：补丁提案，评审中。

**事实**　SG2042 PCIe 补丁 v2 将例外扩大到根端口下方的 PCI-to-PCI 桥，避免端口服务耗尽 16 个 MSI 向量。作者在 Milk-V Pioneer v1.1 和 RX 6400 上实测，默认启动时显卡驱动初始化前的占用由 v1 的 16 个降至 7 个，amdgpu 通过中断设置。

**重要性**　为这类板卡在默认启动路径下使用独显保留中断资源。

**风险与限制**　目前是补丁提案，覆盖作者测试的板卡和桥拓扑。受影响端口将跳过原生端口服务。

### 4.3 模型 & 技术｜[\[PATCH v14 0/5\] riscv: Add initial CBQRI resctrl support（\[PATCH v14 0/5\] riscv：添加初步 CBQRI resctrl 支持）](https://lore-kernel.gnuweeb.org/linux-riscv/20261211-dfustini-atl-sc-cbqri-dt-v14-0-bd3fd85c9eff@kernel.org/)

北京时间：2026-12-12 11:13:15｜来源类型：官方邮件列表｜事件状态：补丁提案，评审中。

**事实**　Linux 补丁 v14 用设备树平台驱动把 CBQRI 的 L2/L3 缓存容量分配接入 resctrl。相较前版，Ascalon Shared Cache 用一个节点表示缓存及控制寄存器，绑定将 RCID 和 MCID 限定在 1–4096。

**重要性**　RISC-V 应用可沿既有 resctrl 接口管理不同工作负载的缓存容量。作者报告在 Tenstorrent Ascalon 缓存控制器及 QEMU 实现上做过测试。

**风险与限制**　系列仍在评审。这一版覆盖容量位掩码，带宽控制、监测和容量单位留待后续。

### 4.4 模型 & 技术｜[Re: \[PATCH RFC\] riscv: dts: spacemit: k3: Disable the ACLINT SSWI node（回复：\[PATCH RFC\] riscv：dts：spacemit：k3：禁用 ACLINT SSWI 节点）](https://lore-kernel.gnuweeb.org/linux-riscv/DNIWWR161JUA.3ERM361S3S0A8@pigmoral.tech/)

北京时间：2026-12-13 00:58:35｜来源类型：官方邮件列表｜事件状态：讨论新进展。

**事实**　原 RFC 拟禁用 K3 的 ACLINT SSWI 节点（disabled）。评审建议将该节点设为 reserved，补丁作者回复将在 v2 采纳。Junhui Liu 在 K3 Pico-ITX 上同时启用 M 态 IMSIC 和 ACLINT MSWI，实测 OpenSBI 选择 aia-imsic 处理 IPI。他建议将 MSWI 节点也设为 reserved，并继续启用 MTIMER。

**重要性**　实机观察补充了内核设备树描述与固件选路之间的兼容性依据。

**风险与限制**　结论限于该板和启用 M 态 IMSIC 的配置。节点改动仍在讨论。

### 4.5 模型 & 技术｜[mujoco-core-v4.1.0（mujoco-core-v4.1.0）](https://github.com/riseproject-dev/python-wheels/releases/tag/mujoco-core-v4.1.0-20261212190847)

北京时间：2026-12-13 03:08:53｜来源类型：官方 Release｜事件状态：已发布。

**事实**　RISE 发布 MuJoCo 4.1.0 物理引擎的 manylinux_2_39_riscv64 wheel，CPython 3.11–3.14 资产可在 RISE 包索引核对，另有 3.14t。配方编译 libmujoco、插件和 Python 扩展。

**重要性**　机器人仿真开发可使用已有 riscv64 二进制，省去本机编译物理引擎。

**风险与限制**　配方关闭 Studio 和 OpenUSD；CPython 3.15 尚受 riscv64 NumPy 依赖限制。发行记录未提供实机仿真性能。

关联来源　[mujoco-core: add riscv64 build workflow](https://github.com/riseproject-dev/python-wheels/pull/5111)、[Links for mujoco-core](https://pypi.riseproject.dev/simple/mujoco-core/)。

### 4.6 模型 & 技术｜[lib: sbi\_hsm: Serialize HART start against domain reassignment（lib: sbi\_hsm：串行化 HART 启动与域重新分配）](https://github.com/riscv-software-src/opensbi/commit/157b2a429811111a83b1c9c38bd5a0355c38fceb)

北京时间：2026-12-13 00:41:17｜来源类型：官方 GitHub 主干提交｜事件状态：已进入主干。

**事实**　OpenSBI 主干合入域归属更新和 HART 启动的配套变更。在同一锁保护下检查目标 HART 的归属并推进启动状态，避免归属已经改变时仍接受原域的启动请求。

**重要性**　修正多域固件下归属查询与状态转换之间的竞态。

**风险与限制**　提交作者时间为 10 月 29 日，本期变化是进入上游主干。适用范围是并发重分配 HART 的固件路径。

关联来源　[lib: sbi\_domain: Make HART to domain updates atomic](https://github.com/riscv-software-src/opensbi/commit/5562d22e4b4669b85efa872fc046faf44d09389b)。

### 4.7 模型 & 技术｜[Replace the Ruby UDB gem with the riscv-udb Python package（用 riscv-udb Python 包替换 Ruby UDB gem）](https://github.com/riscv/riscv-arch-test/pull/3436)

北京时间：2026-12-12 08:32:26｜来源类型：官方 GitHub PR｜事件状态：已合并。

**事实**　ACT4 架构测试将 UDB 配置生成切换至 riscv-udb Python 包。新数据库同步到 DUT 配置，sail-rv64-max 因而能接入 Shlcofideleg 中断测试。

**重要性**　验证环境可以移除 Ruby/Bundler，同时让 ACT 与 Sail 的 ISA 配置更一致。

**风险与限制**　最低 Python 版本升为 3.11。提交者本地生成了 74 份配置输出，模拟器测试结果仍以 CI 为准。


## 五、AI 业界重磅

### 5.1 重磅｜[不止DeepSeek！多家头部大模型厂商正与华为昇腾展开合作](https://www.mrjjxw.com/articles/2026-12-12/4677022.html)

北京时间：2026-12-12 21:12:12｜来源类型：权威媒体原始报道｜事件状态：合作进展已披露。

**事实**　华为昇腾发言人在开源软件大会上回应多家模型厂商合作进展，范围包括算子、训练、推理与超节点。华为表示下一阶段希望把昇腾测试前移到上游项目发布前。同场披露的具体案例包括 Kimi K3.1 Pro 在 128 卡 Atlas 950 SuperPOD 上的 LoRA 微调验证。

**重要性**　对国产加速器部署，联合验证的时点将影响新模型适配周期和下游移植工作。

**风险与限制**　除已公开案例外，回应没有披露合作方名单、各自交付状态或统一对照 benchmark。

关联来源　[月之暗面 Kimi 与华为昇腾完成 K3.1 Pro 超节点训推适配](https://www.ithome.com/0/1040/929.htm)。

### 5.2 模型 & 技术｜[NVIDIA Nemotron 3.5 Lightning 30B-A3B SoloSpec（NVIDIA Nemotron 3.5 Lightning 30B-A3B SoloSpec）](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec)

北京时间：2026-12-13 02:06:15｜来源类型：官方模型发布｜事件状态：已公开发布。

**事实**　NVIDIA 发布 Nemotron 3.5 Lightning 的 SoloSpec LoRA 适配器及配套 LiteTree 评分头。草稿阶段一次提议多个 token，验证阶段由同一冻结模型检查。在 GB200 的一项 28 token 测试中，草稿 28 个候选接受 24 个。

**重要性**　小批量服务可以在同一基础模型上试验自投机解码和树分支排序。

**风险与限制**　公开可下载的是训练到第 5,000 步的权重，论文主要基准使用第 70,000 步权重。另一固定种子采样用例观察到重复请求的个别 token 不一致。

关联来源　[Release the selected Lightning adapter and its matched learned LiteTree head](https://huggingface.co/api/models/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec/commits/main)。

### 5.3 深度洞见｜[Designing Better Loops: How to Build Reliable Guardrails for Multi-Agent Coding（设计更好的循环：如何为多智能体编码构建可靠护栏）](https://cloud.google.com/blog/topics/developers-practitioners/designing-better-loops-how-to-build-reliable-guardrails-for-multi-agent-coding)

北京时间：2026-12-12 13:24:27｜来源类型：官方博客｜事件状态：已公开。

**事实**　Google Cloud 公开一组多智能体编码实验。首轮 48 次运行中，37 次通过代理自行编写的测试，27 次仍未通过隐藏答案检查。后续对照将变异测试接入开发流程，报告在留出的变异体上，弱测试造成的缺口减少 14%。

**重要性**　为代理编程评估提供了可区分自测通过和独立验证通过的对照数据。

**风险与限制**　这项 14% 的结果仍需在涉及 18 个 SWE-bench 作业的 6 项任务上复验。实验场景使用自包含的 Python 仓库，结果对多语言生产代码库的适用性有限。

### 5.4 深度洞见｜[Serve More Shoppers at Once: Scale Your Retail AI Assistant with NVIDIA Nemotron（同时服务更多购物者：用 NVIDIA Nemotron 扩展零售 AI 助手）](https://developer.nvidia.com/blog/serve-more-shoppers-at-once-scale-your-retail-ai-assistant-with-nvidia-nemotron/)

北京时间：2026-12-12 06:35:56｜来源类型：官方博客｜事件状态：已公开。

**事实**　NVIDIA 用四张 H100 和 vLLM 回放 25 条零售助手交互轨迹。开启前缀缓存后约 60% 的提示 token 命中缓存，同一负载下输出吞吐达到关闭缓存时的约 1.4–1.7 倍，具体取决于并发数。

**重要性**　同一购物会话反复发送长上下文时，可量化前缀复用对服务容量与首 token 时延的贡献。

**风险与限制**　结果来自脚本回放和特定硬件。文中转述的 B200 路由数据来自另一个实验。

### 5.5 工具 & 产品｜[Release v0.7.8rc3（发行版 v0.7.8rc3）](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8rc3)

北京时间：2026-12-12 15:25:34｜来源类型：官方 Release｜事件状态：已发布候选版。

**事实**　FlashInfer 发布 v0.7.8rc3。trtllm-gen 的批量解码和上下文注意力会检查指定张量的连续性，以及缩放张量是否与 query 位于同一设备。split-KV 工作区容量检查适用于经全局内存归约的 trtllm-gen 批量解码。KDA 输出 WY 内核和 RecoverSSM 适配路径由宿主按可达偏移选择寻址实现。需要时使用 64 位特化，常规范围继续使用 32 位，各注意力头和各行的局部偏移仍为 32 位。

**重要性**　候选版加强推理内核对缓冲区和长索引的正确性检查。

**风险与限制**　这是 RC，具体影响取决于后端和输入形态。发行页未给出整体性能数据。

关联来源　[v0.7.8rc2...v0.7.8rc3](https://github.com/flashinfer-ai/flashinfer/compare/v0.7.8rc2...v0.7.8rc3)。

## 六、总结与趋势观察

- **部署接口需要反映实际硬件约束。** Torch-TensorRT 将大共享内存内核交给可显式配置的插件，Intel 后端根据 PyTorch 使用的 SYCL 版本构建辅助模块，Linux 的 RVA23U64 探测以用户态真正可用的扩展为依据。[Torch-TensorRT](https://github.com/pytorch/TensorRT/pull/5134) [Intel XPU](https://github.com/intel/intel-xpu-backend-for-triton/pull/8289) [Linux RISC-V](https://lore-kernel.gnuweeb.org/linux-riscv/5de4e7a4-37c6-ce3e-c2d5-6fb82595fe4a@kernel.org/)
- **RISC-V 软件开始提供更多可直接获取的二进制。** 本期可核对 Triton 的项目 nightly 和 RISE 索引的 MuJoCo wheel。两者覆盖编译器与物理仿真两个场景，版本与平台要求各有边界。[Triton nightly](https://github.com/RuyiAI-Stack/triton-riscv/releases/tag/nightly/20261212-11b5b8d) [MuJoCo wheel](https://github.com/riseproject-dev/python-wheels/releases/tag/mujoco-core-v4.1.0-20261212190847)
- **性能数字的适用范围取决于具体测试设置。** FSDP2 的显存收益随梯度和微批次配置变化。SoloSpec 的公开权重与论文主要基准所用权重也处于不同训练步数。[FSDP2](https://github.com/pytorch/pytorch/commit/a5bb9593ce12bdfc80d1084df096434c6ebdc30d) [SoloSpec](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec)

## 附录：信源说明

项目记录主要来自 PyTorch、LLVM／MLIR、Triton、OpenSBI、RISE 和 FlashInfer。技术提案采用 LLVM Discourse 和 Linux RISC-V 邮件的原始记录。行业信息来自机构技术正文、模型发布页及媒体原始报道。候选发行、实验结果、开发分支和讨论中的方案以各自公布的适用范围为准。

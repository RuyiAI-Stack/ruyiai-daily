# Codex 技术情报每日动态（2026-12-22）

调研窗口为北京时间 2026-12-21 05:49:32 至 2026-12-22 06:00:25.908358，左开右闭。  
覆盖方向包括 PyTorch 生态、LLVM/MLIR、Triton & TileLang、RISC-V 软硬件和 AI 业界。  
信息口径以正式发行、原始报道、技术讨论及项目合入记录为准。性能数据与故障复现均标明适用条件。

## 今日要闻

- [OpenAI 推出 Voyager，首个模型 GPT-Ada 在 RV64GC 设计评估中有 90% 的方案通过全部要求，性能来自仿真估算。](https://openai.com/index/voyager)
- [oneDNN 3.15 将 RV64 支持提升至生产级，并提供 Linux RV64 的 OpenMP CPU 包。](https://github.com/uxlfoundation/oneDNN/releases/tag/v3.15)
- [Claude Sonnet 5.6 和 Opus 5.6 登陆 AWS，可通过 Bedrock 或 Claude Platform on AWS 接入。](https://aws.amazon.com/about-aws/whats-new/2026/12/claude-sonnet-opus-5-6-aws/)
- [MLIR 提议从同一份 ODS 规则生成跨字段校验、诊断和文档。](https://discourse.llvm.org/t/93252)
- [RISC-V KVM 新提案用影子页表支持无 H 扩展的主机，作者已在 QEMU 上启动多虚拟 CPU 客户系统。](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107426.html)

## 今日索引

- **一、PyTorch 生态核心动态**　Linux wheel 可定制运行库打包，Inductor 修正返回视图的布局，ExecuTorch 扩展量化注意力导出。
- **二、LLVM/MLIR 最新进展**　MLIR 讨论声明式验证，RuyiAI 接入 Ztt v0.7 后端，Buddy Compiler 在 K3 上复用 Whisper 编码结果，IREE 拆分超大中间张量。
- **三、Triton & TileLang 技术动态**　RuyiAI 发布双架构 wheel，Triton 与 TileLang 分别修正低精度转换。
- **四、RISC-V 核心新闻**　oneDNN 提升 RV64 支持等级，KVM 讨论无 H 扩展的虚拟化，香山发布缺陷复现套件。
- **五、AI 业界重磅**　Voyager 公布处理器设计评估，AWS 接入两款 Claude 5.6 模型，JAX 更新执行接口。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[Customizing PyTorch Linux Wheels for Managed Software Stacks（为受管理的软件栈定制 PyTorch Linux wheel）](https://pytorch.org/blog/customizing-pytorch-linux-wheels-for-managed-software-stacks/)

北京时间 2026-12-21 22:03:10｜来源类型 官方博客｜事件状态 打包机制说明已发布

PyTorch 说明了从 2.16 起可用的 Linux 打包机制。发行方在 wheel 修复阶段选择 custom 模式后，可以用自己的钩子替换内置依赖复制器，决定哪些运行库随包提供，哪些由目标环境提供。

这让预装加速器 SDK 的镜像可以沿用上游构建流程。发行方仍需核对平台标签、动态库解析路径和目标设备上的算子执行结果。

### 1.2 模型 & 技术｜[\[distributed\]\[\_transport\] Auto-select NUMA-local NIC in NIXL backend (matching Mooncake #204113)（\[distributed\]\[\_transport\] 在 NIXL 后端自动选择 NUMA 本地网卡（与 Mooncake #204113 一致））](https://github.com/pytorch/pytorch/issues/210605)

北京时间 2026-12-22 00:00:33｜来源类型 项目问题报告｜事件状态 功能提议

提案建议按本地进程选择同一 NUMA 节点上的网卡，避免多个 GPU 共用默认 UCX 设备。作者报告，在 64 张 GPU 上拉取 397B 模型权重时，手动绑定网卡将耗时从 12.0 秒降至 3.55 秒。

这组对照表明，权重同步的瓶颈可能出在网卡选择。自动选择仍是请求，结果依赖多网卡 RoCEv2 拓扑。

### 1.3 模型 & 技术｜[\[inductor\] Preserve layouts of outputs aliasing graph inputs (#206371)（\[inductor\] 保留与图输入共享存储的输出布局 (#206371)）](https://github.com/pytorch/pytorch/commit/9deffa1e5cdd396e4ebbc7b5c9c3d0fe3622b058)

北京时间 2026-12-22 00:49:04｜来源类型 主干提交｜事件状态 已进入主干

Inductor 将输入别名纳入强制布局约束。此前编译器若单独把输出改成 channels-last，AOTAutograd 可能用改变后的步长在原输入存储上重建视图，导致数值和梯度静默错位。

模型导入后的对照需要同时检查切片值、步长与梯度。修正针对返回的输入别名，普通推理输出仍走原有布局选择逻辑。

### 1.4 模型 & 技术｜[\[Inductor\] Per-kernel reduction ordering and plugin hook for reduction autotuning (#209841) (#209841)（\[Inductor\] 逐内核归约顺序及归约自动调优插件钩子 (#209841) (#209841)）](https://github.com/pytorch/pytorch/commit/94035ec6322f6a84e6179dcaa8a1045c52cf5336)

北京时间 2026-12-22 05:34:09｜来源类型 主干提交｜事件状态 已进入主干

Inductor 新增可选的逐内核归约顺序配置，并在缓存自动调优流程中调用 prepare_reduction_autotune 钩子。

插件可以只对参与调优的内核指定严格归约顺序并关闭浮点融合。需要显式启用，不能据此假定所有归约结果都可逐位复现。

### 1.5 模型 & 技术｜[Llama: Wire quantized KV attention to Ethos-U export（Llama：将量化 KV 注意力接入 Ethos-U 导出）](https://github.com/pytorch/executorch/pull/25974)

北京时间 2026-12-21 23:06:34｜来源类型 项目 PR｜事件状态 已合并

ExecuTorch 通过 Hydra 配置 Ethos-U 原生 SDPA 量化，线性层 A16W8 和 KV 缓存存储可分别指定。导出前会拒绝不兼容的配置。

不支持的旧命令行请求会显式失败，减少量化被静默跳过的风险。由委托后端管理的 INT16 缓存仍属实验路径，需要兼容的 Vela 和持久区域固件。

## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[\[RFC\]\[MLIR\] Declarative Op verification rules（\[RFC\]\[MLIR\] 声明式操作验证规则）](https://discourse.llvm.org/t/93252)

北京时间 2026-12-21 18:20:29｜来源类型 技术社区｜事件状态 RFC 征求意见

提案建议在 ODS 中增加可选的 rules 字段，描述跨属性、操作数和结果的约束。mlir-tblgen 可从同一条规则生成 C++ 检查、诊断和文档。作者在 NVVM 方言草案中估计可删去约七成验证器代码。

自定义方言能把互斥选项和类型依赖写在操作定义旁，减少文档与实际校验不一致。比例来自 NVVM 试写，复杂语义仍可能需要手写检查。

### 2.2 模型 & 技术｜[\[llvm-dev\]\[RFC\] Should HIPIFY be upstreamed into the LLVM project?（\[llvm-dev\]\[RFC\] HIPIFY 是否应并入 LLVM 上游项目？）](https://discourse.llvm.org/t/93256)

北京时间 2026-12-22 02:37:30｜来源类型 技术社区｜事件状态 RFC 征求意见

AMD 开发者征询是否把基于 Clang 的 CUDA 到 HIP 源码转换工具 HIPIFY 从 ROCm 的 LLVM 分支移入 LLVM 上游。

若进入同一代码树，前端变更与迁移工具的兼容性可在同一开发流程中检查。是否接纳仍在讨论，现有工具所在仓库尚未因此改变。

### 2.3 模型 & 技术｜[\[RFC\] Separate register descriptions from saved register layouts（\[RFC\] 将寄存器描述与保存寄存器的布局分离）](https://discourse.llvm.org/t/93249)

北京时间 2026-12-21 08:04:39｜来源类型 技术社区｜事件状态 RFC 征求意见

LLDB 提案将字节偏移从寄存器描述中移出，让不同进程插件复用同一套寄存器定义，并各自说明操作系统如何保存寄存器。

FreeBSD 与 Linux 对 RISC-V 寄存器的保存顺序不同，拆分可减少调试器对 Linux 布局的隐含依赖。提案尚不能视为 FreeBSD/RISC-V 调试支持已交付。

### 2.4 模型 & 技术｜[\[RFC\] A directive to set the alignment of variables in flang（\[RFC\] 在 flang 中设置变量对齐的指令）](https://discourse.llvm.org/t/92619/8)

北京时间 2026-12-22 05:19:24｜来源类型 技术社区｜事件状态 讨论新进展

原提案通过 !DIR$ ALIGN 指定变量对齐。作者更新进度，主干已解析和检查指令，但目前仍会警告并忽略通过检查的指令。

这解释了源码指令被接受后仍未改变内存布局的情况。让局部和全局变量实际采用该对齐的变更仍在评审。

### 2.5 模型 & 技术｜[\[RISCV\]\[XBDLAME\] Add Ztt v0.7 matrix backend support（\[RISCV\]\[XBDLAME\] 添加 Ztt v0.7 矩阵后端支持）](https://github.com/RuyiAI-Stack/llvm-project/pull/40)

北京时间 2026-12-21 09:59:05｜来源类型 项目 PR｜事件状态 已合并

RuyiAI-Stack 的 LLVM riscv 分支加入独立的 xbdlame 扩展。RV32 和 RV64 可汇编、反汇编矩阵指令，并通过 SelectionDAG 从 llvm.riscv.bdlame.* 内建函数选择指令。[Buddy Compiler 已将 LLVM 子模块指向该合并版本，方言改动另行处理。](https://github.com/buddy-compiler/buddy-mlir/pull/1124)

这为描述符配置、稠密与稀疏矩阵计算以及事件同步提供了从 IR 到机器码的路径。RV64 小矩阵示例在 RA-mini SystemC 上通过，不能据此推断芯片性能。较大范围的回归中仍有一项既有累加器编码测试失败。

### 2.6 模型 & 技术｜[\[midend\]\[models\] Optimize Whisper Base FP16 on K3 A100（\[midend\]\[models\] 在 K3 A100 上优化 Whisper Base FP16）](https://github.com/buddy-compiler/buddy-mlir/pull/1075)

北京时间 2026-12-22 00:03:27｜来源类型 项目 PR｜事件状态 已合并

Buddy Compiler 将编码器、首词和逐词解码拆成独立图，复用静态 KV 缓存，并把矩阵和注意力计算映射到 IME 与 RVV。进迭时空 K3 的 8 个 A100 核处理 4.815 秒音频、解码 19 步，预热后 7 次计时的端到端中位数为 2.053 秒。

该样本的实时率为 0.43，编码器只需执行一次。计时排除权重加载和 RAX 解包。历史基线的精度、图结构和 LLVM 版本均不同，样本也不足以推断语料级词错率。

### 2.7 模型 & 技术｜[\[GlobalOpt\] Split computed tensors above the max allocation size（\[GlobalOpt\] 拆分超过最大分配大小的计算结果张量）](https://github.com/iree-org/iree/pull/25508)

北京时间 2026-12-21 18:19:52｜来源类型 项目 PR｜事件状态 已合并

IREE 将通过超大张量连接的操作分组，寻找共同的并行维度，整组逐片计算，避免相邻操作间仍需完整分配中间张量。

这把设备单次分配限制从常量处理扩展到运行时计算结果。默认不设上限。动态形状或缺少共同并行维度时可能保留原张量，单次分配上限也不等于峰值内存上限。

### 2.8 模型 & 技术｜[One shared OpenMP runtime per process (v2)（每个进程共享一个 OpenMP 运行时（第 2 版））](https://github.com/onnx/onnx-mlir/pull/3789)

北京时间 2026-12-21 23:33:21｜来源类型 项目 PR｜事件状态 已合并

ONNX-MLIR 并行模型默认动态链接 LLVM libomp，进程可复用已经加载的运行时，也可显式选择静态链接。

多个模型可以共用线程池和线程放置配置，避免每个模型各自初始化。GCC 的 libgomp 使用不同 ABI，混合加载时仍可能有多个运行时。

## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[triton-riscv 2026-12-20-e1b77b1（triton-riscv 2026-12-20-e1b77b1）](https://github.com/RuyiAI-Stack/triton-riscv/releases/tag/release/20261220-e1b77b1)

北京时间 2026-12-21 06:24:40｜来源类型 项目发行记录｜事件状态 发行包已发布

RuyiAI-Stack 发布 triton 3.9.0+git5d79c0bf.riscve1b77b1 的两份 cp312-abi3 wheel，分别面向 manylinux_2_39_riscv64 和 x86_64。

这为在不同架构上固定同一构建版本提供了可下载的制品。该仓库的附件不能证明 RISE 索引已同步这一版，也不代表所有 Linux 环境都满足平台标签。

### 3.2 模型 & 技术｜[\[TritonGPU\]\[Blackwell\] dot\_scaled with num\_ctas=2 uses the wrong B-scale values（\[TritonGPU\]\[Blackwell\] num\_ctas=2 时 dot\_scaled 使用了错误的 B 缩放值）](https://github.com/triton-lang/triton/issues/13368)

北京时间 2026-12-21 19:07:35｜来源类型 项目问题报告｜事件状态 作者报告，待确认

报告者在 Blackwell 编译结果中发现，经过 convert_layout 后，B 的缩放因子沿 K 维分配，而最终操作数要求沿 N 维分配。

多 CTA 低精度内核可能读到其他分块的缩放值。复现仅检查编译产物，尚缺 SM100 真机输出比对。

### 3.3 模型 & 技术｜[\[BUG\]\[Ascend\] tvm\_ffi launch uses the current NPU device instead of the tensor device, and never switches devices for NPU（\[BUG\]\[Ascend\] tvm\_ffi 启动使用当前 NPU 设备而非张量所在设备，且从不为 NPU 切换设备）](https://github.com/tile-ai/tilelang/issues/5390)

北京时间 2026-12-22 00:21:41｜来源类型 项目问题报告｜事件状态 作者报告，待确认

在双卡 Ascend 950PR 上，报告者将张量放在 1 号卡、当前设备留在 0 号卡，TileLang 的 tvm_ffi 路径在同步时报告跨设备访问错误，输出未变。

只检查参数彼此位于同一设备，仍可能漏掉启动设备与张量不一致的情况。报告针对 0.1.16+gita9748cff，未验证其他执行后端。

### 3.4 模型 & 技术｜[fix(triton): promote large offsets to int64 in cascade merge and persistent GEMM kernels（fix(triton)：在级联合并和持久化 GEMM 内核中将大偏移量提升为 int64）](https://github.com/flashinfer-ai/flashinfer/pull/10818)

北京时间 2026-12-22 05:51:34｜来源类型 项目 PR｜事件状态 已合并

FlashInfer 修正 Triton 内核用有符号 32 位整数计算全局内存元素偏移的问题。偏移达到 2³¹ 时可能回绕为负数，触发 CUDA 非法地址错误。

作者在序列长度 524289、两组索引、16 个头、头维度 128 的 merge_states 案例中定位到这一边界。修改集中在偏移量运算，不能据此推断显存容量或所有张量维度限制都已解除。

### 3.5 模型 & 技术｜[\[AMD\] Keep E4M3 NaN and round bf16 in the software scaled upcast（\[AMD\] 在软件缩放升精度转换中保留 E4M3 NaN 并对 bf16 舍入）](https://github.com/triton-lang/triton/pull/13336)

北京时间 2026-12-21 23:11:06｜来源类型 项目 PR｜事件状态 已合并

Triton 修正 gfx942 上的软件转换，E4M3 的 NaN 不再变成正负 480，bf16 结果从向零截断改为就近舍入、平局取偶。

混合精度内核在不同代 CDNA 上比较结果时，可减少由转换语义造成的分歧。变更针对缩放升精度路径，不能保证完整矩阵运算逐位一致。

### 3.6 模型 & 技术｜[\[BugFix\]\[CUDA\] Unify low-precision scalar casts via tl::cast（\[BugFix\]\[CUDA\] 通过 tl::cast 统一低精度标量转换）](https://github.com/tile-ai/tilelang/pull/5378)

北京时间 2026-12-21 12:32:14｜来源类型 项目 PR｜事件状态 已合并

TileLang 把 CUDA 标量和逐元素回退路径中的低精度转换集中到 tl::cast。64 位整数转 fp16 或 bf16 时直接调用舍入指令。

这样既解决构造函数重载歧义，也避免先转 float 再转 bf16 的二次舍入。其他自定义浮点类型仍可能经由 float 转换。

### 3.7 模型 & 技术｜[\[AMD\] Use 32x16x128 scaled WMMA for FP4 x FP4 dots on gfx1250（\[AMD\] 在 gfx1250 上为 FP4 x FP4 点积使用 32x16x128 缩放 WMMA）](https://github.com/triton-lang/triton/pull/13268)

北京时间 2026-12-21 21:22:52｜来源类型 项目 PR｜事件状态 已合并

Triton 在硬件和分块允许时选用 32×16×128 指令，并按两个操作数各自的非 K 维调整缩放布局和共享内存重排。

单条指令覆盖的输出元素数是 16×16×128 路径的两倍。各 warp 必须能分配到独立指令块，输出覆盖量不能直接换算为吞吐提升。

### 3.8 模型 & 技术｜[\[Intel\] Rebuild at large GRF from a 256 B spill（\[Intel\] 从溢出 256 B 起使用大 GRF 重新编译）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9335)

北京时间 2026-12-21 20:17:17｜来源类型 项目 PR｜事件状态 已合并

Intel XPU 后端将默认模式下触发大寄存器文件重编译的门槛从每硬件线程 1024 B 降至 256 B。Arc Pro B70 的稀疏注意力解码案例此前溢出 384 至 704 B，未触发重编译。

这使该案例重新走到 256 GRF 路径。溢出在 256 至 1023 B 之间的内核需编译两次，运行时间收益取决于负载。

## 四、RISC-V 核心新闻

### 4.1 重磅｜[v3.15（v3.15）](https://github.com/uxlfoundation/oneDNN/releases/tag/v3.15)

北京时间 2026-12-21 17:44:53｜来源类型 项目发行记录｜事件状态 正式版已发布

oneDNN 3.15 把 64 位 RISC-V 处理器支持从实验级提升至生产级，发行页同时提供 Linux RV64 的 OpenMP 纯 CPU 预编译包。

RISC-V 推理栈可以用官方二进制建立算子回归基线，减少本地构建差异。生产级标记属于库的支持范围，具体处理器和算子性能仍取决于实现。

### 4.2 模型 & 技术｜[\[RFC PATCH 0/10\] KVM: riscv: Add PVM backend without H extension（\[RFC PATCH 0/10\] KVM：riscv：添加无需 H 扩展的 PVM 后端）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107426.html)

北京时间 2026-12-21 15:36:35｜来源类型 Linux RISC-V 邮件列表｜事件状态 RFC 补丁提议

十个补丁提出用 Sv39 影子页表和半虚拟化客户内核，让没有 H 扩展的 RISC-V 主机通过 /dev/kvm 运行 Linux。方案沿用 KVM 用户接口，作者在关闭 H 的 QEMU virt 环境完成多虚拟 CPU 启动。

不支持硬件虚拟化扩展的平台由此有了一条可评估的 KVM 路径。仍是 RFC。宿主须使用 Sv39，客户内存上限为 4 GiB，并须启用 CONFIG_PVM_GUEST。

### 4.3 模型 & 技术｜[Ruyi Firmware 20261221（Ruyi Firmware 20261221）](https://github.com/openRuyi-Project/ruyifirmware/releases/tag/20261221)

北京时间 2026-12-21 22:16:14｜来源类型 项目发行记录｜事件状态 预发布

openRuyi 固件预发布版更新到 coreboot 26.12 和 OpenSBI c1f992f2c088。BPI-F3、K3 Pico ITX 与 K3 CoM260 IFX 的设备树把 GPIO 寄存器范围从 0x100 扩至 0x800 字节，以覆盖第 3 号寄存器组。

BPI-F3 还增加 EEPROM 读取重试，失败后可使用不带 EEPROM 网卡地址的设备树继续启动。K1 BootROM 镜像使用临时开发签名密钥，只适用于接受该密钥的板卡。

### 4.4 模型 & 技术｜[XiangShan Bug Test Suites - 34 Case Emulators（香山缺陷测试套件——34 个案例的模拟器）](https://github.com/OpenXiangShan/XiangShanLab/releases/tag/bug-test-suites-34cases-emulators)

北京时间 2026-12-21 12:16:39｜来源类型 项目发行记录｜事件状态 正式版已发布

XiangShanLab 为 34 个问题案例提供预编译模拟器。清单将各案例映射到 24 份去重后的模拟器文件，记录文件名与 SHA256。

复现实验可以恢复对应版本的模拟器，减少自行重建时的版本偏差。34 指的是案例数，不能据此认定新增或修复了 34 个缺陷。

### 4.5 模型 & 技术｜[\[RISC-V\] Question about BufferSize modeling of SpacemiT X100 vector resources（\[RISC-V\] 关于进迭时空 X100 向量资源 BufferSize 建模的问题）](https://discourse.llvm.org/t/93021/4)

北京时间 2026-12-21 17:42:57｜来源类型 技术社区｜事件状态 讨论新进展

原帖指出 X100 调度模型把向量资源视作可充分缓冲。LiqinWeng 回复称 X60 与 X100 的向量指令均按序发射，X100 将向量计算和访存分队列，X60 则没有分开。

两代微架构不能直接共用同一套向量队列假设。回复没有给出队列容量，也没有确认 BufferSize 应取哪个值。

### 4.6 模型 & 技术｜[\[PATCH v3\] riscv: errata: use the T-Head cache operations on the C908（\[PATCH v3\] riscv：勘误：在 C908 上使用玄铁缓存操作）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107483.html)

北京时间 2026-12-22 02:36:21｜来源类型 Linux RISC-V 邮件列表｜事件状态 讨论新进展

第三版补丁拟在 C908 上优先使用玄铁缓存操作。收到 A210 的测试反馈后，作者表示下一版只会匹配 SF21H8898 的 mimpid 0x8a000。[第三版在 SF21H8898 上测试了以太网发送时出现旧数据的问题。](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107454.html)

勘误匹配范围可能从整个核心型号缩小到特定实现，影响其他 C908 平台是否切换缓存路径。这是下一版计划，尚未成为内核行为。

### 4.7 模型 & 技术｜[torchaudio: fix build（torchaudio：修复构建）](https://github.com/riseproject-dev/python-wheels/pull/5391#issuecomment-7911951014)

北京时间 2026-12-21 20:26:38｜来源类型 RISE 项目讨论｜事件状态 讨论新进展

RISE 的 luhenry 反对删去 torchaudio 2.11.0 的 Python 3.11 目标，指出 riscv64 的缺口来自 torch 构建矩阵，要求先补 torch 的 cp311，再重建 torchaudio。[随后发布的 torch 2.15.0+cpu 附带 riscv64 的 cp311 wheel。](https://github.com/riseproject-dev/python-wheels/releases/tag/torch-v2.15.0%2Bcpu-20261221171133)[2.14.1+cpu 也提供了同一架构和 Python 版本的 wheel。](https://github.com/riseproject-dev/python-wheels/releases/tag/torch-v2.14.1%2Bcpu-20261221171258)

维护者把依赖缺失与上游不支持 Python 3.11 区分开来。这些附件只确认了 torch 一侧的构建，尚未核实 torchaudio 2.11.0 的对应制品。

### 4.8 模型 & 技术｜[fix(arch-riscv): Handle unaligned scalar memory, Zcmop and per-hart WFI（fix(arch-riscv)：处理未对齐标量内存访问、Zcmop 和逐硬件线程的 WFI）](https://github.com/OpenXiangShan/GEM5/pull/1564)

北京时间 2026-12-21 19:36:47｜来源类型 项目 PR｜事件状态 已合并

香山 GEM5 为普通 RAM 中不超过 8 字节的非对齐标量访问启用拆分路径，识别 8 个 Zcmop 编码，并在 WFI 退休后只挂起发出指令的硬件线程。

这会改变 Linux 检查点中的内存复制、空闲线程和中断唤醒行为。设备和原子访问仍拒绝非对齐请求，此次未增加新的访存延迟模型。

### 4.9 模型 & 技术｜[Add Zilx indexed integer load tests（添加 Zilx 索引整数加载测试）](https://github.com/riscv/riscv-arch-test/pull/2250)

北京时间 2026-12-21 22:28:18｜来源类型 项目 PR｜事件状态 已合并

riscv-arch-test 按 Zilx 0.9 草案为 19 条索引加载指令增加特权和非特权测试，覆盖 RV32、RV64、地址对齐、PMP、指针掩码和保留编码。

实现者可以把异常路径和正常访存一起纳入指令一致性检查。Zilx 尚未批准，测试运行在实验流程中。

### 4.10 模型 & 技术｜[feat(Phr): advance PHR by 2 blocks（feat(Phr)：将 PHR 推进 2 个块）](https://github.com/OpenXiangShan/XiangShan/pull/7202)

北京时间 2026-12-21 15:39:54｜来源类型 项目 PR｜事件状态 已合并

香山 kunminghu-v3 分支将同一预测组内多个发生跳转的块组合成一份路径哈希，使路径历史可在一次更新中推进两个块。

依赖路径历史的预测器由此能看到同一组内的第二次跳转。单块行为保持不变，单元测试没有给出应用级性能提升。

### 4.11 模型 & 技术｜[init: initial version for nuclei t0 ecochip linux sdk（init：芯来 T0 生态芯片 Linux SDK 初始版本）](https://github.com/Nuclei-Software/nuclei-t0-linuxsdk/commit/0e42f082c2db0a8ea8200952f289933872471d78)

北京时间 2026-12-21 16:43:13｜来源类型 主干提交｜事件状态 初始源码已提交

芯来提交 T0 Linux SDK 初始源码，提供构建脚本和运行示例。N300 负责启动，两个运行域分别采用 ux900fd 和带向量扩展的 ux900fdv 双核集群。

这一划分决定了向量化二进制应部署到哪个运行域。两组集群之间没有硬件缓存一致性，不能当作一个共享系统运行。初始源码也不代表芯片量产。

### 4.12 模型 & 技术｜[feat(go2): connect Omni Agent to saved-map navigation（feat(go2)：将 Omni Agent 接入已保存地图的导航）](https://github.com/spacemit-robotics/unitree-go2/pull/18)

北京时间 2026-12-21 20:36:50｜来源类型 项目 PR｜事件状态 已合并

进迭时空 Go2 适配器订阅 /navigation/cmd_vel，运行时检查速度指令后再发布到 /cmd_vel_ai。地点列表可显示地图和最近的路线确认。[ROS 2 侧改从 Robot SDK 源码构建视觉定位和建图模块，接入 Go2 局部与全局规划器。](https://github.com/spacemit-robotics/ros2_spacemit_vslam/pull/3)[导航接口接受 map 和 odom 目标，拒绝过期请求。](https://github.com/spacemit-robotics/ros2_spacemit_vslam/pull/4)

规划器与机器人控制端的速度来源更明确，旧配置需要检查话题映射。作者在 K3 上验证了启动配置，现场定位、运动和语音导航仍待实机验证。

### 4.13 模型 & 技术｜[feat(vla): adapt SmolVLA and Pi0 to the installed K3 policy library（feat(vla)：使 SmolVLA 和 Pi0 适配已安装的 K3 策略库）](https://github.com/spacemit-com/model-zoo-vla/commit/15de922a0fac3b340ac9ef227ced3e5b9faaafd7)

北京时间 2026-12-21 14:58:05｜来源类型 主干提交｜事件状态 已进入主干

进迭时空调整 SmolVLA 和 Pi0 的构建与后端调用，使用 K3 安装的策略库，并同时查找 MTMD、llama 和 GGML 等依赖。[配套说明要求更换策略静态库后重新链接 libvla，SmolVLA 可按配置接收一至三路 RGB 图像。](https://github.com/spacemit-com/model-zoo-vla/commit/c2ca912018d8db858668d6914da2f1c60b219e5c)

部署时只提供 libmtmd 已不足以完成链接。变更说明了集成方式，未给出机器人实测成功率。

## 五、AI 业界重磅

### 5.1 重磅｜[Introducing OpenAI Voyager（推出 OpenAI Voyager）](https://openai.com/index/voyager)

北京时间 2026-12-21 22:00:00｜来源类型 官方博客｜事件状态 合作计划公布

OpenAI 面向企业和科研机构推出 Voyager，首个提供的模型是 GPT-Ada。在限定面积的 RV64GC 乱序核设计评估中，模型编写 RTL，以 Spike 对照仿真。在最高推理强度下，90% 的设计通过全部三项要求，通过者的平均估算吞吐量为参考核的 5.0 倍。

这项评估将指令行为、面积约束和保留负载性能放进了同一轮设计验证。吞吐量由仿真每周期指令数乘以估计最高频率得到，未经过流片实测。合作计划也不表示模型已普遍开放。

### 5.2 重磅｜[Claude Sonnet 5.6 and Claude Opus 5.6 are now available on AWS（Claude Sonnet 5.6 和 Claude Opus 5.6 现已在 AWS 上提供）](https://aws.amazon.com/about-aws/whats-new/2026/12/claude-sonnet-opus-5-6-aws/)

北京时间 2026-12-21 23:00:00｜来源类型 AWS 官方公告｜事件状态 云服务上线

AWS 开放两种接入方式。Bedrock 提供统一接口，支持 Guardrails 和 Knowledge Bases。Claude Platform on AWS 提供 Anthropic 原生接口，并接入 AWS 计费与认证。[在美国 GovCloud 东西两个区域，Sonnet 5.6 普遍可用，Opus 5.6 面向符合条件的客户。](https://aws.amazon.com/about-aws/whats-new/2026/12/claude-sonnet-opus-5-6-govcloud/)

已有应用可根据接口兼容性和治理需求选择部署路径。具体可用性受区域和账户资格限制。

### 5.3 模型 & 技术｜[JAX v0.12.2（JAX v0.12.2）](https://github.com/jax-ml/jax/releases/tag/jax-v0.12.2)

北京时间 2026-12-21 20:26:27｜来源类型 项目发行记录｜事件状态 正式版已发布

JAX 将实验性 thunky 接口提升为 jax.executor，支持编写、检查、拼接和执行 XLA GPU 的 ThunkExecutor 程序。新接口 dot_general_ext 可描述分块缩放与 1:m 结构化稀疏。

运行时还能用 execution_options 给已编译函数传递逐次执行选项，避免为此重新跟踪或编译。选项语义由运行时定义，具体硬件支持仍需分别验证。

### 5.4 模型 & 技术｜[Up to 4.5x faster LFM3 on laptops and phones with DFlash2 drafters（借助 DFlash2 草稿模型，LFM3 在笔记本电脑和手机上最高提速 4.5 倍）](https://huggingface.co/blog/LiquidAI/lfm3-dflash2)

北京时间 2026-12-22 02:12:39｜来源类型 官方博客｜事件状态 草稿模型发布

Liquid AI 发布适配 LFM3-1.7B 和 LFM3-VL-2B 的 DFlash2 草稿模型。作者报告，LFM3-1.7B 在 Galaxy S26 Ultra 上达到每秒 178 个词元，在 M5 Max 上达到每秒 1,353 个词元，分别为无草稿模型时的 4.5 倍和 3.4 倍。

草稿模型一次提出多条候选路径，目标模型批量验证，可减少逐词解码的访存开销。数据来自厂商的 4 位权重配置，手机采用针对 Snapdragon NPU 的格式，不能横推到其他后端。

### 5.5 模型 & 技术｜[Introducing GPT‑6.2 Cyber and cyber-critical models in Daybreak（在 Daybreak 中推出 GPT‑6.2 Cyber 和网络安全关键模型）](https://openai.com/index/introducing-gpt-6-2-cyber)

北京时间 2026-12-21 08:00:00｜来源类型 官方博客｜事件状态 限定客户开放

OpenAI 将 GPT‑6.2 Cyber 向部分 Daybreak Red 客户开放，接入渠道包括 Amazon Bedrock。Daybreak Blue 则扩大了 GPT‑6 Astra 和 GPT‑6.1 Sol 的测试邀请范围。

企业安全团队能否评估同一模型取决于所处的服务计划。各层级获得的模型和访问条件不同，邀请测试不等于全面开放。

### 5.6 工具 & 产品｜[美团新版AI助手“小美”上线：能记住偏好、能自动下单，AI钱包初期额度封顶500元](https://tech.ifeng.com/c/8z2Db6qktcl)

北京时间 2026-12-21 13:12:07｜来源类型 凤凰网科技｜事件状态 媒体报道

凤凰网科技报道，美团推出新版“小美”独立应用。用户可在隔离账户内设置预算、商家范围和有效期，授权后由助手选购、下单并付款。

商品推荐与履约进入同一授权流程，预算和期限直接限定助手可执行的交易。初期总额度上限为 500 元，免密支付默认关闭。

## 六、总结与趋势观察

- **推理内存优化涉及状态复用和张量分片。** Buddy Compiler 保存编码结果和 KV 缓存，减少逐词解码时的重复计算（2.6）。IREE 让一组算子逐片执行，避免一次分配完整的中间张量（2.7）。单次分配上限与峰值占用是不同指标。

- **Triton 和 TileLang 修正了低精度转换中的数值问题。** Triton 修正了 gfx942 上的软件转换，E4M3 的 NaN 不再被转成有限值（3.5）。TileLang 在 CUDA 上将 64 位整数直接转为 bf16，避免了先转为 float 再转为 bf16 造成的二次舍入（3.6）。

- **RISC-V 的预编译包仍有不同的兼容边界。** oneDNN 提供 RV64 的 OpenMP CPU 包（4.1），Triton-RISC-V 用 wheel 标签标出 Python ABI 和 Linux 平台要求（3.1）。RISE 为两个版本的 torch 发布了 riscv64 的 cp311 制品。这些制品不能证明 torchaudio 2.11.0 已提供对应构建（4.7）。

## 附录：信源说明

- PyTorch、LLVM、RISE 社区和 Linux RISC-V 邮件列表提供提案、回复与测试背景。讨论中的计划以作者所述阶段为限。
- Buddy Compiler、IREE、Triton、TileLang、oneDNN、openRuyi、香山、芯来和进迭时空的项目记录区分源码合入、预发布和正式制品。
- OpenAI、AWS、JAX、Liquid AI 的公开材料及凤凰网科技的报道用于说明产品与研究进展。性能数字限于所列设备、模型、输入和测量方法，仿真估算与实机测量分别标注。

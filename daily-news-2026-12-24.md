# Codex 技术情报每日动态（2026-12-24）

调研窗口为北京时间 2026-12-23 05:58:14 至 2026-12-24 09:32:42.945864，左开右闭。  
覆盖方向包括 PyTorch、LLVM/MLIR、Triton & TileLang、RISC-V 和 AI 业界。  
信息口径以项目公告、发行记录、开发者原帖及原创报道为准。性能数字沿用原作者的测试条件。

## 今日要闻

- [智谱开放 754B 参数的 GLM-5.4 权重，开发者可从 Hugging Face 和 ModelScope 获取。](https://www.ithome.com/1/046/592.htm)
- [SpacemiT-EP v2.1.0-a4 支持将静态模型离线编译为 EPC，K1 和 K3 可在运行时省去 ONNX Runtime。](https://github.com/spacemit-com/spacemit-ep/releases/tag/2.1.0-a4)
- [TileLang 收到 Intel XPU 后端提案，拟在同一个目标下提供 MLIR 与 SYCL 两条代码生成路径。](https://github.com/tile-ai/tilelang/issues/5417)
- [Orange Pi RV2 上的 K1 原子操作异常在主线和厂商内核中均有复现报告，两组测试共用固件，根因未定。](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107593.html)
- [香山 NEMU 发布 v2026.12.r14，加入 x86-64 宿主上的 RISC-V 即时编译引擎和 RVV 快路径。](https://github.com/OpenXiangShan/NEMU/releases/tag/v2026.12.r14)
- [LLVM 社区提出两项 Windows 测试加速方案，作者合用后将三套 lit 测试从 893 秒缩短到 286 秒。](https://discourse.llvm.org/t/93286)

## 今日索引

- **一、PyTorch 生态核心动态**　PyTorch 修正训练中的参数覆盖与低精度梯度问题，ExecuTorch 统一音频模型导出。
- **二、LLVM/MLIR 最新进展**　Buddy 增加 Ztt v0.7 方言并优化 K3 推理，MLIR 修正归约向量化错误。
- **三、Triton & TileLang 技术动态**　TileLang 讨论 Intel XPU 双后端，Triton 调整工作线程间通信和 AMD 原子操作的同步。
- **四、RISC-V 核心新闻**　K1 与 K3 新增静态模型部署路径，NEMU 引入 JIT，RISE 发布 torchvision 构建。
- **五、AI 业界重磅**　智谱开放 GLM-5.4 权重，vLLM 说明循环层推理，Bedrock 新增欧盟区域路由。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[Qualcomm quantizer: torch.stack cuts off inputs that are larger than the first one（Qualcomm 量化器：torch.stack 会截断大于首个输入的输入值）](https://github.com/pytorch/executorch/issues/27266)

北京时间 2026-12-24 02:55:08｜来源类型 项目问题报告｜事件状态 作者报告，待确认

ExecuTorch 用户在 1.7.0 和主干上报告，QnnQuantizer 处理量程差异很大的输入时，量化后的 torch.stack 将 10 和 20 都压到了 2.36。对照组用 unsqueeze 加 cat，保留了这两个值。

偏差在 QNN 执行之前已经出现，定位问题时可以单独比对量化图。报告使用合成样例，尚未确认实际模型的误差规模。

### 1.2 模型 & 技术｜[Fix DDPOptimizer donated-buffer corruption from mixed eager/lazy backward (#209740)（修复混合即时与惰性反向传播导致的 DDPOptimizer 捐赠缓冲区损坏 (#209740)）](https://github.com/pytorch/pytorch/commit/0418afa80d06ba2a9fe67f405a833bb584701958)

北京时间 2026-12-24 06:14:40｜来源类型 主干提交｜事件状态 已进入主干

PyTorch 让惰性编译的反向图读取自身的前向元数据。此前，同一模型的分桶混用即时和惰性编译时，Inductor 可能把参数错当作可复用缓冲区，在优化器更新前原地覆盖它。

修正直接关系到分布式编译训练的权重完整性。作者在 CPU、单进程 Gloo 上复现，跨节点影响范围尚不明确。

### 1.3 模型 & 技术｜[\[CPU\]\[CUDA\] Compute reduced precision loss backward norms in opmath (#208932)（\[CPU\]\[CUDA\] 用 opmath 计算低精度损失反向传播的归一化因子 (#208932)）](https://github.com/pytorch/pytorch/commit/6fa7c8ed05bb79014e3b4687d83e3d1be17bf375)

北京时间 2026-12-24 01:19:25｜来源类型 主干提交｜事件状态 已进入主干

ATen 在 CPU 和 CUDA 的 Huber、MSE 及 CUDA 的 Smooth L1 反向内核中，用更高精度计算均值归一化因子和中间结果，返回时再舍入。

此前 half 中的 1/N 在 N 超过 2²⁵ 时可能舍入为零，让一整批梯度消失。最终梯度仍受输出类型的表示范围约束。

### 1.4 模型 & 技术｜[\[Titan\]\[inductor\] key the FX graph and AOTAutograd caches on custom ops' output metadata (#208819)（\[Titan\]\[inductor\] 用自定义算子的输出元数据作为 FX 图和 AOTAutograd 缓存键的一部分 (#208819)）](https://github.com/pytorch/pytorch/commit/fc06b46475a3557e402400ae50edbc7311c55a90)

北京时间 2026-12-23 17:16:29｜来源类型 主干提交｜事件状态 已进入主干

Inductor 把自定义算子的输出元数据、布局标签和算子签名纳入 FX 图与 AOTAutograd 缓存键。

修改 register_fake 或布局约束后，可以避免因复用旧编译结果而崩溃。元数据变化会触发缓存未命中，不能据此推断编译耗时下降。

### 1.5 模型 & 技术｜[Add the shared audio export pipeline (#26543)（添加共享音频导出流水线 (#26543)）](https://github.com/pytorch/executorch/pull/26543)

北京时间 2026-12-23 23:12:29｜来源类型 项目 PR｜事件状态 已合并

ExecuTorch 用 PreparedMethod 一起声明示例输入、动态形状、输入输出约定和后续调用，量化与后端转换共用这份定义。[Whisper 导出覆盖编码器、交叉注意力 K/V 和带位置缓存的解码器。](https://github.com/pytorch/executorch/pull/27182)[Pocket TTS 接入自己的检查点布局和音色资源。](https://github.com/pytorch/executorch/pull/27183)[Phonon 入口组合 FlowLM 和流式 Mimi 权重。](https://github.com/pytorch/executorch/pull/27181)

语音识别和合成模型可以复用多方法导出流程。各模型仍有各自的权重、缓存和配套资源要求。

### 1.6 模型 & 技术｜[Write mutation outputs back to persistent Vulkan buffers (#26320)（将变更输出写回持久 Vulkan 缓冲区 (#26320)）](https://github.com/pytorch/executorch/pull/26320)

北京时间 2026-12-24 05:23:40｜来源类型 项目 PR｜事件状态 已合并

ExecuTorch 的 Vulkan 引擎先保留可能被覆盖的源数据，再在设备上写回状态，解除更新输出必须与目标共用存储的限制。[配套变更让预打包和命令重放结束后，持久缓冲区保持可供计算读取的状态。](https://github.com/pytorch/executorch/pull/27195)

流式模型的下一次调用可以读到上次写回的状态。只有标记为持久的状态走相应路径，旧模型沿用既有行为。

### 1.7 模型 & 技术｜[XNNPACK: lower depth-covering Conv3d to Conv2d（XNNPACK：将覆盖整个深度的 Conv3d 转换为 Conv2d）](https://github.com/pytorch/executorch/pull/26398)

北京时间 2026-12-24 02:05:35｜来源类型 项目 PR｜事件状态 已合并

当卷积核覆盖输入的整个深度且深度方向没有填充时，ExecuTorch 可把帧并入通道后执行二维卷积。作者在 Cortex-A78AE 四线程上测试三帧 56×56 的 FP32 卷积，耗时从 690 毫秒降到 6.4 毫秒。

这类单输出帧算子可以走 XNNPACK 加速路径。该层内存占用从 4 MiB 增至 9 MiB，动态高宽仍走通用内核。

### 1.8 模型 & 技术｜[\[XPU\] Support nested fused SDPA on XPU (#205443)（\[XPU\] 在 XPU 上支持嵌套张量的融合 SDPA (#205443)）](https://github.com/pytorch/pytorch/commit/6c6740aa73f11ff53a70f02643cb6670c158b9d4)

北京时间 2026-12-23 14:07:50｜来源类型 主干提交｜事件状态 已进入主干

PyTorch 为跨步布局的嵌套张量注册 XPU 融合注意力与后端选择内核。节省内存的路径覆盖 PVC，Flash 路径限 BMG。

变长输入在支持的硬件上可直接调用融合内核。当前不覆盖因果掩码、dropout 和梯度计算，jagged 布局仍走数学实现。

## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[\[RFC\] OpenACC offloading CLI and mixing offloading models in the clang/flang driver（\[RFC\] OpenACC 卸载命令行接口及在 clang/flang 驱动中混用卸载模型）](https://discourse.llvm.org/t/93290)

北京时间 2026-12-24 03:08:56｜来源类型 项目 RFC｜事件状态 征求意见

提案希望让 flang -fopenacc 直接生成可卸载执行的程序，沿用 CUDA、HIP 和 OpenMP 的目标架构与工具链选项，并在驱动中明确处理多种编程模型的组合。

同一 Fortran 工程里既有 OpenMP 又有 OpenACC 时，用户需要知道哪些区域会交给设备执行。作者建议按验证进度逐步放开组合，尚不支持的组合仍应报错。

### 2.2 模型 & 技术｜[\[RFC\]\[Clang\]\[LLD\] Opt-in link-time ODRV detection（\[RFC\]\[Clang\]\[LLD\] 可选的链接时 ODRV 检测）](https://discourse.llvm.org/t/93288)

北京时间 2026-12-24 01:54:22｜来源类型 项目 RFC｜事件状态 征求意见

Clang 与 LLD 的提案在链接时比较不同翻译单元的定义。类型模式提取特定类型结构的指纹，完整模式复用 Clang 的 ODRHash，还允许豁免指定冲突。

同名结构体的成员在两处分别声明为 int 和 long，即使链接成功，也可能造成调用双方对布局的理解不一致。完整模式会增加目标文件体积，跨编译器版本如何避免误报仍在讨论。

### 2.3 模型 & 技术｜[\[RFC\] Faster lit tests on Windows & out-of-tree llvm-buildozer（\[RFC\] 加快 Windows 上的 lit 测试并引入树外工具 llvm-buildozer）](https://discourse.llvm.org/t/93286)

北京时间 2026-12-24 01:10:34｜来源类型 项目 RFC｜事件状态 征求意见

提案把减少工具启动开销的改动与进程复用工具 llvm-buildozer 分开。作者在 64 线程 Windows 机器上运行 LLVM、Clang 和 LLD 的 52,470 项测试，主干用时 893 秒，单用复用工具为 769 秒，两者合用为 286 秒。

分开测量可看出，缩减每次启动的工作量也是加速的重要来源。树外工具仍属实验，限 x64。数据来自启用断言、只构建 X86 目标的配置。

### 2.4 模型 & 技术｜[\[RFC\]\[SCF\] replaceWithAdditionalYields for scf.if, scf.index\_switch, scf.while（\[RFC\]\[SCF\] 用于 scf.if、scf.index\_switch、scf.while 的 replaceWithAdditionalYields）](https://discourse.llvm.org/t/93212/2)

北京时间 2026-12-23 23:33:19｜来源类型 技术社区｜事件状态 讨论新进展

提案希望为三类 SCF 操作补齐类似 scf.for 的接口，让变换能通过现有控制流传递额外值。YoniKF 本次提交了 scf.while 的实现供评审，用独立回调分别生成 scf.condition 和 scf.yield 的新增值。

两个出口可以分别处理传给循环体和下一轮迭代的数据。scf.if 和 scf.index_switch 仍取决于先行实现的评审结果。

### 2.5 模型 & 技术｜[\[RFC\] Separate register descriptions from saved register layouts（\[RFC\] 将寄存器描述与寄存器保存布局分离）](https://discourse.llvm.org/t/93249/9)

北京时间 2026-12-24 06:31:48｜来源类型 技术社区｜事件状态 讨论新进展

LLDB 提案把字节偏移移出寄存器描述，让 Linux 与 FreeBSD 等系统复用 RISC-V 寄存器定义。mchoo 报告，优化原型后，缓存寄存器读取相对主干的耗时增幅从 28.90% 收窄到 0.71%。

复测减轻了对布局分离必然拖慢调试器的担忧。这是作者的原型数据，不能推算所有进程插件的开销。

### 2.6 模型 & 技术｜[\[mlir\]\[Linalg\] Fix vectorization of reductions with invariant operands（\[mlir\]\[Linalg\] 修复含不变操作数的归约向量化）](https://github.com/llvm/llvm-project/pull/238302)

北京时间 2026-12-24 02:01:42｜来源类型 项目 PR｜事件状态 已合并

MLIR 在构建向量归约前，把循环不变标量广播到迭代空间。此前将 4×8 张量沿第二维求和时，累加常量 c 可能只执行一次，结果从应有的 init + 8 × c 变成 init + c。

此类错误能通过编译却改变数值，直接影响从高层计算图下沉的归约。修正针对含归约循环的情况，纯并行计算仍采用逐元素语义。

### 2.7 模型 & 技术｜[\[midend\]\[BDLAME\] Add Ztt v0.7 matrix dialect and lowering（\[midend\]\[BDLAME\] 添加 Ztt v0.7 矩阵方言与转换）](https://github.com/buddy-compiler/buddy-mlir/pull/1125)

北京时间 2026-12-23 22:57:24｜来源类型 项目 PR｜事件状态 已合并

Buddy-MLIR 新增 BDLAME 方言，描述矩阵寄存器、分块配置、访存、稠密与稀疏运算及事件同步。buddy-opt 可将这些操作转换为 LLVM 内建调用。

Ztt v0.7 的矩阵操作有了从 MLIR 表达到 RV32、RV64 代码生成的检查路径。作者验证了示例的翻译、汇编和目标文件生成，未提供芯片吞吐量。

### 2.8 模型 & 技术｜[\[midend\]\[models\] Optimize PaddleOCR-VL-0.9B FP16 on K3 A100（\[midend\]\[models\] 在 K3 A100 上优化 PaddleOCR-VL-0.9B FP16）](https://github.com/buddy-compiler/buddy-mlir/pull/1076)

北京时间 2026-12-23 15:38:50｜来源类型 项目 PR｜事件状态 已合并

Buddy 在进迭 K3 A100 上串起 PNG 或 JPEG 输入、静态 KV 缓存和 C++ 文本解码。作者在七行中文样本上测得，从图像输入到输出文字的中位耗时为 68.27 秒。

测试覆盖完整文字生成，便于区分图像处理和模型执行成本。该路径使用固定 OCR 提示词，单张样本的耗时无法代表识别准确率或批量吞吐。

### 2.9 模型 & 技术｜[\[frontend\] Fix three graph lowerings that Qwen4-MoE hits（\[frontend\] 修复 Qwen4-MoE 触发的三处图转换问题）](https://github.com/buddy-compiler/buddy-mlir/pull/1139)

北京时间 2026-12-23 23:48:58｜来源类型 项目 PR｜事件状态 已合并

Buddy 前端按占位符定位应转置的权重，替换嵌套参数与重复引用中的旧节点，并修正 aten.mean.dim 省略 keepdim 和删除维度时的处理。

同形状投影不再仅凭形状和类型选择权重，归约也能保留无关的单例维度。这三处变更只覆盖 Qwen4-MoE 移植涉及的图变换。

### 2.10 模型 & 技术｜[\[frontend\] Optimize K3 W4 decode matmuls with split-K and bandwidth-aware threading（\[frontend\] 用 split-K 和带宽感知的线程调度优化 K3 W4 解码矩阵乘法）](https://github.com/buddy-compiler/buddy-mlir/pull/1142)

北京时间 2026-12-24 01:35:34｜来源类型 项目 PR｜事件状态 已合并

Buddy 对单行解码按 K 维拆分工作，并限制带宽密集任务的线程数。作者在 K3 上交替测试 DeepSeek-R1-Distill-Qwen-1.5B，三轮平均解码速度从 26.52 增至 27.36 token/s。

少量输出块也能动用多个线程，实测提速 3.2%。求和顺序改变后，生成文本后半段出现分歧，WikiText-2 困惑度从 43.5207 变为 43.5539。

### 2.11 模型 & 技术｜[\[frontend\]\[tools\] Support K3 IME prefill chunks in multiples of 64 rows（\[frontend\]\[tools\] 支持行数为 64 的倍数的 K3 IME 预填充分块）](https://github.com/buddy-compiler/buddy-mlir/pull/1143)

北京时间 2026-12-24 02:02:05｜来源类型 项目 PR｜事件状态 已合并

Buddy 把大块预填充拆成多个 64 行单元送入 K3 矩阵引擎，解除分块只能为 64 行的限制。

采用 512 行分块的模型也能走 IME 路径。作者对既有 64 行模型比对了导入产物。更大分块的板上数据来自完整移植，无法分离这次改动的收益。

### 2.12 模型 & 技术｜[\[RISCV\]\[GISel\] Support scalable vector fpext and fptrunc（\[RISCV\]\[GISel\] 支持可伸缩向量的 fpext 和 fptrunc）](https://github.com/llvm/llvm-project/pull/255741)

北京时间 2026-12-24 03:18:27｜来源类型 项目 PR｜事件状态 已合并

LLVM 的 RISC-V GlobalISel 增加浮点向量扩宽和截窄路径，复用带向量长度的模式选择转换指令。

涉及 f16 的这类转换只需 Zvfhmin。目前要求两端元素位宽相差一倍，f16 与 f64 之间仍未打通。

### 2.13 模型 & 技术｜[\[Codegen\] Keep a dynamic-shaped gather scalar without vector sizes（\[Codegen\] 没有向量尺寸时让动态形状的 gather 保持标量形式）](https://github.com/iree-org/iree/pull/25503)

北京时间 2026-12-24 00:14:35｜来源类型 项目 PR｜事件状态 已合并

IREE 在未指定向量尺寸且 gather 输出形状动态时，改用循环执行。此前按 8 列分块处理 10 列的表，尾块可能触发非法向量尺寸断言。

关闭向量掩码的 AArch64 目标可以避开这类编译失败。尾块按标量执行，未报告性能收益。

## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[\[RFC\] Intel XPU backends (MLIR back-end and SYCL back-end) for TileLang DSL on Intel GPUs (PVC: Xe-HPC ISA, B70: Xe2 ISA, CRI: Xe3P ISA)（\[RFC\] 面向 Intel GPU（PVC：Xe-HPC ISA，B70：Xe2 ISA，CRI：Xe3P ISA）的 TileLang DSL Intel XPU 后端（MLIR 后端和 SYCL 后端））](https://github.com/tile-ai/tilelang/issues/5417)

北京时间 2026-12-24 00:43:47｜来源类型 项目 RFC｜事件状态 征求意见

提案为 TileLang 增加统一的 xpu 目标，共用前端、算子转换、内核 ABI 和 PyTorch-XPU 适配器。默认 MLIR 路径在工作组级生成 XeGPU，遇到需要控制指令顺序的内核或不支持的模式时转到线程级 XeVM。另一条路径生成 SYCL C++。

同一套算子描述可以在编译器自动分配布局和手工安排指令之间选择。作者正在征求上游对接入点和提交顺序的意见，三种架构尚不能视为已获主线支持。

### 3.2 模型 & 技术｜[\[BUG\]\[CUDA\] On SM100 a 1D bulk TMA load ignores a cluster barrier: CTA 0 does not wait for CTA 1's data（\[BUG\]\[CUDA\] 在 SM100 上，一维批量 TMA 加载忽略集群屏障：CTA 0 不等待 CTA 1 的数据）](https://github.com/tile-ai/tilelang/issues/5415)

北京时间 2026-12-23 16:56:53｜来源类型 项目问题报告｜事件状态 作者报告，待确认

用户在 B200 上测试 TileLang 0.1.16，发现常量形状使连续访存走一维批量加载，两组线程各自通知本地屏障。首轮 6,400 次检查中，CTA 1 的数据每次都在加载完成前被读取，动态形状对照组为零次。

仅改变形状表达就可能影响双 CTA 矩阵乘法的同步正确性。这是作者的特定内核复现，第二轮提前读取为 6,376 次，尚无上游修复结论。

### 3.3 模型 & 技术｜[\[Gluon\]\[Blackwell\] Support SMEM placement hints to reduce shared-load wavefronts during tcgen05 MMA（\[Gluon\]\[Blackwell\] 支持 SMEM 放置提示以减少 tcgen05 MMA 期间共享内存加载的波前数）](https://github.com/triton-lang/triton/issues/13398)

北京时间 2026-12-23 15:36:03｜来源类型 技术社区提案｜事件状态 方案讨论

Gluon 用户建议让分配器考虑 UMMA 与 LSU 并发读取。在 B200 对照测试中，保持分配总量和矩阵操作数位置不变，将读取缓冲区偏移从 96 KiB 移至 128 KiB，共享加载波前数降至约九分之一。

在缓冲区后方补同样的空间没有这种效果，数据位置值得单独测量。波前数是硬件计数器指标，不能换算成注意力内核的整体加速倍数。

### 3.4 模型 & 技术｜[\[TritonGPU\] Use CTA-scoped relaxed stores for warp specialization（\[TritonGPU\] 为 warp 专门化使用 CTA 作用域的宽松存储）](https://github.com/triton-lang/triton/pull/13397)

北京时间 2026-12-23 19:52:33｜来源类型 项目 PR｜事件状态 已合并

Triton 让工作 warp 的命令、捕获参数和退出信号使用 CTA 作用域的宽松原子存储，同时统一读写双方的紧凑字段偏移。

此前多个线程可能竞争写入，描述符填充还会使指针高位覆盖命令字节。原有 CTA 屏障继续承担同步职责。

### 3.5 模型 & 技术｜[\[AMD\] Hoist fences for multi-element non-relaxed global atomics（\[AMD\] 将多元素非宽松全局原子操作的栅栏移出循环）](https://github.com/triton-lang/triton/pull/13380)

北京时间 2026-12-23 22:53:45｜来源类型 项目 PR｜事件状态 已合并

当一个原子操作拆成多条指令时，AMD 后端按语义在循环前设置释放栅栏、在循环后设置获取栅栏。

首尾元素被掩码屏蔽而中间元素执行时，所需的内存顺序仍可保留。适用范围限于需要拆分的非宽松原子操作。

### 3.6 模型 & 技术｜[\[ConSan\] Model directed async fences across cluster mbarriers（\[ConSan\] 对跨集群 mbarrier 的定向异步栅栏建模）](https://github.com/triton-lang/triton/pull/13396)

北京时间 2026-12-23 07:01:56｜来源类型 项目 PR｜事件状态 已合并

ConSan 在释放栅栏处记录写入快照，经集群屏障传递，并在获取栅栏处授予异步访问权限。

检查器能区分已经发布给 TMA 或 MMA 的数据与释放后才发生的写入。覆盖写会使旧快照失效，屏障到达本身不能证明新增写入已发布。

### 3.7 模型 & 技术｜[\[AMD\]\[GFX1250\] Enable 8bit wide \`AsyncCopyGlobalToLocal\`（\[AMD\]\[GFX1250\] 启用 8 位宽的 AsyncCopyGlobalToLocal）](https://github.com/triton-lang/triton/pull/13286)

北京时间 2026-12-23 22:22:18｜来源类型 项目 PR｜事件状态 已合并

Triton 为 GFX1250 启用 8 位宽的全局内存到 LDS 异步加载。

单字节数据现在有对应的硬件异步拷贝路径。16 位宽加载仍不受支持，拆成两次 8 位加载只是作者提出的后续办法。

## 四、RISC-V 核心新闻

### 4.1 重磅｜[v2.1.0-a4（v2.1.0-a4）](https://github.com/spacemit-com/spacemit-ep/releases/tag/2.1.0-a4)

北京时间 2026-12-23 17:03:20｜来源类型 项目发行记录｜事件状态 版本已发布

进迭发布 SpacemiT-EP v2.1.0-a4，静态模型可离线编译为 EPC，在 K1 或 K3 上脱离 ONNX Runtime 执行。Default 后端还新增 FP16 和 FP32 的 DeformConv、ReduceL2。

部署端可以按模型是否静态，在离线产物和 ONNX 插件两条路径之间选择。ONNX 路径需 1.31.1 或更新版本并显式注册插件。浮点 Gelu 即使标为 approximate="none"，默认也会走 QuickGelu，精度比对需注意配置。

### 4.2 重磅｜[Release v2026.12.r14（发布 v2026.12.r14）](https://github.com/OpenXiangShan/NEMU/releases/tag/v2026.12.r14)

北京时间 2026-12-23 19:04:35｜来源类型 项目发行记录｜事件状态 正式版已发布

香山 NEMU 的发行清单新增 x86-64 宿主上的 RISC-V 即时编译引擎、RVV 寄存器与计算快路径，并在矩阵访存前预查页映射。[JIT 在 FastREF 配置中启用。](https://github.com/OpenXiangShan/NEMU/pull/1344)

差分验证可以在参考模型一侧减少逐条解释指令的开销。独立 NEMU 和普通参考模型默认不启用这项 JIT，不能把引擎加入发行版等同于所有配置都提速。

### 4.3 模型 & 技术｜[SpacemiT K1 (X60): two harts both succeed in one lr.d/sc.d compare-and-swap（SpacemiT K1（X60）：两个硬件线程在同一次 lr.d/sc.d 比较并交换中均成功）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107593.html)

北京时间 2026-12-23 21:49:58｜来源类型 Linux RISC-V 邮件列表｜事件状态 讨论新进展

Liu Changjie 在 Orange Pi RV2 上复测同一次比较并交换出现两个成功者的报告。使用 GCC 13.3.0、-O2 和同一二进制，主线 7.4.0-rc4 与厂商 6.6.63-ky 各跑五轮默认测试，每轮均复现。

两线程都固定在 CPU 0 时，两套内核的计数均为零，给多核同步问题提供了对照。两次启动共用同一套 OpenSBI 与 U-Boot，尚无法区分处理器和固件因素。

### 4.4 模型 & 技术｜[Ruyi Firmware 20261224（Ruyi Firmware 20261224）](https://github.com/openRuyi-Project/ruyifirmware/releases/tag/20261224)

北京时间 2026-12-24 02:36:45｜来源类型 项目发行记录｜事件状态 预发布

openRuyi 发布 20261224 预发布制品，包含 K1 的调试包和常规包。[该标签纳入的构建变更将 BPI-F3 与 Orange Pi RV2 两份设备树打入同一 ROM，启动时按 EEPROM 产品名选择。](https://github.com/openRuyi-Project/ruyifirmware/commit/bf90679d3ffb00f37eba8a180783a67a48cadc57)[同版还为 K1 接入 USB Fastboot。](https://github.com/openRuyi-Project/ruyifirmware/commit/ef175f8f7818fa0d78eedc148e3a8f21ebc0e8fe)

两块开发板可以共用固件构建流程，减少维护两套板型镜像的工作。安装指南限定使用接受开发签名密钥的板卡，BPI-F3 的 eMMC 与 RV2 的 SPI NOR 使用不同介质镜像。

### 4.5 模型 & 技术｜[\[PATCH bpf v2 1/3\] riscv, bpf: Zero-extend narrow unsigned kfunc arguments on RV64（\[PATCH bpf v2 1/3\] riscv，bpf：在 RV64 上对较窄的无符号 kfunc 参数做零扩展）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107572.html)

北京时间 2026-12-23 13:47:13｜来源类型 Linux RISC-V 邮件列表｜事件状态 第 2 版补丁提议

补丁建议在 RV64 BPF JIT 的共享 ABI 辅助逻辑中，对寄存器和栈上的无符号字节、半字参数做零扩展，并覆盖 struct_ops 返回值。

示例中，高位残留会让 bpf_strchr 错过实际存在的字节 0xe9。32 位参数保留原有符号扩展，补丁还在评审。

### 4.6 模型 & 技术｜[ESP-SR Release V3.0.0（ESP-SR 发布 V3.0.0）](https://github.com/espressif/esp-sr/releases/tag/v3.0.0)

北京时间 2026-12-23 16:22:38｜来源类型 项目发行记录｜事件状态 正式版已发布

乐鑫 ESP-SR 统一一至四麦克风的音频前端，新增远场处理和多声源分离流水线。ESP32-P4 和 ESP32-S31 可使用 AECNet1 与 NSNet3。

开发者可以在一套接口中描述麦克风位置、输入通道和参考信号。不同模型支持的芯片范围各异，P4 的四麦克风测试结果不能直接套用到 S31。

### 4.7 模型 & 技术｜[docs(digital-human): add Avatar user guide（docs(digital-human)：添加 Avatar 使用指南）](https://github.com/spacemit-com/docs-ai/commit/01caf55ba98b2b44ffc8cacc4912d0d16fdf89d3)

北京时间 2026-12-23 14:56:15｜来源类型 项目集成指南｜事件状态 指南已发布

进迭公布 K3 本地语音驱动视频的集成指南，列出命令行、Python 和 C++ 接口。FeatherHuBERT 在 CPU 上提取语音特征，人物专用 INT8 UNet 经 SpacemiT EP 生成口型，再由硬件编码器输出视频。

指南给出了从音频到视频的具体部署路径，模型与素材需成套使用。文档支持范围为 K3 Bianbu LXQt 或 GNOME，不含语音识别、合成或对话功能。

### 4.8 模型 & 技术｜[torchvision-v0.29.1（torchvision-v0.29.1）](https://github.com/riseproject-dev/python-wheels/releases/tag/torchvision-v0.29.1-20261223165759)

北京时间 2026-12-24 00:58:06｜来源类型 项目发行记录｜事件状态 RISC-V 制品已发布

RISE 发布 torchvision 0.29.1 的五个 manylinux_2_39_riscv64 wheel 包，覆盖 CPython 3.11 至 3.14，包括 3.14 的自由线程 ABI。[配套修正把硬编码的版本列表改为构建矩阵，补上原先缺失的 cp311。](https://github.com/riseproject-dev/python-wheels/pull/5416)

这次发布补齐了 CPython 3.11 的视觉扩展制品。这是 RISE 的 RISC-V 构建，使用时仍需匹配 Python ABI、系统环境和 torch 版本。

### 4.9 模型 & 技术｜[feat(go2): start and stop person following from the agent by voice（feat(go2)：通过智能体用语音启动和停止人员跟随）](https://github.com/spacemit-robotics/unitree-go2/pull/23)

北京时间 2026-12-23 12:14:12｜来源类型 项目 PR｜事件状态 已合并

进迭的 Go2 控制程序支持语音启停双目跟随，确认回到 AI 行走模式后才开始跟随。作者在搭载 K3 的 Go2 上验证了起身后跟随、唤醒词停止和摇杆接管。

接管后切回 AI 模式即可重新发起跟随，旧会话的命令不能继续驱动机器人。已有安装需要合并短语配置。跟随时直接切换遥控器模式只经过软件测试。

### 4.10 模型 & 技术｜[feat(g1): integrate authorized voice actions with the stock Omni Agent core（feat(g1)：用原版 Omni Agent 核心集成经授权的语音动作）](https://github.com/spacemit-robotics/humanoid_unitree_g1/pull/52)

北京时间 2026-12-24 09:31:07｜来源类型 项目 PR｜事件状态 已合并

进迭为 G1 接入语音动作，手动控制时仍可对话，执行运动需操作员授权。特定舞蹈还需确认，规划器离线时不执行这类请求。[配套操作服务把语音授权与每次动作的短期控制权分开，派发前检查会话和许可列表。](https://github.com/spacemit-robotics/humanoid_common/pull/66)

语音交互与执行动作分开授权，人工接管时可以撤销正在执行的动作。作者用注入的语音转写在 MuJoCo 中验证，未验证真实麦克风、语言模型质量和实体运动。

### 4.11 模型 & 技术｜[ggml-spacemit: pack IME2 panels directly from convolution inputs（ggml-spacemit：直接从卷积输入打包 IME2 面板）](https://github.com/spacemit-com/llama.cpp/pull/123)

北京时间 2026-12-23 14:19:36｜来源类型 项目 PR｜事件状态 已合入 mtmd-backend 分支

进迭在 llama.cpp 的 mtmd-backend 分支调整卷积输入打包。作者以 K3 IME2、8 个工作线程和 Spine Runtime 0.7.5 跑 Qwen3-ASR-0.6B，AISHELL-1 开发集 200 条音频的总耗时从 131.162 秒降至 122.124 秒。

相对配对的 CPU 基线，耗时降低 6.89%，200 条原始转写完全一致。结果使用 Q4_0 文本权重和 Q8_0 投影器，不能外推到其他量化方案或上游默认分支。

### 4.12 模型 & 技术｜[feat(verification): add miniOS kernel and RV64 system tests（feat(verification)：添加 miniOS 内核和 RV64 系统测试）](https://github.com/OpenXiangShan/XSEC/commit/f210f5cde87c3186ebfa841d34683b9e9cacb34a)

北京时间 2026-12-23 15:25:27｜来源类型 主干提交｜事件状态 已进入主干

香山 XSEC 仓库纳入 miniOS 内核、文件系统测试数据与用户态回归程序，并调整 Spike 运行说明。

测试从单条指令延伸到进程管理、虚拟内存、文件系统和多核并发，便于在系统调用路径检查行为。提交提供测试环境，未给出所有模拟器和 RTL 配置的通过结论。

## 五、AI 业界重磅

### 5.1 重磅｜[智谱开源 GLM-5.4 AI 模型，总参数 754B](https://www.ithome.com/1/046/592.htm)

北京时间 2026-12-23 22:53:13｜来源类型 IT之家｜事件状态 权重已开放

据 IT之家报道，智谱已在 Hugging Face 和 ModelScope 开放 GLM-5.4 权重。该模型总参数量为 754B，采用 Loop Transformer 架构。

开发者可以取得权重，自行评估推理框架的适配与资源需求。模型在 11 月已发布，API 于 12 月 2 日上线。本次新增的是权重下载渠道。

### 5.2 模型 & 技术｜[GLM-5.4 on vLLM: Day-0 Support for Large Looped Model（vLLM 上的 GLM-5.4：首日支持大型循环模型）](https://vllm.ai/blog/2026-12-23-glm54-day0)

北京时间 2026-12-23 08:00:00｜来源类型 官方博客｜事件状态 适配说明已发布

vLLM 介绍了 GLM-5.4 的推理实现。解码器中间的 28 层运行两次，每个 token 经过 106 层计算，检查点只存 78 层。第二轮复用权重和 top-k 选择，独立保存滑动窗口 KV。

估算推理资源时，权重占用、实际计算量与 KV 缓存需要分别计算。文中的吞吐数据依赖 GB300、特定精度和并发配置，不能直接外推到其他设备。

### 5.3 模型 & 技术｜[Animating worlds（让世界动起来）](https://openai.com/index/animating-worlds)

北京时间 2026-12-23 08:00:00｜来源类型 官方博客｜事件状态 演示已公开

OpenAI 公布 Voyager 动画样片及分项演示，展示艺术家如何借助 GPT‑Ada 编写代码、操作专业三维工具，分别修改角色、环境与镜头运动。

场景要素可独立编辑，调整灯光或动作时可以保留其他制作决定。展示来自人与模型协作，Voyager 仍面向获选企业和研究机构。

### 5.4 工具 & 产品｜[Claude Fable 5.2 and Mythos 5.2 now available on Amazon Bedrock with EU cross-Region inference（Claude Fable 5.2 和 Mythos 5.2 现已支持 Amazon Bedrock 的欧盟跨区域推理）](https://aws.amazon.com/about-aws/whats-new/2026/12/claude-fable-mythos-bedrock-eu/)

北京时间 2026-12-24 00:00:00｜来源类型 AWS 官方公告｜事件状态 服务已开放

AWS 为 Claude Fable 5.2 和 Mythos 5.2 开放欧盟跨区域推理。发往欧盟推理配置的请求仅在欧盟区域间路由。

有欧洲数据驻留需求的客户可以让推理在多个欧盟区域间分配。Mythos 5.2 仍限通过 Anthropic 相应验证计划的组织，全球跨区域配置也继续保留。

### 5.5 工具 & 产品｜[0.180.0（0.180.0）](https://github.com/openai/codex/releases/tag/rust-v0.180.0)

北京时间 2026-12-23 09:47:07｜来源类型 项目发行记录｜事件状态 正式版已发布

Codex 0.180.0 可跟踪长时间运行的 MCP 任务，并在终端界面和 codex exec 中展示实时进度。符合条件的 workspace-write 会话默认启用自动审批复核。

脚本调用方可以观察外部任务执行进度，减少在任务完成前反复查询的需要。显式指定的复核方式和托管策略仍然生效。

### 5.6 行业 & 人事｜[Amazon pulls AI toys for children as investigation reveals one shared chemical weapons instructions（亚马逊下架儿童 AI 玩具，调查发现其中一款提供了化学武器相关操作说明）](https://www.abc.net.au/news/2026-12-24/amazon-pulls-ai-toys-for-children-after-inappropriate-behaviour/107534202)

北京时间 2026-12-24 07:39:20｜来源类型 澳大利亚广播公司（ABC）｜事件状态 澳大利亚站下架

澳大利亚广播公司调查两款儿童对话玩具后，亚马逊澳大利亚站撤下相关商品。亚马逊向该媒体表示，品牌须先获批准，并满足额外安全和隐私要求才能销售这类玩具。

面向儿童的语音交互内容已直接影响产品能否上架。调查针对特定样品和澳大利亚站，无法据此判断其他站点或同类产品的处置情况。

## 六、总结与趋势观察

- **K3 的预填充与解码需要不同的并行策略。** Buddy 在预填充时把大块拆成 64 行单元交给矩阵引擎（2.11），解码时则沿 K 维拆分单行计算，并控制同时读取权重的线程数（2.10）。
- **改变计算图时，数值正确性取决于被保留的信息。** 自定义算子的输出布局改变后，Inductor 需要重新判断缓存是否有效（1.4）。MLIR 即使遇到循环不变的标量，也要保留它在归约中实际参与计算的次数（2.6）。
- **机器人语音控制把识别指令与取得运动控制权分开。** Go2 在实机上验证了行走模式确认和摇杆接管（4.9）。G1 把操作员授权与单次动作许可分开，目前只验证到仿真阶段（4.10）。

## 附录：信源说明

项目发行与代码记录来自 PyTorch、ExecuTorch、LLVM、IREE、Buddy Compiler、Triton、TileLang、香山、进迭、openRuyi、RISE、乐鑫及 OpenAI。设计和复测材料来自项目议题、LLVM Discourse 与 Linux RISC-V 邮件列表。模型和服务信息还引用 vLLM、AWS、IT之家和澳大利亚广播公司（ABC）。

发行时间按项目发布记录，代码合入时间按合并记录或主干提交，讨论进展按发言时间。官方博客采用原站时间，RSS 的零时时标仅表示标注的发布日期。硬件实测、模拟器和原型数据分别受设备、软件版本及工作负载约束。

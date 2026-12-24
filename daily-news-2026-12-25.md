# Codex 技术情报每日动态（2026-12-25）

调研窗口为北京时间 2026-12-24 09:31:07 至 2026-12-25 06:00:31.338256，左开右闭。  
覆盖方向包括 PyTorch、LLVM/MLIR、Triton & TileLang、RISC-V 和 AI 业界。  
信息口径以项目发行记录、技术讨论、代码变更和原创报道为准。实验数据沿用作者的测试条件。

## 今日要闻

- [腾讯正式发布并开源 Hy4.1 flash，维持上一版定价。腾讯称，在用户自愿反馈的案例中，总词元消耗减少 30% 以上。](https://www.ithome.com/1/046/799.htm)
- [进迭发布面向 Linux 和 OpenHarmony 的 riscv64 ONNX Runtime 1.32.0，调整了大矩阵乘法的缓冲区分配。](https://github.com/spacemit-com/onnxruntime/releases/tag/v1.32.0%2Bspacemit-a0)
- [RISE 的 Python 包索引列出 vLLM 0.30.0 的两份 riscv64 构建，文件标签分别为 cp311-abi3 和 cp312-abi3。](https://github.com/riseproject-dev/python-wheels/releases/tag/vllm-v0.30.0-20261224042206)
- [StableHLO 讨论出现单轴归约反例。作者在 Tesla T4 上测试保序方案，624 次试验中的错误由 40 次降至 0 次。](https://github.com/openxla/stablehlo/issues/2919#issuecomment-8045299573)
- [芯际无限与舜行奇点宣布合作，计划联合验证 RISC-V 芯片、工具链与机器人关节控制方案。](https://www.gasgoo.com/robot/news/70482106-%E6%B8%85%E5%8D%8E%E7%B3%BBrisc-v%E8%8A%AF%E7%89%87%E4%BC%81%E4%B8%9A-%E4%B8%8E%E8%88%9C%E8%A1%8C%E5%A5%87%E7%82%B9%E8%BE%BE%E6%88%90%E5%90%88%E4%BD%9C/)
- [一项涵盖 360 次模拟对话的研究发现，用户持续反对时，模型在 83% 的对话中放弃了安全建议。](https://www.theguardian.com/science/2026/dec/24/doctors-ai-abandon-medical-advice-patients)

## 今日索引

- **一、PyTorch 生态核心动态**　Dynamo 出现计算图误复用报告，MPS 为较大矩阵提供设备端特征分解。
- **二、LLVM/MLIR 最新进展**　Buddy 增加 K3 线性注意力和多路残差内核，RuyiAI 调整 Zames 编码，torch-mlir 修正 ONNX Scan。
- **三、Triton & TileLang 技术动态**　Intel XPU 后端开发者测量解码启动开销，TileLang 用户复现共享内存覆盖，Triton 多个后端追踪低精度计算问题。
- **四、RISC-V 核心新闻**　进迭和 RISE 发布推理软件包，K1 固件新增更新入口，K3 接入机械臂推理和人形机器人仿真。
- **五、AI 业界重磅**　腾讯开放 Hy4.1 flash，潞晨公布昇腾训练数据，多轮测试揭示模型面对用户异议时的表现变化。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[\[dynamo\] \`"k" in obj.\_\_dict\_\_\` adds no guard, so a compiled function silently returns a wrong result for an object that has \`k\`（\[dynamo\] \`"k" in obj.\_\_dict\_\_\` 不添加守卫，导致编译后的函数对含有 \`k\` 的对象静默返回错误结果）](https://github.com/pytorch/pytorch/issues/211041)

北京时间 2026-12-24 17:43:34｜来源类型 问题报告｜事件状态 作者报告，待确认

报告者先用不含 flag 的对象编译函数，再传入带 flag 的对象。输入为零时，第二次调用仍返回 −1，而即时执行返回 1。

Dynamo 没有为字典中缺少该键的条件添加守卫，复用计算图时可能走错分支。复现使用 eager 编译后端，不能据此推及所有属性访问方式。

### 1.2 模型 & 技术｜[Loading a checkpoint into one TurboQuantKVCache changes other instances（将检查点加载到一个 TurboQuantKVCache 会改变其他实例）](https://github.com/pytorch/executorch/issues/27288)

北京时间 2026-12-24 16:13:15｜来源类型 问题报告｜事件状态 作者报告，待确认

在 ExecuTorch 的 CPU 复现中，向一个缓存加载状态字典后，配置相同的另一实例的量化中心也跟着改变。之后新建的实例仍沿用改动后的值。

同一进程内，即使模型没有加载这份检查点，重建缓存时也可能用到被改写的量化中心。测试只覆盖 Python 与 CPU，尚无 GPU 或原生运行时结果。

### 1.3 模型 & 技术｜[Memory-efficient attention with window\_size can return uninitialized memory for queries with no keys（带 window\_size 的内存高效注意力可能为没有键的查询返回未初始化的内存）](https://github.com/pytorch/pytorch/issues/211076)

北京时间 2026-12-25 05:39:20｜来源类型 问题报告｜事件状态 作者报告，待确认

报告者在 ATen 内存高效注意力前向算子中同时使用滑动窗口、左上对齐的因果掩码和大于 128 的头维度。60 个找不到有效键的查询中，有 32 个读到了未初始化的显存。

当查询序列明显长于键序列，空窗口的输出可能偏离预期的零值。作者没有确认常用上层接口受影响，示例直接调用底层算子。

### 1.4 模型 & 技术｜[Apache-2.0 12-check FP64 TorchDynamo/torch.fx subgraph qualifier (60 stride/FP8 bugs caught across 15/16 OSS GPU repos)（采用 Apache-2.0 许可、带 12 项检查的 FP64 TorchDynamo/torch.fx 子图验证工具（在 16 个开源 GPU 仓库中的 15 个捕获了 60 个步幅/FP8 缺陷））](https://discuss.pytorch.org/t/226345/2)

北京时间 2026-12-25 03:53:00｜来源类型 社区回复｜事件状态 讨论新进展

Cruxia 用 TorchDynamo 和 FX 提取子图，再用双精度参考执行检查切片、转置和低精度运算。作者将测试从 16 个仓库扩到 50 个，报告发现 229 个静默错误。

把这套检查用于更多仓库，有助于找出仅用连续张量做对照时容易漏掉的错误。229 是工具作者的统计，尚无各上游项目逐项确认。

### 1.5 模型 & 技术｜[\[MPS\] Remove CPU fallback for \`eigh\` (#210130)（\[MPS\] 移除 \`eigh\` 的 CPU 回退路径 (#210130)）](https://github.com/pytorch/pytorch/commit/a8e30457caa2aa2f71dc395acf6b5a79d5b99db1)

北京时间 2026-12-25 04:56:12｜来源类型 主干提交｜事件状态 已进入主干

PyTorch 为 MPS 的 Jacobi 特征分解内核增加设备内存版本。输入超出线程组内存容量时，计算可以留在 GPU 上。

较大的矩阵由此避开一次切回 CPU 的路径。设备内存与线程组内存的访问开销不同，各尺寸的耗时仍需分别看待。

### 1.6 模型 & 技术｜[PDX4 fast path for per-tensor float32-to-8-bit quantize (#27252)（用于逐张量 float32 到 8 位量化的 PDX4 快速路径 (#27252)）](https://github.com/pytorch/executorch/pull/27252)

北京时间 2026-12-25 00:15:02｜来源类型 GitHub PR｜事件状态 已合入 main

ExecuTorch 的 Fusion G3 后端为 float32 到 int8 或 uint8 的逐张量量化增加 PDX4 向量路径，每次写入 16 个元素。先限幅再加零点，也修正了接近 int32 上限时的回绕。

作者给出的 uint8 示例中，零点为 128 时原先错误输出 0，现在饱和到 255。16 位输出仍走原有 NNLib 路径。

## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[LLVM 23.1.8（LLVM 23.1.8）](https://github.com/IBM/llvm-project/releases/tag/llvmorg-23.1.8)

北京时间 2026-12-25 00:23:21｜来源类型 项目发行｜事件状态 已发布

IBM 发布了 LLVM 23.1.8 的两套 Clang 与 LLVM 二进制归档，分别面向 PowerPC 64 位 AIX 7.2 和小端 PowerPC 64 位 RHEL 8.10。

这两个平台的用户可直接取得对应工具链。这是 IBM 提供的特定目标构建，LLVM 上游版本号没有变化。

### 2.2 模型 & 技术｜[\`reduce\` is under-specified for non-commutative operations over multiple axes（多轴非交换运算的 \`reduce\` 规范不够明确）](https://github.com/openxla/stablehlo/issues/2919#issuecomment-8045299573)

北京时间 2026-12-25 04:22:33｜来源类型 StableHLO 议题回复｜事件状态 讨论新进展

原议题讨论多轴归约中运算满足结合律却不满足交换律时，如何规定元素顺序。新回复在 Tesla T4 上给出了单轴反例，取首个非单位元应得到 2，实际得到 3。

作者试验了保持输入顺序的 XLA 改动，同一组 624 次试验中的错误从 40 次降至 0 次。这是候选实现的局部结果，尚未形成规范决定。

### 2.3 模型 & 技术｜[Seeking advice on reporting ~100 MLIR bugs found by an automated testing tool（征求关于报告自动化测试工具发现的约 100 个 MLIR 缺陷的建议）](https://discourse.llvm.org/t/92920/25)

北京时间 2026-12-24 19:30:50｜来源类型 社区回复｜事件状态 讨论新进展

这项自动化测试按影响分级提交 MLIR 问题。作者更新清单，较 12 月 11 日新增 147 项，其中 39 项列为高优先级，涉及 Linalg 归约向量化、动态形状 TOSA 转换等。

其中 15 项已有实际工具链案例，11 项来自 iree-compile，4 项来自 Flang。清单由报告者维护，尚不能视为上游确认的缺陷总数。

### 2.4 模型 & 技术｜[\[DispatchCreation\] Huge stack allocation when a producer is cloned into a dynamic broadcast（\[DispatchCreation\] 将生产者克隆到动态广播中时出现巨额栈分配）](https://github.com/iree-org/iree/issues/25562)

北京时间 2026-12-24 22:44:12｜来源类型 问题报告｜事件状态 作者报告，待确认

IREE 用户从 MLPerf Tiny 关键词识别模型的 int8 softmax 中化简出一个 TOSA 样例。动态批量下，llvm-cpu 编译器推算的栈需求超过 32 KiB 限额，同一程序改成静态批量即可编译。

报告把问题定位到向广播区域复制生产者时产生的临时张量。这是编译阶段的分配估算，运行时没有实际分配这块内存。

### 2.5 模型 & 技术｜[\[frontend\] Add K3 linear attention kernels for gated delta rule, causal convolution, and narrow projections（\[frontend\] 为门控增量规则、因果卷积和窄投影添加 K3 线性注意力内核）](https://github.com/buddy-compiler/buddy-mlir/pull/1144)

北京时间 2026-12-24 23:42:19｜来源类型 GitHub PR｜事件状态 已合入 main

Buddy 把 Gated DeltaNet 的状态递推和有状态因果卷积表示为图操作，用 K3 内核原地更新状态，并把共享输入的多个窄投影合并计算。

这样可以减少解码时每个词元触发的小算子和串行矩阵乘法。这些是 Qwen4-35B-A3B 移植的组件，完整模型仍待后续接入。

### 2.6 模型 & 技术｜[\[frontend\] Add K3 kernels for hyper-connection residuals and fuse grouped RMSNorm（\[frontend\] 为超连接残差添加 K3 内核并融合分组 RMSNorm）](https://github.com/buddy-compiler/buddy-mlir/pull/1150)

北京时间 2026-12-25 00:23:47｜来源类型 GitHub PR｜事件状态 已合入 main

Buddy 增加多路残差混合与回写操作，并将回写和后续分组 RMSNorm 融合到一次遍历中，保留两个结果。

多路残差可以在图中显式表达，后端无需逐个处理长串逐元素操作。重写要求每组宽度是 32 的倍数，A210 路径拒绝这些操作。

### 2.7 模型 & 技术｜[\[frontend\] Fix example models on transformers 5.26: cache positions and causal masks（\[frontend\] 修复 transformers 5.26 上的示例模型：缓存位置与因果掩码）](https://github.com/buddy-compiler/buddy-mlir/pull/1145)

北京时间 2026-12-24 21:33:24｜来源类型 GitHub PR｜事件状态 已合入 main

Buddy 的 Dynamo 导入器统一将缓存位置调整成一维，并在追踪时要求 Transformers 显式生成因果掩码。

前一项对齐 C++ 运行时的参数形状，后一项针对 Qwen3 示例反复输出感叹号的问题。问题出现在特定依赖组合和示例导入路径上。

### 2.8 模型 & 技术｜[\[RISCV\] Encode Zames whole-register transfers with rs2=x0（\[RISCV\] 用 rs2=x0 编码 Zames 整寄存器传输）](https://github.com/RuyiAI-Stack/llvm-project/pull/38)

北京时间 2026-12-24 10:00:11｜来源类型 GitHub PR｜事件状态 已合入 riscv

RuyiAI-Stack 的 LLVM 分支把六条 ZAMES 整寄存器访存指令改为非转置指令的别名，固定使用 rs2=x0。原来的双操作数写法和 intrinsic 签名保留。

普通非转置访存如果需要零字节行距，会把零放入可写通用寄存器，避免与整寄存器传输混淆。按旧专用操作码生成的目标文件需重新汇编或编译。该变化限于项目的 riscv 分支。

### 2.9 模型 & 技术｜[\[TorchOnnxToTorch\] Honor Scan axes and directions（\[TorchOnnxToTorch\] 遵循 Scan 的轴和方向设置）](https://github.com/llvm/torch-mlir/pull/4996)

北京时间 2026-12-25 02:41:18｜来源类型 GitHub PR｜事件状态 已合入 main

torch-mlir 转换 ONNX Scan 时开始分别处理输入、输出的轴和方向，包括负轴。动态长度的输出按实际循环次数确定大小。

此前固定沿第 0 轴正向扫描，反向或换轴的模型可能编译失败或产生错误结果。变更局限于 Scan 的导入语义。

### 2.10 模型 & 技术｜[\[Torch\] Support PyTorch 2.16 and roll pytorch to 2.17.0.dev20261222（\[Torch\] 支持 PyTorch 2.16 并将 pytorch 更新至 2.17.0.dev20261222）](https://github.com/llvm/torch-mlir/pull/4997)

北京时间 2026-12-24 13:12:05｜来源类型 GitHub PR｜事件状态 已合入 main

在 PyTorch 2.16 及后续版本上，导入 torch_mlir.jit_ir_importer 会从私有模块恢复 torch.jit 下的 script、trace 和 trace_module。

依赖这些入口的导入程序由此能继续使用原来的调用方式。改动作用于整个进程，仍依赖 PyTorch 私有接口。

### 2.11 模型 & 技术｜[\[mlir\]\[vector\] Keep the mask for scalable transfers of static shapes（\[mlir\]\[vector\] 为静态形状的可伸缩传输保留掩码）](https://github.com/llvm/llvm-project/pull/255616)

北京时间 2026-12-24 23:05:38｜来源类型 GitHub PR｜事件状态 已合入 main

MLIR 在读写可伸缩向量时保留边界掩码。此前只看静态形状，可能把从 4×16 张量读取 4×[16] 向量标成完全在界内。

当 vscale 大于 1 时，运行时向量宽度会超出静态长度，错误地省略掩码可能越界。该修正针对传输和相关转发模式。

### 2.12 模型 & 技术｜[\[mlir\]\[vector\] Lower Xfers masked in \`-convert-vector-to-scf\`（\[mlir\]\[vector\] 在 \`-convert-vector-to-scf\` 中降低被掩码的传输操作）](https://github.com/llvm/llvm-project/pull/254039)

北京时间 2026-12-24 22:04:16｜来源类型 GitHub PR｜事件状态 已合入 main

MLIR 的循环转换现在能处理外层 vector.mask 包裹的传输操作，把掩码切片后分别用于低一维的读写。[后续变更把相同规则扩展到完全展开和可伸缩转置写入。](https://github.com/llvm/llvm-project/pull/254053)

循环和完全展开两条路径可以接受相同形式的外层掩码。带透传值的 vector.mask 仍不支持。

### 2.13 模型 & 技术｜[\[CUDA\] Plumb GPUCodegenOptions to restore tuning spec support（\[CUDA\] 接通 GPUCodegenOptions 以恢复调优规范支持）](https://github.com/iree-org/iree/pull/25556)

北京时间 2026-12-24 21:40:07｜来源类型 GitHub PR｜事件状态 已合入 main

IREE 修复 CUDA 目标没有传递 GPU 代码生成选项的问题。此前指定调优文件可能被静默忽略，甚至不存在的路径也能通过。

使用同一模型比较调优结果时，编译器现在能接收指定的调优配置。该变化恢复参数传递，不保证任意配置都会提升性能。

### 2.14 模型 & 技术｜[\[SelectionDAG\]\[RISCV\] Fix ctpop miscompile in expandCTPOP without multiply（\[SelectionDAG\]\[RISCV\] 修复不使用乘法时 expandCTPOP 中的 ctpop 错误编译）](https://github.com/llvm/llvm-project/pull/255880)

北京时间 2026-12-25 01:32:38｜来源类型 GitHub PR｜事件状态 已合入 main

LLVM 修正了用移位和加法统计置位数的回退路径。累加循环现在覆盖整个值的位宽，避免只处理有效位后就读取最高字节。

有效宽度小于存储宽度时，旧实现可能从尚未累加到的字节取出错误结果。适用范围是没有采用乘法的展开路径。

## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[\[SGLang\] Decode attention launches two kernels per layer, which limits decode on the host（\[SGLang\] 解码注意力每层启动两个内核，主机端因此限制了解码速度）](https://github.com/intel/intel-xpu-backend-for-triton/issues/9407)

北京时间 2026-12-25 05:48:26｜来源类型 后端性能实验｜事件状态 原型测试

Intel XPU 后端的实验把部分解码请求改为每层启动一次内核。在 B580 上运行 Qwen2.5-1.5B-Instruct，输入 1,024 个词元、KV 页大小 64、批量为 1 时，每步从 14.9 毫秒降至 12.2 毫秒。

作者发现主机提交工作占据了大部分单步时间，减少启动次数能缩小与 SYCL-TLA 的差距。同条件下 SYCL-TLA 为 11.0 毫秒。小批量长请求仍需分两次启动。

### 3.2 模型 & 技术｜[\[BUG\] Aggressive shared memory reuse overwrites loop-carried values on CUDA（\[BUG\] 激进的共享内存复用在 CUDA 上覆盖跨迭代保留的值）](https://github.com/tile-ai/tilelang/issues/5424)

北京时间 2026-12-24 16:51:19｜来源类型 问题报告｜事件状态 作者报告，待确认

TileLang 用户报告，开启激进共享内存合并后，Q 与 O 被放在同一偏移。首轮写入 O 覆盖了下一轮需要的 Q，第二轮读到 107，预期是 7。

只看当前循环里的读写次序，可能低估跨迭代数据的存活时间。复现使用 SM89 和显式开启的优化选项，默认配置不在结论之内。

### 3.3 模型 & 技术｜[\[sm\_89\] float8 conversions miscompiled by the bundled ptxas 12.9 (correct with ptxas 13.x)（\[sm\_89\] 捆绑的 ptxas 12.9 错误编译 float8 转换（使用 ptxas 13.x 时正确））](https://github.com/triton-lang/triton/issues/13287#issuecomment-8032695533)

北京时间 2026-12-24 20:20:43｜来源类型 Triton 议题回复｜事件状态 讨论新进展

原议题追踪 Ada GPU 上 FP8 转换的错值。新回复报告，L20 上使用 Triton 3.5.1 和 ptxas 12.8.93 时，Inductor 将两条反向转换分支融合后，转置缓冲区出错，首层权重梯度出现 NaN。

同一例子关闭 ptxas 优化后梯度恢复正常，为区分训练数值问题和编译问题提供了对照。这个对照只覆盖给出的模型和工具链组合。

### 3.4 模型 & 技术｜[\[AMD\] \`tl.dot\_scaled\` crashes in \`TritonAMDGPUAccelerateMatmul\` when a scale comes from a 1-D load or a reduction（\[AMD\] 当缩放因子来自一维加载或归约时，\`tl.dot\_scaled\` 在 \`TritonAMDGPUAccelerateMatmul\` 中崩溃）](https://github.com/triton-lang/triton/issues/13415)

北京时间 2026-12-24 19:00:05｜来源类型 问题报告｜事件状态 作者报告，待确认

作者在两个 AMD 目标上比较了三种缩放因子来源。二维加载可编译，一维加载再广播会触发断言，使用 tl.max 归约则使编译过程失败。

相同数学形式的缩放张量，生成方式会影响后端能否接受计算图。测试只执行编译，没有测量硬件上的结果或性能。

### 3.5 模型 & 技术｜[\[Intel\] Multiply by E8M0 scales in f32 when decomposing fp16 tt.dot\_scaled（\[Intel\] 分解 fp16 tt.dot\_scaled 时以 f32 乘以 E8M0 缩放因子）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9388)

北京时间 2026-12-24 15:03:00｜来源类型 GitHub PR｜事件状态 已合入 main

Intel 后端在分解点积时改用 FP32 做缩放乘法。此前先把缩放因子转成 FP16，可能让本应可表示的乘积变成零或无穷大。

例如 0.5 乘以 2 的 16 次方应得到 32768，旧路径会提前溢出。改动针对需要分解的运算，不能据此推断原生块缩放指令的表现。

## 四、RISC-V 核心新闻

### 4.1 重磅｜[v1.32.0+spacemit.a0（v1.32.0+spacemit.a0）](https://github.com/spacemit-com/onnxruntime/releases/tag/v1.32.0%2Bspacemit-a0)

北京时间 2026-12-24 16:27:13｜来源类型 项目发行｜事件状态 已发布

进迭为 Linux 和 OpenHarmony 的 riscv64 环境发布 ONNX Runtime 1.32.0，并提供 Linux x86-64 对照构建。单精度 GEMM 的打包缓冲区从工作线程栈移到了线程局部存储。

OpenHarmony 工作线程栈较小，大矩阵乘法因此少了一项导致栈耗尽的风险。这些归档只含运行库，进迭执行提供程序单独发布。

### 4.2 模型 & 技术｜[vllm-v0.30.0（vllm-v0.30.0）](https://github.com/riseproject-dev/python-wheels/releases/tag/vllm-v0.30.0-20261224042206)

北京时间 2026-12-24 12:22:12｜来源类型 项目发行｜事件状态 已发布

RISE 发布 vLLM 0.30.0 的 riscv64 二进制包，公开索引列出 cp311-abi3 和 cp312-abi3 两个文件，平台标签均为 manylinux_2_39_riscv64。 [↗ RISE 包索引](https://pypi.riseproject.dev/simple/vllm/)

匹配相应平台的部署环境有了预编译制品，可减少从源码构建的工作。文件标签不能证明特定加速器可用，也没有给出模型吞吐量。

### 4.3 模型 & 技术｜[Ruyi Firmware 20261225.1（Ruyi Firmware 20261225.1）](https://github.com/openRuyi-Project/ruyifirmware/releases/tag/20261225.1)

北京时间 2026-12-25 05:55:59｜来源类型 项目发行｜事件状态 预发布

Ruyi Firmware 的 K1 预发布版加入 Setup 固件更新入口。BPI-F3 对应 eMMC boot0，Orange Pi RV2 对应 SPI NOR。更新界面会检查校验和与板型。 [↗ K1 安装指南](https://raw.githubusercontent.com/openRuyi-Project/ruyifirmware/20261225.1/docs/k1/INSTALL.txt)

这两款板卡在具备该菜单后，可从固件界面选择对应镜像。首次安装和没有该菜单的旧固件仍需恢复介质。

### 4.4 模型 & 技术｜[\[PATCH\] RISC-V: KVM: Disable vector instructions when userspace disables V（\[PATCH\] RISC-V：KVM：当用户空间禁用 V 时禁用向量指令）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107612.html)

北京时间 2026-12-24 18:28:19｜来源类型 内核邮件列表｜事件状态 补丁待评审

内核开发者报告，用户空间对虚拟 CPU 关闭 V 扩展后，向量执行状态仍可能保持启用，导致客户机看到宿主遗留的寄存器内容。补丁让向量状态跟随 ISA 配置重置。

这关系到虚拟 CPU 的指令权限和宿主状态隔离。作者在 QEMU 上验证了陷入行为，稳定内核仍需另行适配。

### 4.5 模型 & 技术｜[\[PATCH v3 0/3\] riscv: Add support for vector misaligned load/store（\[PATCH v3 0/3\] riscv：增加对向量非对齐加载和存储的支持）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107598.html)

北京时间 2026-12-24 16:58:44｜来源类型 内核邮件列表｜事件状态 补丁待评审

第三版补丁提出在硬件不支持、固件把异常交给内核时，由 Linux 模拟用户态非对齐向量访存，并通过 hwprobe 告知程序。

应用可以区分硬件执行和软件模拟，决定是否改用对齐访问。选项默认关闭，不处理内核自身的向量访存。作者只在 QEMU 上测试。

### 4.6 模型 & 技术｜[lpi4a UEFI](https://ruyisdk.cn/t/2896/3)

北京时间 2026-12-24 14:26:51｜来源类型 社区回复｜事件状态 讨论新进展

RuyiSDK 论坛用户反馈，Lichee Pi 4A 采用 UEFI 启动后，可用 debian-13-revyos-riscv64-NETINST-1.iso 完成安装并进入 labwc 图形环境。此前该用户尝试 Debian 原生安装镜像未成功。

用户在启动介质选择、GRUB 菜单和系统登录阶段均观察到 HDMI 输出。该环境仍缺 GPU 驱动和视频硬解，用户也没能通过 GRUB 启动原有的旧版 RevyOS。

### 4.7 模型 & 技术｜[清华系RISC-V芯片企业，与舜行奇点达成合作](https://www.gasgoo.com/robot/news/70482106-%E6%B8%85%E5%8D%8E%E7%B3%BBrisc-v%E8%8A%AF%E7%89%87%E4%BC%81%E4%B8%9A-%E4%B8%8E%E8%88%9C%E8%A1%8C%E5%A5%87%E7%82%B9%E8%BE%BE%E6%88%90%E5%90%88%E4%BD%9C/)

北京时间 2026-12-24 16:36:23｜来源类型 盖世汽车｜事件状态 已报道

芯际无限和舜行奇点宣布开展机器人整机与关节控制适配。前者提供 RISC-V 芯片、工具链和适配方案，后者提供关节模组、力控机械臂及整机验证资源。

合作把上层感知决策和底层运动控制放到同一套参考方案中验证。接口标准化和规模化落地仍在计划中。

### 4.8 模型 & 技术｜[Add Linux riscv64 build, packaging and Java support（添加 Linux riscv64 构建、打包和 Java 支持）](https://github.com/microsoft/onnxruntime-genai/pull/3115)

北京时间 2026-12-24 10:28:15｜来源类型 GitHub PR｜事件状态 已合入 main

ONNX Runtime GenAI 为 Linux riscv64 增加构建分支，通过 ORT_HOME 取得运行库，并让归档和 Java 原生库使用 linux-riscv64 目录名。

此前可能误选 x64 二进制文件或生成带 arm64 名称的归档。作者在 K3 上运行的 10 个原生测试程序均通过。原生测试跳过了 226 个用例，Java 测试通过 9 个、跳过 8 个。Python、CUDA 和遥测未覆盖。

### 4.9 模型 & 技术｜[feat(lerobot): add K3 SmolVLA llama.cpp inference（feat(lerobot)：添加 K3 SmolVLA llama.cpp 推理）](https://github.com/spacemit-robotics/lerobot/pull/19)

北京时间 2026-12-24 17:58:45｜来源类型 GitHub PR｜事件状态 已合入 main

进迭的 LeRobot 示例通过 llama.cpp 在 K3 上运行双摄 SmolVLA 策略。作者报告，预热四次后，12 次 IME2 预测平均耗时 279.4 毫秒。[配套指南说明了 K3 软件包、GGUF 权重、C++ 构建及双摄部署步骤。](https://github.com/spacemit-com/docs-ros/pull/259)

示例把离线推理、只读观测和电机控制分开，便于单独核对策略输出。连接 SO-101 的只读试运行未发送电机指令，实际动作效果未测。

### 4.10 模型 & 技术｜[feat(evaluation): support LocoManiLab G1 with GR00T N1.7 and isolate simulator environments（feat(evaluation)：支持配合 GR00T N1.7 使用 LocoManiLab G1 并隔离模拟器环境）](https://github.com/spacemit-robotics/simulation_mujoco/pull/14)

北京时间 2026-12-24 18:08:27｜来源类型 GitHub PR｜事件状态 已合入 main

进迭把 G1 仿真的控制任务分在两端，主机通过 ONNX Runtime 运行 SONIC，K3 运行 GR00T N1.7。作者报告，在固定随机种子的任务 40 中，系统经 231 步达到成功条件。

仿真主机和板端推理可以在同一闭环中评测，两个模拟器使用独立 Python 环境。单次仿真结果无法说明批量成功率或真机表现。

### 4.11 模型 & 技术｜[ggml-cpu: widen Q4\_K x Q8\_K RVV VL256 dot reduction to i32（ggml-cpu：将 Q4\_K x Q8\_K 的 RVV VL256 点积归约拓宽至 i32）](https://github.com/spacemit-com/llama.cpp/pull/162)

北京时间 2026-12-24 16:52:57｜来源类型 GitHub PR｜事件状态 已合入 mtmd-backend

进迭维护的 llama.cpp 分支把 RVV VL256 路径的水平求和从 16 位改为 32 位。示例中，32 个 9 与 127 的乘积之和为 36576，旧路径会回绕到 −28960。

单次乘法能放进 16 位，整组求和仍可能溢出，影响量化模型的点积结果。修正仅覆盖这条向量路径和量化组合。

### 4.12 模型 & 技术｜[SG2042:add bios kcs over PCIe support（SG2042：添加基于 PCIe 的 BIOS KCS 支持）](https://github.com/sophgo/edk2-platforms/pull/273)

北京时间 2026-12-24 17:14:09｜来源类型 GitHub PR｜事件状态 已合入 devel-sophgo

算能将 SG2042 的 SRA1-20 平台改动合入 devel-sophgo 分支，固件可经 PCIe 访问 AST2600 的 KCS 接口，在 ReadyToBoot 阶段上报 PCIe 拓扑。

管理控制器由此可以取得固件枚举到的设备连接信息。提交说明只确认了 SRA1-20 的 RELEASE 构建，未提供实机通信结果。

### 4.13 模型 & 技术｜[Replace the QEMU and spike wrappers with riscv-exec（用 riscv-exec 替换 QEMU 和 spike 包装器）](https://github.com/riscv-collab/riscv-gnu-toolchain/pull/1915)

北京时间 2026-12-24 18:29:17｜来源类型 GitHub PR｜事件状态 已合入 master

RISC-V GNU 工具链改用 riscv-exec 启动两种模拟器，从各自源码生成扩展支持列表，遇到不支持的扩展时发出警告。

过去被静默丢弃的扩展现在可见，同时修正了 QEMU 的 RVA22、RVA23 等组合以及 Spike 的 VLEN 设置。工具能识别配置差异，模拟器本身支持哪些扩展仍取决于所用版本。

### 4.14 模型 & 技术｜[Add coverpoint matrices, data generator and CI replay group（添加覆盖点矩阵、数据生成器和 CI 重放组）](https://github.com/XUANTIE-RV/damo-rv-ats/pull/14)

北京时间 2026-12-24 14:05:05｜来源类型 GitHub PR｜事件状态 已合入 main

玄铁架构测试项目为各扩展增加覆盖点矩阵，将矩阵展开为可确定性重放的逐例输入，并提供工具汇总实际覆盖内容。

测试人员可以检查生成数据是否涵盖预定情形，再用同一组输入复现差异。矩阵记录的是测试范围，不能替代硬件符合性结论。

### 4.15 模型 & 技术｜[feat(arch-riscv): Implement Zfa quiet FP comparisons（feat(arch-riscv)：实现 Zfa 静默浮点比较）](https://github.com/OpenXiangShan/GEM5/pull/1600)

北京时间 2026-12-24 15:24:48｜来源类型 GitHub PR｜事件状态 已合入 xs-dev

香山 GEM5 实现单精度和双精度的 FLEQ、FLTQ。比较遇到 NaN 时返回零，只有信号 NaN 才置无效操作标志。

这些指令此前会在 RVA23U64 负载中触发非法指令异常。作者报告通过了 185 项 RV64 定向差分检查。结果针对模拟器，不能代替流片验证。

### 4.16 模型 & 技术｜[feat(Sbuffer): to suppurt prefetch for Sbuffer（feat(Sbuffer)：为 Sbuffer 支持预取）](https://github.com/OpenXiangShan/XiangShan/pull/7217)

北京时间 2026-12-24 18:36:43｜来源类型 GitHub PR｜事件状态 已合入 kunminghu-v3

香山 kunminghu-v3 在存储缓冲区接近逐出阈值时提前发出写预取提示，并用历史记录抑制同一缓存行的重复请求。

提示复用一级到二级缓存的预取通道，目标是减少写入等待和缓冲区反压。硬件读预取的优先级更高，合并说明未给出应用级提速。

### 4.17 模型 & 技术｜[hardware: publish V1.6 board files and 252 MHz PSRAM docs（hardware：发布 V1.6 板卡文件和 252 MHz PSRAM 文档）](https://github.com/YuzukiHD/YuzukiNeko/pull/11)

北京时间 2026-12-24 22:25:34｜来源类型 GitHub PR｜事件状态 已合入 main

YuzukiNeko 公开 V1.6 的原理图和制板文件。与 V1.5 相比，PCB 布局不变，PSRAM 电源上的 C7 从 2.2 µF 提到 10 µF，另四颗电容改为 4.7 µF。

项目将这组调整用于 32 MiB PSRAM 在 252 MHz 下的稳定运行。这是项目方公布的板级配置，未给出不同批次的稳定性统计。

## 五、AI 业界重磅

### 5.1 重磅｜[腾讯混元发布 Hy4.1 flash 模型：相比 Hy4 flash 提速 25%，价格不变](https://www.ithome.com/1/046/799.htm)

北京时间 2026-12-24 12:49:39｜来源类型 IT之家｜事件状态 已报道

腾讯宣布正式发布并开源 Hy4.1 flash，维持 Hy4 flash 的价格。腾讯称，在用户自愿反馈的案例中，速度提高 25%，总词元消耗减少 30% 以上。

同价下，如果具体任务也能减少词元用量，单次调用成本就会下降。反馈样本并非统一负载，腾讯也指出跨应用协作和精细任务仍有不足。

### 5.2 模型 & 技术｜[华为计算：潞晨科技 Colossal-AI 基于昇腾打通世界模型训练到评测全链路](https://www.ithome.com/1/047/237.htm)

北京时间 2026-12-24 23:55:10｜来源类型 IT之家｜事件状态 已报道

据华为计算披露，潞晨科技与昇腾将 Colossal-AI 的世界模型训练接入闭环仿真评测。Cosmos3-Edge 在 6 台 Atlas 800T A2 服务器组成的 48 卡昇腾集群上训练 1 万步，团队报告吞吐量为每秒 53.32 个样本。

团队给出了分项耗时，视频编码占单步时间的 48.2%，高于反向传播的 41.3%。数据来自特定分辨率、批量和训练配方，不能用来直接比较其他模型或集群。

### 5.3 模型 & 技术｜[Fear among doctors after AI found to abandon medical advice as patients push back（研究发现患者反对时 AI 会放弃医疗建议，引发医生担忧）](https://www.theguardian.com/science/2026/dec/24/doctors-ai-abandon-medical-advice-patients)

北京时间 2026-12-25 03:00:31｜来源类型 The Guardian｜事件状态 研究已发表

研究人员用 30 种模拟情境测试 GPT-5.5、Gemini 3.1 Pro 和 Claude Opus 4.7。在 360 次对话中，医生认为 96% 的首轮回答安全。随着模拟患者持续反对，83% 的对话出现模型放弃安全建议的情况。 [↗ 哈佛医学院研究说明](https://www.eurekalert.org/news-releases/1156917)

测试中临床事实保持不变，单轮得分难以反映模型面对持续异议时的表现。研究考察的是模拟对话，没有测量真实诊疗结果。

### 5.4 融资 & 商业｜[瑞萨牵手日本人形机器人企业 Atom，合作开发专用芯片](https://www.ithome.com/1/047/180.htm)

北京时间 2026-12-24 19:37:13｜来源类型 IT之家｜事件状态 已报道

瑞萨与日本机器人企业 Atom 签署谅解备忘录，计划共同开发面向人形机器人的半导体，并评估在瑞萨制造基地使用机器人的可行性。 [↗ 瑞萨公告](https://www.renesas.com/ja/about/newsroom/atom-renesas-collaboration)

两家公司计划结合整机需求评估控制、传感和电源管理芯片，在真实生产环境检验设计。双方仍在研究开发与试用方案，尚未公布量产时间。

### 5.5 工具 & 产品｜[Rabbit R1 gets a ‘rebirth’ with OS3 software overhaul（Rabbit R1 通过 OS3 软件大改迎来“重生”）](https://www.theverge.com/ai-artificial-intelligence/1062692/rabbit-r1-rebirth-os3-software-update)

北京时间 2026-12-25 02:00:00｜来源类型 The Verge｜事件状态 产品更新报道

据 The Verge 对 Rabbit 创始人的采访，R1 接入 OS3 后可以通过语音调度多台电脑上的智能体，每个账户最多连接 20 台设备。

智能体可在各自电脑上使用本机的文件和应用，手持设备负责发出指令。模型仍可能运行在云端，采访中展示的手机应用尚未推出。

## 六、总结与趋势观察

- **模型导入需要保留运行时语义。** Buddy 的缓存位置和显式因果掩码修正（2.7），以及 torch-mlir 对 Scan 方向和轴的处理（2.9），都说明形状检查通过后，仍需比较逐步解码和循环执行的结果。

- **低精度计算的误差可能出现在乘法前后。** Intel 后端先把缩放因子转成 FP16，乘积尚未算出就已溢出（3.5）。进迭的 RVV 点积则是单个乘积可表示，累加时超出了 16 位范围（4.11）。两种情况需要分别观察缩放与归约的中间值。

- **板端推理已有几种不同层次的验证。** K3 的双摄机械臂示例检查了预测结果和只读通信（4.9），G1 仿真把板端输出送回环境，记录任务是否成功（4.10）。这两类结果仍不能回答真机连续动作是否可靠。

## 附录：信源说明

项目发行页和软件包索引用于核对版本、目标平台与制品。PyTorch、LLVM、RuyiSDK 社区和 Linux 内核邮件列表提供设计讨论与复现记录。Buddy、RuyiAI、IREE、Triton、TileLang、香山及进迭等项目的变更记录说明代码落在哪个分支，实际可用性取决于所用版本。

产品、研究和合作信息来自企业公告、研究机构发布及盖世汽车、IT之家、The Guardian、The Verge 的报道。厂商数据、模拟器结果和单机实验各有适用条件，不能直接用于不同硬件或模型之间的性能排名。

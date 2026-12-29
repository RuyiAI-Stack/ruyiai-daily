# Codex 技术情报每日动态（2026-12-29）

调研窗口为北京时间 2026-12-26 05:58:52 至 2026-12-29 11:04:28.007084，左开右闭。  
覆盖方向包括 PyTorch、LLVM/MLIR、Triton & TileLang、RISC-V 和 AI 业界。  
信息口径以项目原文、公开讨论、正式发行和原创报道为准。实测数据沿用发布者的硬件及工作负载条件。

## 今日要闻

- [RuyiAI-Stack 发布 Triton-RISC-V 双架构 wheel，示例为 K3 单查询解码和 FP16 批量矩阵乘法增加可选硬件路径。](https://github.com/RuyiAI-Stack/triton-riscv/releases/tag/release/20261227-7870f2d)
- [腾讯公布 Hypa，Hy4-Hypa 在两项双臂桌面仿真中的平均成功率达到 64.7%，原版 Hy4 为 34.0%。](https://www.ithome.com/1/048/787.htm)
- [上海海思发布面向穿戴设备的双核 RISC-V 芯片 Hi3322V，主核休眠时可由连接核保持无线通信。](https://www.ithome.com/1/047/896.htm)
- [LLVM 的稳定分区提案在大型 Rust 项目中测试增量链接，单行改动后用时 14.5 秒，完整 LTO 对照为 123 秒。](https://discourse.llvm.org/t/93315)
- [RuyiSDK 包管理器 ruyi 发布 1.0.0，提供 riscv64、arm64 和 amd64 单文件程序。](https://github.com/ruyisdk/ruyi/releases/tag/1.0.0)
- [Google DeepMind 开始在 Gemini Carbon 和 Neon 上部署专项防护，限制利用模型削弱常用密码体系。](https://deepmind.google/blog/dedicated-cryptanalysis-safeguards-for-gemini/)

## 今日索引

- **一、PyTorch 生态核心动态**　RuyiAI 将 RVV 1.0 接入 ATen 和 TorchInductor，PyTorch 用户报告了导出后形状约束与梯度异常。
- **二、LLVM/MLIR 最新进展**　Buddy 在 K3 上运行 Qwen4-35B-A3B，新增两条 Linalg 矩阵指令转换路径。
- **三、Triton & TileLang 技术动态**　Triton-RISC-V 发布双架构构建，TileLang 修复 H200 上的卷积取数偏移。
- **四、RISC-V 核心新闻**　海思发布 Hi3322V，ruyi 进入 1.0，香山扩展精确异常处理，K3 验证双相机机器人推理。
- **五、AI 业界重磅**　腾讯公布 Hypa 仿真结果，Google 调整 Gemini 防护，Codex Cloud 支持移动端应用预览。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[torch-v2.11.0+cpu（torch 版本 2.11.0+cpu）](https://github.com/riseproject-dev/python-wheels/releases/tag/torch-v2.11.0%2Bcpu-20261226092457)

北京时间 2026-12-26 17:25:23｜来源类型 riseproject-dev/python-wheels 发行页

RISE 为 riscv64 发布 PyTorch 2.11.0 CPU 构建。[包索引](https://pypi.riseproject.dev/simple/torch/)列出 CPython 3.11 至 3.14 的文件，另有 3.14t ABI 构建。

这些 wheel 让不同 Python 环境可以直接选用相应二进制包。平台标签是 manylinux_2_39_riscv64，旧版 glibc 系统需另查兼容性。

### 1.2 模型 & 技术｜[\[export\] Derived dimensions break run\_decompositions() after save/load（\[export\] 保存和加载后，派生维度导致 run\_decompositions() 失败）](https://github.com/pytorch/pytorch/issues/211370)

北京时间 2026-12-28 17:24:05｜来源类型 问题报告｜事件状态 作者报告

报告者将超分辨率模型的偶数边长约束简化成 ReLU 的单个动态维度 2×n。导出的程序保存再加载后能直接运行，调用 run_decompositions() 却触发符号断言。

故障出现在离线导出与后续编译的交界处，影响将二者分开执行的部署流程。该复现涉及派生维度，不能推及所有动态形状模型。

### 1.3 模型 & 技术｜[CppPrinter emits unparenthesized bitwise ops inside C++ comparisons, causing silent wrong results in Inductor CPU codegen and C++ shape guards（CppPrinter 在 C++ 比较中输出未加括号的按位运算，导致 Inductor CPU 代码生成和 C++ 形状守卫静默产生错误结果）](https://github.com/pytorch/pytorch/issues/211592)

北京时间 2026-12-29 04:15:16｜来源类型 问题报告｜事件状态 作者报告

动态形状示例把 (n & 2) < 1 输出为 `n & 2L < 1L`。C++ 先比较再做按位与，输入长度为 5 时返回 0，预期为 1。

表达式仍能编译，错误可能直接改变分支或输出值。报告给出了 CPU 生成代码，其他后端需分别验证。

### 1.4 模型 & 技术｜[\[Dynamo\] A graph break before register\_hook on a view doubles the gradient after an in-place update（\[Dynamo\] 在视图上注册 register\_hook 之前发生图中断，会使原地更新后的梯度翻倍）](https://github.com/pytorch/pytorch/issues/211359)

北京时间 2026-12-28 15:19:43｜来源类型 问题报告｜事件状态 作者报告

在视图上注册梯度钩子后原地修改基张量，前向值始终为 2。若在注册前插入一次图中断，编译执行的根梯度由 2 变为 4。

即使选择 eager 编译后端也能触发该差异，只检查前向输出会漏掉问题。复现同时依赖视图、钩子和原地更新。

### 1.5 深度洞见｜[Random crops on one A100: when faster decoding barely changed DataLoader throughput（在一张 A100 上随机裁剪时，更快的解码几乎没有改变 DataLoader 吞吐量）](https://discuss.pytorch.org/t/226548)

北京时间 2026-12-28 01:06:58.259000｜来源类型 项目论坛

ZX-Codec 开发者用 8 个工作进程、热缓存和一张 A100 40GB 测试 ConvNeXt-Large。ZXIL 与 Zarr 的 Zstd 配置分别每秒解码 1,215.56 和 353.45 个裁剪样本，端到端吞吐量只有 126.92 和 125.02。

两者都接近每秒 127.96 个样本的计算上限。结果来自同一张大图的 512 次裁剪，不能外推到冷缓存或多机训练。

### 1.6 模型 & 技术｜[\[RISC-V\] Add RVV 1.0 CPU capability, ATen Vectorized\<T\> backend, kernel optimizations, and TorchInductor VecRVV（\[RISC-V\] 添加 RVV 1.0 CPU 能力、ATen Vectorized\<T\> 后端、内核优化和 TorchInductor VecRVV）](https://github.com/RuyiAI-Stack/pytorch/pull/59)

北京时间 2026-12-28 17:44:36｜来源类型 GitHub PR｜事件状态 已合入 riscv

RuyiAI-Stack 用 riscv_hwprobe 区分 RVV 1.0 与旧草案，接入 ATen 向量运算及 Inductor VecRVV。作者在 VLEN=256 的双路 RISC-V 服务器上测得，16 线程下 2048×1024 FP32 RMSNorm 耗时中位数从 4.35 降至 1.09 毫秒。

这条路径把运行时硬件识别与编译器生成的向量代码接在一起。数据取五次运行，比较 rv64gc 与 rv64gcv_zvl256b 两组编译目标。合入范围限于 RuyiAI 分支。

### 1.7 模型 & 技术｜[\[inductor\] Lite mode: decompose user Triton kernel HOPs in subgraphs too (#206677)（\[inductor\] 精简模式也分解子图中的用户 Triton 内核高阶算子（#206677））](https://github.com/pytorch/pytorch/commit/6fa95fa9ddf677015076d60411100b969d102031)

北京时间 2026-12-28 23:05:42｜来源类型 主干提交｜事件状态 已提交

Inductor 在关闭梯度后处理优化时，先遍历控制流子图，再执行提前返回。此前只检查根图，可能遗漏分支里的用户 Triton 内核。

这让 torch.cond 分支、while_loop 循环体及嵌套编译区域也能走内核分解流程。修改针对精简模式，未改变内核本身的硬件要求。

### 1.8 模型 & 技术｜[\[inductor\] Simplify index expressions without sympy's pattern matcher (#211293)（\[inductor\] 不使用 sympy 的模式匹配器简化索引表达式（#211293））](https://github.com/pytorch/pytorch/commit/aa0d1728c2bece29b6aad7c2d8a059efb55ce7a1)

北京时间 2026-12-28 10:09:21｜来源类型 主干提交｜事件状态 已提交

Inductor 改写重排张量的索引项匹配逻辑。作者测得，编译单个训练步所需的指令数在 Swin-B 上减少 8.5%，在 ConvNeXt-B 上减少 3.0%。

窗口切分及视图变换频繁的模型对这类匹配开销更敏感。测量的是编译指令数，无法据此推算训练吞吐量。

### 1.9 模型 & 技术｜[\[ATen\]\[CPU\] Fix Vectorized\<float\>::erf returning 0 for small inputs (bf16/fp16 torch.erf) (#211224)（\[ATen\]\[CPU\] 修复 Vectorized\<float\>::erf 对小输入返回 0 的问题（bf16/fp16 torch.erf）（#211224））](https://github.com/pytorch/pytorch/commit/3cb47440f1afcace3889fe59efd336dd4bb0beee)

北京时间 2026-12-28 03:49:18｜来源类型 主干提交

ATen 在输入绝对值小于 0.1 时切换到泰勒展开，避免原近似式中两个接近 1 的数相减丢失有效位。此前部分可表示的 BF16 小值会得到零。

修改覆盖 AVX2、AVX512 和 NEON 的 float 向量实现，也影响经 float 中转的低精度计算。该提交没有验证其他 CPU 指令集上的同类实现。

### 1.10 模型 & 技术｜[\[MLX\] Add M5 centered INT8 NAX 8da4w pipelines for batched verify (M=12, 24, 32, 48)（\[MLX\] 为批量验证添加 M5 中心化 INT8 NAX 8da4w 流水线（M=12、24、32、48））](https://github.com/pytorch/executorch/pull/27102)

北京时间 2026-12-26 06:32:45｜来源类型 GitHub PR

ExecuTorch 在 MLX 后端为四种批量验证行数加入中心化 INT8 路径，在缩放前还原点积，以保留极小的 FP16 偏移量。

作者报告 M5 Max 上的 13 项测试通过，包括次正规偏移量和抵消样例。结果只覆盖所列行数及特定 Helion 版本。

## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[\[RFC\] Stable module partitioning for incremental distributed ThinLTO（\[RFC\] 增量分布式 ThinLTO 的稳定模块分区）](https://discourse.llvm.org/t/93315)

北京时间 2026-12-27 00:06:58.054000｜来源类型 项目论坛

提案在瘦链接前用一致性哈希固定分组，按内容命名匿名常量，让少量编辑尽可能只使相关分区的缓存失效。LLVM 23、24 原型在一个大型 Rust 构建中将单行修改后的构建时间从 123 秒缩至 14.5 秒。

按分区复用后端结果，有望减少分布式构建需要重跑的任务。对照是完整 LTO，尚不能分离分布式 ThinLTO 和稳定分区各自的收益。

### 2.2 模型 & 技术｜[\[Enhancement\]\[AME\] Lower 1-D floating-point reductions, dot products and more elementwise Linalg ops（\[增强\]\[AME\] 对一维浮点归约、点积和更多逐元素 Linalg 运算进行降级转换）](https://github.com/buddy-compiler/buddy-mlir/issues/1179)

北京时间 2026-12-28 14:31:48｜来源类型 技术提案｜事件状态 提议中

Buddy 的提案希望 ZTT 路径识别一维行切片到标量的最大值、求和和点积，并让更多逐元素表达式进入 AME。当前二维归约匹配器会漏掉这类行切片，一个不支持的 exp 也可能挡住同一区域内的减法。

这样可直接处理前端拆成逐行运算的 softmax，减少为点积物化中间乘积的需要。提案要求在缺少重排、忽略有符号零或近似计算授权时保留回退。作者尚未在新构建上运行示例。

### 2.3 模型 & 技术｜[\[RFC\] Honour the soft float-abi module flag on x86-64 and AArch64（\[RFC\] 在 x86-64 和 AArch64 上遵循 soft float-abi 模块标志）](https://discourse.llvm.org/t/93335)

北京时间 2026-12-29 02:07:05.940000｜来源类型 项目论坛｜事件状态 征求意见

提案让 x86-64 和 AArch64 ELF 模块通过 float-abi=soft 统一调用约定。即使某个函数内部启用 SIMD，浮点和向量参数与返回值也使用通用寄存器。

内核可以将向量运算限制在显式保存和恢复状态的代码段，避免调用边界随单个函数的特性变化。未设置该标志时沿用现有行为，前端和后端仍需协调。

### 2.4 模型 & 技术｜[\[RFC\] Add llvm.logb and llvm.experimental.constrained.logb intrinsics（\[RFC\] 添加 llvm.logb 和 llvm.experimental.constrained.logb 内建函数）](https://discourse.llvm.org/t/93325)

北京时间 2026-12-28 05:33:45.173000｜来源类型 项目论坛

提案为提取以 2 为底的浮点指数定义普通和受约束两种 IR 操作，向量逐元素计算。受约束形式接收异常行为参数，无需指定舍入模式。

这可以让 log1p 等算法直接表示指数提取，交由后端选择向量指令。零、次正规数和可观察异常都有专门语义，具体目标上的向量化效果待验证。

### 2.5 模型 & 技术｜[\[TorchToStablehlo\] avg\_pool2d/3d misreads asymmetric \[begin..., end...\] padding from the ONNX importer（\[TorchToStablehlo\] avg\_pool2d/3d 误读来自 ONNX 导入器的非对称 \[begin..., end...\] 填充）](https://github.com/llvm/torch-mlir/issues/5004)

北京时间 2026-12-29 03:27:02｜来源类型 问题报告｜事件状态 作者报告

报告指出，ONNX 导入器保留各维的前后填充，而转换代码把前半段同时用于两端。二维样例中，StableHLO 的 reduce_window 推导出 3×5，声明的空间尺寸为 4×4。

这会在验证阶段阻断带非对称平均池化的模型转换。报告展示了二维复现，三维分支的判断来自代码检查。

### 2.6 模型 & 技术｜[Wrong and nondeterministic results when a fill writes into a tensor that is also returned（fill 写入同时作为返回值的张量时产生错误且不确定的结果）](https://github.com/iree-org/iree/issues/25567)

北京时间 2026-12-26 12:52:19｜来源类型 问题报告

IREE 的 VMVX 复现中，矩阵乘法需要读取一个也会作为结果返回的张量。填充与写回共用读写绑定，local-sync 下本应为 3 的返回值变成了 384。

切换到 local-task 后，同一份 VMFB 多次执行还出现了不同输出。目前只有报告者提供的测试用例，不能断定其他执行后端同样受影响。

### 2.7 模型 & 技术｜[\[fuzzer-found\]\[InstCombine\] 64-bit addition in a loop is done in 32 bits, miscompile with -O1+（\[模糊测试发现\]\[InstCombine\] 循环中的 64 位加法以 32 位执行，使用 -O1 及以上优化时误编译）](https://github.com/llvm/llvm-project/issues/256341)

北京时间 2026-12-26 06:01:00｜来源类型 问题报告

报告用无符号最大值加 3 后除以 4 的循环复现。未优化结果为 1073741824，开启优化后得到 0，汇编显示加法在 32 位寄存器中完成。

长度向上取整时丢失高位，会改变后续计算使用的长度。这是针对特定循环的错误报告，具体由哪个优化步骤引起仍待确认。

### 2.8 模型 & 技术｜[\[models\]\[tools\] Qwen4-35B-A3B on the K3 (models/qwen4\_moe, w4g32)（\[模型\]\[工具\] K3 上的 Qwen4-35B-A3B（models/qwen4\_moe，w4g32））](https://github.com/buddy-compiler/buddy-mlir/pull/1162)

北京时间 2026-12-27 01:59:32｜来源类型 GitHub PR

Buddy 把 Qwen4-35B-A3B 文本解码器打包为 buddy-cli 可运行的 .rax。K3 板上使用 8 个 A100 核心，输入 511 个 token、贪心生成 128 个 token，作者报告预填充 77.1 token/s、解码 10.10 token/s。

[配套的 moe_ime 让预填充阶段可用矩阵引擎并行处理路由给专家的多行输入。](https://github.com/buddy-compiler/buddy-mlir/pull/1157)[后续变更扩展分词器和运行器，使交互会话能带系统提示。](https://github.com/buddy-compiler/buddy-mlir/pull/1178)

导入阶段保留 BF16 权重，用占位张量追踪计算图。作者在 192 核主机上测得导入峰值约 47 GiB。与 Transformers 参考结果相比，34 个位置中有 30 个位置的最高分词元一致。该测试只覆盖文本解码器。

### 2.9 模型 & 技术｜[\[midend\]\[AME\] Lower floating-point Linalg operations to AME（\[中端\]\[AME\] 将浮点 Linalg 运算转换到 AME）](https://github.com/buddy-compiler/buddy-mlir/pull/1149)

北京时间 2026-12-28 13:24:28｜来源类型 GitHub PR｜事件状态 已合入 main

Buddy 为 ZTT v0.6 接入 FP16、BF16、FP32 逐元素操作及矩阵乘法。严格矩阵乘法保留乘加的舍入点和 K 维次序。

BF16 逐元素和 FP16 矩阵乘法示例在 AME_gem5 仿真中与 FP32 参考结果一致。FP32 求和要求同时允许重排和忽略有符号零，未匹配的操作仍留给后续流程。

### 2.10 模型 & 技术｜[\[midend\]\[BDLAME\] Lower Linalg contractions to BDLAME（\[中端\]\[BDLAME\] 将 Linalg 缩并转换到 BDLAME）](https://github.com/buddy-compiler/buddy-mlir/pull/1146)

北京时间 2026-12-28 13:16:20｜来源类型 GitHub PR｜事件状态 已合入 main

新的转换流程保留初始输出值，把缓冲化的稠密缩并映射成矩阵乘累加。8 位及 16 位整数输入可用 32 位回绕累加，部分低精度浮点格式使用 FP32 累加。

具名矩阵乘法和等价的通用缩并可复用已有 BDLAME 指令选择。浮点路径需要允许重排，分开的 BF16 乘法和加法还需要允许融合。

### 2.11 模型 & 技术｜[\[TorchOnnxToTorch\] Handle omitted Resize inputs（\[TorchOnnxToTorch\] 处理省略的 Resize 输入）](https://github.com/llvm/torch-mlir/pull/4945)

北京时间 2026-12-28 16:29:51｜来源类型 GitHub PR｜事件状态 已合入 main

torch-mlir 现在判断 sizes 是否实际给出。ONNX 用空名称占据第四个输入槽时，转换改用 scales，避免将 None 当作张量。

导出器保留空槽或直接省略末尾输入，都可以表达相同的缩放操作。同时提供非空 scales 和 sizes 仍会被拒绝，二维输入也不在支持范围内。

### 2.12 模型 & 技术｜[\[mlir\]\[arith\] Fix rounding and sign in f4E2M1FN truncf expansion（\[mlir\]\[arith\] 修复 f4E2M1FN truncf 展开中的舍入和符号）](https://github.com/llvm/llvm-project/pull/255651)

北京时间 2026-12-28 22:19:53｜来源类型 GitHub PR｜事件状态 已合入 main

MLIR 把中点舍入改为就近取偶，并在舍入后补回符号位。此前 1.25 会变成 1.5，−0.375 会变成正的 0.5。

这修正了四位浮点转换中会改变数值方向的错误。修复针对 arith 的展开路径，不能直接推及所有硬件转换指令。

## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[triton-riscv 2026-12-27-7870f2d（triton-riscv 2026-12-27-7870f2d）](https://github.com/RuyiAI-Stack/triton-riscv/releases/tag/release/20261227-7870f2d)

北京时间 2026-12-28 07:09:03｜来源类型 RuyiAI-Stack/triton-riscv 发行页｜事件状态 正式发布

RuyiAI-Stack 发布 7870f2d 构建，提供 riscv64 和 x86_64 两种 cp312-abi3 wheel。riscv64 文件采用 manylinux_2_39 标签。

[单查询注意力把查询分块从 64 行缩至 16 行。符合条件的 FP16 解码可以选用打包 IME，因果或显式缩放调用保留 Triton 路径。](https://github.com/RuyiAI-Stack/triton-riscv/pull/170)[FP16 批量矩阵乘法可根据形状分派到 IME 或 RVV。](https://github.com/RuyiAI-Stack/triton-riscv/pull/167)

本次发行包含 K3 上可选的矩阵引擎和向量计算示例。原生路径需要满足数据类型、形状和对齐要求，默认执行仍走 Triton。

### 3.2 模型 & 技术｜[\[Feature Request\]\[Ascend\] Submit TileLang kernels through the torch\_npu task queue（\[功能请求\]\[Ascend\] 通过 torch\_npu 任务队列提交 TileLang 内核）](https://github.com/tile-ai/tilelang/issues/5484)

北京时间 2026-12-28 16:23:42｜来源类型 技术提案｜事件状态 提议中

提案让 TileLang 与 PyTorch 的同一条 NPU 流共用提交队列，避免查询流时等待生产者，同时保留无队列时直接调用 ACL 的路径。

在 Ascend 950DT 的 LayerNorm 接向量加法实验中，开启队列后直接调用的主机端 P95 为 127.9 微秒。提前查询流时，调用本身降至 23.5 微秒。两组各有 200 个预热后样本。后一个数字不含查询耗时，也未测量提案实现后的端到端收益。

### 3.3 模型 & 技术｜[\[Ascend 910\] First MTE2 GM-\>UB copy in a kernel returns partially stale data (order-dependent, not dtype-dependent)（\[Ascend 910\] 内核中的首次 MTE2 GM-\>UB 复制返回部分过时数据（与顺序有关，与数据类型无关））](https://github.com/tile-ai/tilelang/issues/5402#issuecomment-8137239258)

北京时间 2026-12-28 10:53:55｜来源类型 TileLang 议题回复｜事件状态 讨论新进展

作者修正了原标题的适用范围。初始小例中，首次复制无论 FP32 还是 BF16 都可能读到旧值。但在 FlashKDA G7 双核路径上，128×128 的 FP32 数据块回读失败，同形状 BF16 和 16×128 的 FP32 对照均通过。

主机读回的全局内存与参考值接近，异常集中在向量核回读环节。数据类型与块的字节数同时变化，现有结果未能单独确定根因。

### 3.4 模型 & 技术｜[\[TritonGPU\]\[Blackwell\] dot\_scaled with num\_ctas=2 uses the wrong B-scale values（\[TritonGPU\]\[Blackwell\] num\_ctas=2 时 dot\_scaled 使用错误的 B 缩放值）](https://github.com/triton-lang/triton/issues/13368#issuecomment-8131970220)

北京时间 2026-12-28 06:24:06｜来源类型 Triton 议题回复｜事件状态 讨论新进展

原问题涉及多个 CTA 如何分配 B 矩阵及其缩放值。ZZZHANGYishuo 在 B200 的 MIG 1g 实例上对比后发现，普通 dot 在一个和两个 CTA 下均通过，但 dot_scaled 用两个 CTA 时，两种缩放值加载方式都会触发断言。

新增对照显示，B 本身也沿 K 维拆分，排查范围从缩放张量扩大到整个操作数布局。测试使用开启断言的 7b35e54 构建，回复者尚未试跑候选修复。

### 3.5 模型 & 技术｜[\[CUDA\]\[Bugfix\] Fix Im2Col TMA bounds for padding and dilation（\[CUDA\]\[缺陷修复\] 修复填充和膨胀情况下的 Im2Col TMA 边界）](https://github.com/tile-ai/tilelang/pull/5422)

北京时间 2026-12-28 14:27:43｜来源类型 GitHub PR｜事件状态 已合入 main

TileLang 根据最后一个卷积采样点的位置计算窗口起点上界，修正 TMA 跨输出行读取时的像素错位。

在 H200 上，34×34 无填充和 33×33 膨胀卷积两例原有 49.82% 和 74.77% 的输出与 torch.conv2d 不同，修改后均通过。数字来自指定输入、卷积参数和 CUDA 13.2 环境。

### 3.6 模型 & 技术｜[\[BugFix\]\[CUDA\] Do not fuse remote cluster mbarrier arrive into local arrive\_expect\_tx（\[缺陷修复\]\[CUDA\] 不将远端集群 mbarrier arrive 融合到本地 arrive\_expect\_tx）](https://github.com/tile-ai/tilelang/pull/5363)

北京时间 2026-12-28 13:18:41｜来源类型 GitHub PR｜事件状态 已合入 main

原融合会丢掉远端 CTA 编号，把本地事务计数和发送给对端的到达通知合成一条本地指令。TileLang 现在将这类操作分开处理。

跨线程块协同时，远端屏障可以继续收到本应发给它的通知。修改针对集群屏障，普通本地屏障仍可融合。

### 3.7 模型 & 技术｜[\[BACKEND\] Preserve Intel barrier memory domains by lowering to triton\_gen.barrier with the appropriate memory fence（\[后端\] 使用适当的内存栅栏转换到 triton\_gen.barrier 以保留 Intel 屏障内存域）](https://github.com/intel/intel-xpu-backend-for-triton/pull/8688)

北京时间 2026-12-28 15:10:10｜来源类型 GitHub PR｜事件状态 已合入 main

Intel 后端依照同步操作涉及的内存域，选择无栅栏、局部、全局或两者兼有的栅栏，并用 LLVM 栅栏表达原子操作的发布与获取。

这使编译器能区分执行同步与不同内存范围的可见性要求。集群同步和专用张量内存屏障仍明确报错。

### 3.8 模型 & 技术｜[\[AMD\] Allow TDM copies with block dimensions above 65535（\[AMD\] 允许块维度超过 65535 的 TDM 复制）](https://github.com/triton-lang/triton/pull/13295)

北京时间 2026-12-26 08:17:59｜来源类型 GitHub PR

AMD 路径改按每个 warp 实际编码的分块检查 16 位上限。长度 65536 的块由 4 个 warp 各处理 16384 个元素时可以通过。

这允许较大数据块使用已有的分布式复制路径。同样的块若只由一个 warp 处理，仍会超过编码上限。

### 3.9 模型 & 技术｜[feat(experimental): add SM12x Triton Gated DeltaProduct prefill backend（feat(实验性)：添加 SM12x Triton Gated DeltaProduct 预填充后端）](https://github.com/flashinfer-ai/flashinfer/pull/11030)

北京时间 2026-12-29 09:43:13｜来源类型 GitHub PR｜事件状态 已合入 main

FlashInfer 为打包预填充增加显式选择的 triton_sm12x 路径，支持 BF16 和 FP16 输入，递归及分块中间量采用 FP32。

该实现面向 Nemotron Shortcut，作者在 SM120 上通过 FP64 参考检查。SM121 尚未测试，自动选择逻辑不变，解码和多词元预测仍另行处理。

## 四、RISC-V 核心新闻

### 4.1 重磅｜[华为海思发布智能穿戴 RISC-V 芯片 Hi3322V：自研仿 3D GPU、支持星闪 2.0](https://www.ithome.com/1/047/896.htm)

北京时间 2026-12-26 15:32:54｜来源类型 IT之家

上海海思在开发者大会上发布 Hi3322V。该芯片用 266 MHz 主核处理应用，64 MHz 连接核可在主核深睡时维持无线连接，另集成 Nano NPU 和 2.5D 图形引擎。

LiteOS、OpenHarmony 和星闪 2.0 支持面向手表等低功耗终端。50 GOPS 为厂商给出的 INT8 算力指标，实际续航和应用延迟仍取决于系统设计。

### 4.2 模型 & 技术｜[1.0.0](https://github.com/ruyisdk/ruyi/releases/tag/1.0.0)

北京时间 2026-12-28 01:05:45｜来源类型 ruyisdk/ruyi 发行页

RuyiSDK 的包管理器 ruyi 发布 1.0.0，提供 riscv64、arm64 和 amd64 单文件程序。项目推荐通过 PyPI 安装。

单文件方式适用于临时实验和快速部署，下载后需把文件重命名为 ruyi。从上一测试版到该标签的代码比较仅见版本号调整，现有信息没有显示新的硬件支持。

### 4.3 模型 & 技术｜[Release v2026.12.r15（发行版 v2026.12.r15）](https://github.com/OpenXiangShan/NEMU/releases/tag/v2026.12.r15)

北京时间 2026-12-28 20:42:54｜来源类型 OpenXiangShan/NEMU 发行页｜事件状态 正式发布

香山 NEMU 为 FastREF 增加单文件 zstd 快照，补齐矩阵访问的 MMU 与 MPT 检查，并按 hstatus.SPVP 检查 HLV、HLVX 和 HSV 的访问权限。

差分验证可在恢复执行现场时同时检查扩展访存与虚拟化权限语义。发行附件区分单核、双核和调试配置，使用时需匹配被测处理器。

### 4.4 模型 & 技术｜[Weekly Release 2026-12-28-63268e3（每周发行版 2026-12-28-63268e3）](https://github.com/riscv/sail-riscv/releases/tag/2026-12-28-63268e3)

北京时间 2026-12-28 11:58:06｜来源类型 riscv/sail-riscv 发行页｜事件状态 每周预发行

Sail RISC-V 模型现在只在支持向量时接受 Zvl*b 扩展，补上扩展依赖校验，并修正向量密码 .vs 指令对标量寄存器组的处理。

这些变化会影响哪些 ISA 配置能通过检查，以及形式模型生成的参考结果。这是定期预发行版本，不代表 ISA 新增了批准扩展。

### 4.5 模型 & 技术｜[onnxruntime-v1.30.0（onnxruntime 版本 1.30.0）](https://github.com/riseproject-dev/python-wheels/releases/tag/onnxruntime-v1.30.0-20261226202509)

北京时间 2026-12-27 04:25:26｜来源类型 riseproject-dev/python-wheels 发行页

RISE 发布 ONNX Runtime 1.30.0 的五个 riscv64 wheel。[索引](https://pypi.riseproject.dev/simple/onnxruntime/)覆盖 CPython 3.11、3.12、3.13、3.14 和 3.14t。

符合平台要求的 Python 环境可以直接取得推理运行时二进制包。文件标记为 manylinux_2_39_riscv64，单凭分发文件不能判断特定执行提供程序的可用性。

### 4.6 模型 & 技术｜[\[PATCH 0/5\] Add USB3 Port A PHY support for SpacemiT K3（\[补丁 0/5\] 为 SpacemiT K3 添加 USB3 A 端口 PHY 支持）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107714.html)

北京时间 2026-12-28 22:23:11｜来源类型 Linux RISC-V 邮件列表｜事件状态 补丁提案

系列补丁加入 PHY 驱动和设备树节点，让 K3 Pico-ITX 的 USB-C 数据口以外设模式工作。作者在主机侧识别到高速大容量存储设备，重新绑定 dwc3 后也能重新初始化。

这提供了在主线内核上验证该接口的具体路径。尚未直接测试系统挂起。完整双角色和 SuperSpeed 支持仍依赖后续 FUSB301 驱动。

### 4.7 模型 & 技术｜[\[PATCH 0/5\] riscv: fpu: Reduce FP save and restore overhead（\[补丁 0/5\] riscv：fpu：降低浮点保存与恢复开销）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107690.html)

北京时间 2026-12-28 10:46:28｜来源类型 Linux RISC-V 邮件列表｜事件状态 补丁提案

提案让返回同一 CPU 且仍拥有浮点寄存器的任务复用原状态，同时减少 FS 位写入。4 KiB 随机直读中，每完成一千次读取，从空闲切回 fio 时的恢复次数由约 782 次降至 1 次。

作者在 RV64 上做了六组配对测试，单次读取的任务 CPU 时间中位改善 1.21%，浮点 futex 往返耗时降低 2.02%。调度管道测试的总用时基本不变，恢复次数的降幅不能当作应用加速比。

### 4.8 模型 & 技术｜[\[PATCH 0/7\] media: sophgo: Add SG2000 MIPI CSI-2 and ISP RAW capture support（\[补丁 0/7\] media：sophgo：添加 SG2000 MIPI CSI-2 和 ISP RAW 采集支持）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107677.html)

北京时间 2026-12-28 09:24:55｜来源类型 Linux RISC-V 邮件列表｜事件状态 补丁提案

补丁接通 SG2000 的 MIPI CSI-2 接收器和 ISP 前端，将线性 Bayer RAW10 以打包 RAW12P 格式写入内存。

作者在 Linux 7.4 的 Milk-V Duo S 上用 OV5647 分别验证两条采集路径，覆盖 640×480 至 2592×1944 四种分辨率。两条路径使用同一传感器分别测试，去马赛克离线完成，未覆盖 ISP 后端处理。

### 4.9 模型 & 技术｜[用Spacemit K3和LT-Simulator完成了电子-光子混合推理](https://forum.spacemit.com/t/1837)

北京时间 2026-12-28 11:18:26.487000｜来源类型 项目论坛｜事件状态 社区实验

作者把卷积和激活留在 K3，通过 gRPC 把部分算子送至云端 x86_64 的 LT-Simulator。100 帧实验中，本地 FP32、本地模拟 INT4 和跨端 INT4 的准确率分别为 97%、92% 和 91%。

跨端方案的端到端延迟为 5.5 秒，本地模拟为 316 毫秒。该例中，远端执行和通信开销显著影响整体延迟。实验没有使用本地光子硬件，100 帧也不足以证明两条 INT4 路径精度等价。

### 4.10 模型 & 技术｜[add Buildroot v1.1 release note（添加 Buildroot v1.1 发行说明）](https://github.com/spacemit-com/docs-buildroot/commit/3f14a3e35d865f4afe9a48fd4c0b9c1941ff779f)

北京时间 2026-12-29 11:03:05｜来源类型 进迭时空版本说明｜事件状态 版本说明已发布

进迭时空公布 K3 Buildroot v1.1.1 变更，内核基线升至 6.18.58，OpenSBI 升至 v1.9，提供 k3-br-v1.1.y 内核分支。

perf 新增 K3 与 K3 A100 事件支持，原始事件可标注 CPU 类型，便于区分不同核心的性能数据。版本说明还列出显示电源管理和 USB 烧录修正，各板型仍需对应镜像。

### 4.11 模型 & 技术｜[feat(vla): support GR00T N1.7 LIBERO dual-camera inference（feat(vla)：支持 GR00T N1.7 LIBERO 双相机推理）](https://github.com/spacemit-com/model-zoo-vla/pull/3)

北京时间 2026-12-28 18:57:56｜来源类型 GitHub PR｜事件状态 已合入 main

进迭时空 VLA 后端同时接收场景和腕部图像，返回 16 步、每步 7 通道的动作序列。K3 回放验证在两次策略加载、四次预测中与参考动作逐位一致。

[配套评估使用 6CAN K3 推理，单次 LIBERO Long 仿真经过 33 次策略请求、261 步完成任务。](https://github.com/spacemit-robotics/simulation_mujoco/pull/17)

双相机输入沿用原有 SDK 接口，回放和闭环评估可以分别检验动作一致性与任务完成情况。闭环结果只覆盖一个任务的一个初始状态，无法据此估计任务集成功率。

### 4.12 模型 & 技术｜[feat(ext): support precise memory exceptions for core extension plugins（feat(ext)：支持核心扩展插件的精确内存异常）](https://github.com/OpenXiangShan/XiangShan/pull/7482)

北京时间 2026-12-28 23:46:08｜来源类型 GitHub PR｜事件状态 已合入 kunminghu-v3

香山扩展插件可上报读写访问错误、页错误和客户机页错误，并传递出错虚拟地址、客户机物理地址和 VS 阶段页表信息。

自定义加速器的异常可经既有 ROB 仲裁与访存路径送到控制状态寄存器，便于定位翻译失败的位置。额外端口由 HasExtExec 控制，默认配置保持不变。

### 4.13 模型 & 技术｜[feat(rob): replace deq banked select with lookahead and reduce commitWidth to 4（feat(rob)：以前瞻选择替换出队分组选择并将 commitWidth 降至 4）](https://github.com/OpenXiangShan/XiangShan/pull/7303)

北京时间 2026-12-27 21:54:28｜来源类型 GitHub PR

香山 ROB 改为前瞻读取两倍提交宽度的候选项，把提交宽度从 8 调到 4，加载队列仍保持 8。

提交和回退逻辑减少了对分组选择的依赖，两个队列的宽度也可分别设置。作者称所测 SPEC CPU2006 性能变化很小，其他工作负载及实际时序仍需单独评估。

### 4.14 模型 & 技术｜[\[should rebase & merge\] feat(fpga): add FORK-based on-demand checkpoint capture（\[应采用变基并合并\] feat(fpga)：添加基于 FORK 的按需检查点捕获）](https://github.com/OpenXiangShan/difftest/pull/1093)

北京时间 2026-12-27 17:43:15｜来源类型 GitHub PR

香山 DiffTest 在 fork 模式保留有限数量的已验证写时复制状态和裁剪后的驱动轨迹，等停止运行时才序列化检查点。

这让长时间运行的 FPGA 测试能从接近故障的位置恢复，避免从开机开始重放。作者的 50 MHz 远程转发对照中，FAST 和 SLOW 有效频率分别下降 0.11% 和 0.25%，仍需带相应接口的 FastREF 库。

### 4.15 模型 & 技术｜[SG2042: Do not reserve address space for SR-IOV VFs（SG2042：不为 SR-IOV 虚拟功能预留地址空间）](https://github.com/sophgo/edk2-platforms/commit/2678bf258363398dc4b00560248e8f6909c65832)

北京时间 2026-12-28 10:40:43｜来源类型 主干提交｜事件状态 已提交

SG2042 固件关闭虚拟功能地址预留。按原算法，一张 MLU370 需要 13.5 GiB，而每个根复合体只有 8 GiB 的 64 位地址窗口，同一路径下的 NVMe 设备也可能因此无法被 UEFI 发现。

修改把虚拟功能地址分配交给操作系统，避免在启动阶段耗尽整个窗口。提交列出三种平台的 RELEASE 构建验证，未给出全部板卡的实机枚举结果。

### 4.16 模型 & 技术｜[\[KERNEL\] Vectorize unary and binary pointwise kernels on RVV（\[内核\] 在 RVV 上向量化一元和二元逐元素内核）](https://github.com/spacemit-com/spacemit-ep/pull/34)

北京时间 2026-12-28 19:56:17｜来源类型 GitHub PR｜事件状态 已合入 main

进迭时空为 Erf、Pow 等运算接入 RVV 实现。作者在 K3 上用广播除数遍历 FP16 ModTrunc 的全部有序输入对，报告与独立参考结果一致。

在支持 RVV 的目标上，多项运算不再逐个元素调用数学库。默认量化路径使用 INT8，UINT8 覆盖限于扩展接口，部分边界值仍需标量处理。

### 4.17 模型 & 技术｜[\[OPERATOR\] Select quantized DirectConv by per-group channels（\[算子\] 按每组通道数选择量化 DirectConv）](https://github.com/spacemit-com/spacemit-ep/pull/29)

北京时间 2026-12-27 21:24:57｜来源类型 GitHub PR

进迭时空在权重准备前按每组输入、输出通道数选择 5×5 步长 1 和 7×7 步长 2 的直接卷积。7×7 路径在 IME2 上允许每组至少 4 个输入通道，IME1 仍要求超过 32 个。

[配套内核跨行保留累加器，并限制尾部偏置读取范围。](https://github.com/spacemit-com/spine-kernel/pull/8)

分组形状现在直接参与图执行路径的选择。仍需满足填充和内核可用性等条件，其余普通卷积沿用 Im2col 与 MMT4D。

## 五、AI 业界重磅

### 5.1 重磅｜[腾讯混元发布物理世界智能体 Hypa，让通用 AI 智能体也能操控机器人](https://www.ithome.com/1/048/787.htm)

北京时间 2026-12-28 22:47:01｜来源类型 IT之家｜事件状态 原始报道

腾讯混元公布 Hypa。智能体通过五个接口读取机器人规格、状态和观测，提交动作并判断任务是否结束。它不能直接读取仿真器中物体的精确位置或任务完成标记。

据[腾讯研究团队](https://hy.tencent.com/research/hypa?langVersion=zh)公布的数据，基于 Hy4 训练的 Hy4-Hypa 在 RoboDojo 和 RoboTwin 2.0 C2R 两项双臂桌面仿真中的平均成功率从 34.0% 提高到 64.7%，单任务成本从 1.28 美元降至 0.52 美元。两项基准均为仿真任务，团队仍计划开展真实机器人验证。

### 5.2 模型 & 技术｜[Dedicated cryptanalysis safeguards for Gemini（Gemini 的专项密码分析防护措施）](https://deepmind.google/blog/dedicated-cryptanalysis-safeguards-for-gemini/)

北京时间 2026-12-27 22:50:31.082052｜来源类型 Google DeepMind 官方博客

Google DeepMind 表示，已开始在 Gemini 的 Carbon 和 Neon 模型上部署专项防护，限制利用模型削弱广泛使用的密码体系。

团队还计划在生成式 AI 禁止使用政策中进一步明确这一限制，并尽量保留防御、安全教育等用途。公告描述的是分阶段推出的防护，不能据此认定所有模型和请求场景都已覆盖。

### 5.3 模型 & 技术｜[CUTLASS 4.9.1（CUTLASS 4.9.1）](https://github.com/NVIDIA/cutlass/releases/tag/v4.9.1)

北京时间 2026-12-28 17:32:45｜来源类型 NVIDIA/cutlass 发行页｜事件状态 正式发布

NVIDIA 修复 CuTe DSL 4.9.0 在 Hopper 和 SM100 部分内核中的寄存器溢出回退，并为 SM100、SM103、SM107 的 UMMA 共享内存描述符统一使用 v2 编码。

地址和偏移字段加宽后，面向 sm_100f 或 sm_103f 编译的相关内核能在 SM107 上寻址完整共享内存。发行说明未给出统一的吞吐量提升，收益取决于具体内核及寄存器压力。

### 5.4 深度洞见｜[山东垂域大模型发展观察](https://www3.xinhuanet.com/politics/20261228/60fa16b4d43546b893f475025611f102/c.html)

北京时间 2026-12-28 23:49:32｜来源类型 新华社｜事件状态 原始报道

新华社走访青岛港前港公司后报道，排泊系统结合潮汐、水尺、货种等 132 个要素和 200 多条工艺流程，借助星港大模型协同推演。现场负责人称，以前需大半天编制的排泊表现在几分钟即可生成。

该案例把行业模型接入持续变化的生产调度流程，船期或通关条件变化时可以重新排程。报道给出的是排表耗时，未披露自动生成方案的采纳率或船舶实际等待时间。

### 5.5 工具 & 产品｜[Build and preview iPhone apps from your iPhone（在 iPhone 上构建并预览 iPhone 应用）](https://community.openai.com/t/build-and-preview-iphone-apps-from-your-iphone/1450446)

北京时间 2026-12-29 04:16:05.730000｜来源类型 OpenAI 开发者社区公告｜事件状态 功能已公布

OpenAI 开发者社区工作人员宣布，Codex Cloud 可在桌面或移动端对话旁展示 iPhone 和 iPad 应用的交互式预览，无需在本地配置 Xcode。

开发者可以在手机上描述功能、试用界面并继续修改。公告列出的方案为 ChatGPT Plus、Pro 和 Business，需要选择云环境。

## 六、总结与趋势观察

- **RISC-V 的模型部署开始同时覆盖框架分派和算子选择。** [RuyiAI 的 PyTorch 分支](https://github.com/RuyiAI-Stack/pytorch/pull/59)通过运行时探测选择向量路径，[Triton-RISC-V 示例](https://github.com/RuyiAI-Stack/triton-riscv/releases/tag/release/20261227-7870f2d)还要根据形状和对齐情况决定是否启用矩阵引擎。相同架构上的模型，实际执行路径仍可能不同。

- **模型转换中的细节会改变图的有效性。** [ONNX 平均池化](https://github.com/llvm/torch-mlir/issues/5004)需要区分前后填充，[Resize](https://github.com/llvm/torch-mlir/pull/4945)需要区分空输入与实际尺寸。两例都说明，仅靠参数个数或张量维度无法还原源模型的语义。

- **机器人评估区分动作复现与任务完成。** [K3 上的 GR00T](https://github.com/spacemit-com/model-zoo-vla/pull/3)同时给出了动作回放和一次闭环成功记录，[Hypa](https://www.ithome.com/1/048/787.htm)报告的是仿真基准上的平均成功率。前者可定位部署差异，后者衡量任务表现，两者都不能直接说明实机可靠性。

## 附录：信源说明

框架与编译器信息来自 PyTorch、LLVM、Buddy Compiler、IREE、Triton、TileLang 等项目的发行页、代码变更与技术社区。RISC-V 部分还使用 RISE 包索引、Linux 邮件列表、厂商资料和开发者实验。行业信息来自研究团队、官方产品公告、新华社与 IT之家等。

补丁和提案描述拟议行为，分支合入仅代表对应代码库的状态。软件包标签标明构建目标。仿真、单板实测、作者复现和现场访谈各自适用的范围不同。

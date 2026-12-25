# Codex 技术情报每日动态（2026-12-26）

调研窗口为北京时间 2026-12-25 05:55:59 至 2026-12-26 06:00:29.728346，左开右闭。  
覆盖方向包括 PyTorch、LLVM/MLIR、Triton & TileLang、RISC-V 和 AI 业界。  
信息口径以正式发行、项目原文、技术讨论及原创报道为准。性能数据沿用作者的硬件、输入与测量条件。

## 今日要闻

- [vLLM 0.36.0 支持 Qwen4 MoE 跨三类加速平台部署，并更新低精度 KV 缓存路径。](https://github.com/vllm-project/vllm/releases/tag/v0.36.0)
- [ClangIR 原生 IR 实验公布编译指令数对照，社区讨论 MLIR 转换成本与 OpenACC 支持。](https://discourse.llvm.org/t/93305)
- [Ruyi Firmware 20261225.2 调整 RVA23U64 模拟默认行为，SG2044 升级涉及启动项重置。](https://github.com/openRuyi-Project/ruyifirmware/releases/tag/20261225.2)
- [OpenRouter 上架 Kimi K3.2 Flash，公布上下文长度和输入输出价格。](https://openrouter.ai/moonshotai/kimi-k3.2-flash)

## 今日索引

- **一、PyTorch 生态核心动态**　Inductor 原型测量 QKV 预处理耗时，AOTAutograd 修正共享存储视图的输出偏移。
- **二、LLVM/MLIR 最新进展**　ClangIR 对比两种中间表示，Buddy 增加 K3 门控注意力算子，torch-mlir 修正整数转换。
- **三、Triton & TileLang 技术动态**　TileLang 讨论昇腾行偏置的累加顺序，Triton 修正 AMD 多 CTA 临时区大小。
- **四、RISC-V 核心新闻**　Ruyi 固件调整模拟扩展的报告方式，香山新增核扩展插件，进迭验证行走与操作连续切换。
- **五、AI 业界重磅**　vLLM 发布 0.36.0，OpenRouter 上架 Kimi K3.2 Flash，新京报等公布 11 月办公智能体月活。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[\[Inductor\] Align producer and consumer tensor layouts to reduce conversion overhead (QKV example)（\[Inductor\] 对齐生产者和消费者的张量布局以减少转换开销（QKV 示例））](https://github.com/pytorch/pytorch/issues/211139)

北京时间 2026-12-25 21:15:21｜来源类型 技术提案｜事件状态 本地原型

提案让上游算子尽量直接写出下游需要的布局，同时保留 token 重排语义。在 H200 上，两组三路 BF16 输入的 QKV 预处理前向加反向耗时分别从 0.871、0.873 毫秒降到 0.397、0.402 毫秒。

原型联合处理前向图和反向图，在 48 个张量的检查中与即时执行逐位一致。实验使用本地修改的 PyTorch 2.13.0，计时覆盖预处理子图，未单测布局转换或下游注意力。

### 1.2 模型 & 技术｜[Fused optimizers don't bump version counters on mutated tensors: silent wrong gradients（融合优化器没有递增已修改张量的版本计数器，静默产生错误梯度）](https://github.com/pytorch/pytorch/issues/211156)

北京时间 2026-12-26 02:52:32｜来源类型 问题报告｜事件状态 作者报告，待确认

报告者在前向计算与后续反向传播之间执行优化器更新。CPU 示例中，非融合 AdamW 抛出原地修改异常，融合版的参数版本仍为 0，输入梯度从预期的 2 变成了 0.99。

保留计算图并在两次反向传播之间更新权重的训练流程，可能失去原有的报错保护。复现依赖特定更新顺序，尚不能推及常规单次反向传播。

### 1.3 模型 & 技术｜[\[aot\_autograd\] Graph is reused when overlapping inputs are views of a different-sized base: inductor raises "expected size 8==4"（\[aot\_autograd\] 重叠输入是大小不同的基张量的视图时仍会复用计算图，inductor 抛出 “expected size 8==4”）](https://github.com/pytorch/pytorch/issues/211158)

北京时间 2026-12-26 03:41:48｜来源类型 问题报告｜事件状态 作者报告，待确认

两次调用中的视图尺寸、步幅和偏移相同，但底层张量长度由 4 变为 8。报告者给出的第二次调用中，即时执行返回 4，aot_eager 返回 7，Inductor 触发尺寸断言。

导入器若只比较可见输入的形状，就可能漏掉共享存储的变化。报告针对会修改输入的函数，和下文输出别名重建修正涉及不同条件。

### 1.4 模型 & 技术｜[\[Inductor\]\[TP\] All-gather + matmul fusion ignores the order of the gathered pieces（\[Inductor\]\[TP\] All-gather + matmul 融合忽略了收集到的分块顺序）](https://github.com/pytorch/pytorch/issues/211092)

北京时间 2026-12-25 10:31:44｜来源类型 问题报告｜事件状态 作者报告，待确认

在开启微流水线张量并行后，报告者用模拟进程组展示了反序或重复拼接的分块仍被匹配成按 rank 排列的融合矩阵乘。

一旦拼接顺序改变，融合前后相同的形状可能对应不同的矩阵元素。案例用模拟进程组检查图变换，未给出多卡训练损失数据。

### 1.5 模型 & 技术｜[\[aot\_autograd\] Regenerate output aliases of merged (synthetic-base) inputs from metadata (#198097)（\[aot\_autograd\] 根据元数据重新生成合并输入（合成基张量）的输出别名 (#198097)）](https://github.com/pytorch/pytorch/commit/22b369ee8d3b4df7338a3ca5c0761dcaf5f67c5c)

北京时间 2026-12-26 05:58:52｜来源类型 主干提交｜事件状态 已进入主干

AOTAutograd 对合并后不再直接对应原输入的输出视图，改用视图函数或 as_strided 恢复偏移与形状。作者的 45 个静态形状用例全部与即时执行一致。

这修正了共享存储的切片在原地修改后读到基张量首元素的问题。动态形状测试中仍有 8 例无法编译，跨调用的基张量尺寸保护也在本次变更范围之外。

### 1.6 模型 & 技术｜[\[precompile\] Save a backend's SerializableCallable in a DynamoTracer capture (#209307)（\[precompile\] 在 DynamoTracer 捕获结果中保存后端的 SerializableCallable (#209307)）](https://github.com/pytorch/pytorch/commit/ae3ed2f96d0b17840bcdc0be9809220d4a22e8f8)

北京时间 2026-12-25 07:45:28｜来源类型 主干提交｜事件状态 已进入主干

直接接收 Dynamo 图的后端现在可以返回 SerializableCallable。预编译产物保存其类和序列化字节，加载时交由该类还原。

自定义后端由此可以绕过 AOTAutograd 缓存，仍然保存编译结果。后端需要自行实现可还原的序列化协议，普通 Python 闭包无法自动获得这种能力。

### 1.7 模型 & 技术｜[\[Inductor\] Cache custom autograd.Function graphs in AOTAutogradCache by default (#202869)（\[Inductor\] 默认在 AOTAutogradCache 中缓存自定义 autograd.Function 图 (#202869)）](https://github.com/pytorch/pytorch/commit/9df5059685d0914f748a69f2ae32d45be2023d2a)

北京时间 2026-12-25 15:33:41｜来源类型 主干提交｜事件状态 已进入主干

前向和反向子图、用户 Triton 内核源码及 ctx 常量参与缓存键计算。作者在双进程复现中观察到第二个进程命中缓存，修改内核源码后重新编译。

这能减少重启后对自定义求导图重复跟踪和分区的工作。子图仍要通过安全检查，命中率取决于代码和常量是否稳定。

### 1.8 模型 & 技术｜[\[Inductor\]\[XPU\] Add persistent and non-persistent descriptor bmm templates (#207087)（\[Inductor\]\[XPU\] 添加持久和非持久描述符 bmm 模板 (#207087)）](https://github.com/pytorch/pytorch/commit/eb65273c4630f7f2cfd795be94c4a17c11c64a6e)

北京时间 2026-12-25 20:22:51｜来源类型 主干提交｜事件状态 已进入主干

Xe2 上的 bmm 和 baddbmm 可在自动调优时选择新模板。每批分别建立二维读取描述符，写回使用三维描述符。

批量矩阵乘可以参与二维块访存路径的选择。批次步幅需对齐到 16 字节，逻辑内维需满足 4 字节对齐，不符合条件的形状仍走通用路径。

### 1.9 模型 & 技术｜[\[Inductor\] Offer decompose-K for a dynamic K (#203756)（\[Inductor\] 为动态 K 提供 decompose-K 选项 (#203756)）](https://github.com/pytorch/pytorch/commit/20a1c4c1a4898a9e4854136aaf8defe2285748ca)

北京时间 2026-12-25 12:34:02｜来源类型 主干提交｜事件状态 已进入主干

新选项按动态 K 的提示值筛选能证明整除的 ATen 拆分方案。作者在 B200 上测试 80×72、K 约 160 万的 FP32 权重梯度，耗时从 0.171 毫秒降至 0.093 毫秒。

归约维很长而输出很小的矩阵乘多了一种并行方式。选项默认关闭。作者在较早的带保护条件版本上测得，改变方案的 18 张图几何平均加速仅 1.002 倍。

### 1.10 模型 & 技术｜[MLX: run M5 Max Helion cache attention chains on M5 Ultra, Pro, and M5（MLX：在 M5 Ultra、Pro 和 M5 上运行 M5 Max Helion 缓存注意力链）](https://github.com/pytorch/executorch/pull/27077)

北京时间 2026-12-25 06:50:54｜来源类型 GitHub PR｜事件状态 已合入 main

ExecuTorch 的 MLX 运行时把原来绑定 M5 Max 的 16 条 BF16 和 10 条 Q4 图外 KV 缓存注意力链扩展到 M5 Ultra、M5 Pro 和 M5。

同代设备可以复用已有内核，导出的 .pte 文件无需改变。捕获阶段的 GPU 限制仍在，执行目标增加也不代表各机型具有相同吞吐。

## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[Should ClangIR stay on MLIR? Numbers from a version without it（ClangIR 应该继续基于 MLIR 吗？一个不使用 MLIR 的版本的测试数据）](https://discourse.llvm.org/t/93305)

北京时间 2026-12-26 04:37:21｜来源类型 社区主题｜事件状态 作者公布实验

MaskRay 用小型原生 IR 直接生成 LLVM IR，与基于 MLIR 的 CIR 对照。在 8 个 CTMark 程序的 -O0 -c 编译中，原生 IR 和基于 MLIR 的 CIR 相对传统 CodeGen 多执行的指令分别为 5.6% 和 184%。关闭 CIR 验证器后，后者降到 143%。

讨论的核心是 CPU 编译能否省去中间转换和模块复制，同时保留需要混合方言的卸载路径。实验分支缺少 OpenACC 等功能，指令数也不能直接换算为编译耗时。项目尚未决定迁移。

### 2.2 模型 & 技术｜[\[RISCV\]\[GlobalISel\] Support more scalable vector (RVV) operations（\[RISCV\]\[GlobalISel\] 支持更多可伸缩向量（RVV）操作）](https://github.com/llvm/llvm-project/issues/246831#issuecomment-8055171662)

北京时间 2026-12-25 11:52:43｜来源类型 项目议题回复｜事件状态 讨论新进展

该计划按操作组补齐 IRTranslator 入口、合法化规则和指令选择测试，减少 RVV 回退到 SelectionDAG 的情况。deepakshirkem 在新回复中公布 9,208 个 riscv64 +m,+v 用例的对照。

从 12 月 15 日到 24 日，与 SelectionDAG 一致的案例由 974 增至 1,515，GlobalISel 失败项由 6,678 降至 6,143。这些数字反映编译覆盖情况，无法衡量真机速度或随后合入的变更。

### 2.3 模型 & 技术｜[\[ChloLegalizeToStablehlo\] Lowering chlo.ragged\_dot with zero groups crashes (SIGSEGV) or fails to legalize（\[ChloLegalizeToStablehlo\] 对零分组的 chlo.ragged\_dot 做降级转换时崩溃（SIGSEGV）或无法完成合法化）](https://github.com/openxla/stablehlo/issues/3114)

北京时间 2026-12-26 01:49:09｜来源类型 问题报告｜事件状态 作者报告，待确认

报告者给出两种零分组输入。变长维参与收缩时进程崩溃，非收缩维变长时则留下无法消解的转换。

空分组可能在 CHLO 转 StableHLO 时中断导出，问题可以用最小 MLIR 模块复现。报告中 CPU 直接执行仍能返回空张量或零张量，不能据此判定所有执行路径失效。

### 2.4 模型 & 技术｜[A large number of bugs in the LLVM Loop based optimizations（LLVM 基于循环的优化中存在大量错误）](https://discourse.llvm.org/t/93301)

北京时间 2026-12-26 00:40:41｜来源类型 社区主题｜事件状态 作者报告

santoshn 介绍了基于 Alive2 语义的翻译验证原型 ReLIVE，配合模糊测试等方法，在十天内提交了约百份问题报告，并给出 Compiler Explorer 复现链接。

作者建议重新评估循环变换的验证方法。这是提交者统计的报告规模，尚未去重或逐项确认，原型也仍待公开。

### 2.5 模型 & 技术｜[LLD (COFF) performance optimizations to upstream（拟提交上游的 LLD（COFF）性能优化）](https://discourse.llvm.org/t/93248/11)

北京时间 2026-12-26 00:49:21｜来源类型 社区回复｜事件状态 讨论新进展

原方案希望缩短大程序的链接时间并降低峰值内存。aganea 复查库搜索顺序后，决定从提案中撤下改变顺序的部分。

不同库可能提供同名对象，当前内容相同也无法保证以后仍能互换。回复只调整提案范围，其余优化尚待评审。

### 2.6 模型 & 技术｜[\[LoopIdiom\] Should loop-idiom skip memcpy formation when the trip count has upperbound?（\[LoopIdiom\] 循环次数有上界时，loop-idiom 应该跳过 memcpy 的形成吗？）](https://discourse.llvm.org/t/92963/18)

北京时间 2026-12-25 22:16:18｜来源类型 社区回复｜事件状态 讨论新进展

原议题关心小型有界复制过早变成动态 memcpy 后，栈对象无法提升。kubamracek 建议保留内建操作及长度范围，让 SROA 按上界分析访问范围。

保留范围信息可供后续优化使用，减少提早展开带来的信息损失。上界用于分析，实际复制仍受运行时长度约束。该方案尚在讨论。

### 2.7 模型 & 技术｜[\[frontend\] Add K3 gated attention kernels with KV caching, fused QK normalization and RoPE, and paired projection fusion（\[frontend\] 添加带有 KV 缓存、融合 QK 归一化与 RoPE 以及成对投影融合的 K3 门控注意力内核）](https://github.com/buddy-compiler/buddy-mlir/pull/1151)

北京时间 2026-12-25 14:54:39｜来源类型 GitHub PR｜事件状态 已合入 main

Buddy 增加 cache_attention 和 qk_norm_rope，前者按位置原地写入 KV 缓存，后者处理逐头 RMSNorm、部分旋转位置编码和门控。两个共享输入的线性投影还可选择合并读取。

这些算子让 K3 后端能直接表示 Qwen4 移植所需的门控全注意力。成对融合默认关闭。此项只引入算子和改写，完整模型接入仍是后续工作。

### 2.8 模型 & 技术｜[\[TorchToTosa\] Fix integer overflow and precision bugs in div/argmax/min.dim/fmod（\[TorchToTosa\] 修复 div/argmax/min.dim/fmod 中的整数溢出和精度错误）](https://github.com/llvm/torch-mlir/pull/4960)

北京时间 2026-12-25 18:39:46｜来源类型 GitHub PR｜事件状态 已合入 main

torch-mlir 直接比较符号来处理向下取整除法，避免乘积溢出。argmax 保留整数精度，min.dim 用按位取反避免最小负数取负溢出，i64 的 fmod 也保留原位宽。

大于 2²⁴ 的相邻整数不再因转成 f32 而产生相同的比较值。部分输出需要 TOSA 的 INT64 或 INT16 扩展，StableHLO 的余数测试仍有预期失败。

### 2.9 模型 & 技术｜[\[mlir\]\[vector\] Mask the extra container element in narrow-type transfer\_read emulation（\[mlir\]\[vector\] 在窄类型 transfer\_read 模拟中屏蔽额外的容器元素）](https://github.com/llvm/llvm-project/pull/252991)

北京时间 2026-12-25 09:18:41｜来源类型 GitHub PR｜事件状态 已合入 main

动态起点会让 3 个 i2 元素的读取按最坏情况准备两个字节。新改写根据实际偏移计算所需字节数，并为读取生成掩码。

原访问即使在界内，扩大后的读取也可能指向缓冲区外。显式掩码能在后续移除边界属性时保留约束。此前默认的边界处理已有保护，示例没有证明现有程序都发生了越界。

### 2.10 模型 & 技术｜[\[RISCV\]\[GISel\] Support scalable vector fpext and fptrunc between bf16 and f32（\[RISCV\]\[GISel\] 支持 bf16 与 f32 之间的可伸缩向量 fpext 和 fptrunc）](https://github.com/llvm/llvm-project/pull/256088)

北京时间 2026-12-26 00:34:49｜来源类型 GitHub PR｜事件状态 已合入 main

RISC-V GlobalISel 将这两种向量浮点转换纳入合法化流程，并通过已有模式选择扩宽和收窄指令。

这补上了 BF16 向量数据在计算前后与 FP32 互转的一条后端路径。目标需要具备 Zvfbfmin，不能据此推断已具备完整的 BF16 算术支持。

## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[\[Feature Request\]\[Ascend\] Support using BiasTable for row bias in Cube GEMM（\[功能请求\]\[Ascend\] 在 Cube GEMM 中支持使用 BiasTable 处理行偏置）](https://github.com/tile-ai/tilelang/issues/5436)

北京时间 2026-12-25 21:36:44｜来源类型 功能提案｜事件状态 已提出

提案希望在 Ascend 和 PTO 目标上分配 BiasTable，从 L1 复制行偏置，并让普通和分块缩放 GEMM 直接以偏置初始化累加器。

当前的混合内核先用 Cube 做矩阵乘，再用 Vector 加偏置。调整累加顺序有望减少 FP16、BF16 下与原生 addmm 的数值差异。接口还在讨论，性能及舍入行为需要按目标后端验证。

### 3.2 模型 & 技术｜[\[SGLang\] GDN chunk kernel gives different results between runs on BMG: missing barrier, exposed by #9146（\[SGLang\] GDN 分块内核在 BMG 上多次运行产生不同结果，缺少的屏障由 #9146 暴露）](https://github.com/intel/intel-xpu-backend-for-triton/issues/9409)

北京时间 2026-12-25 16:04:45｜来源类型 问题报告｜事件状态 作者报告，待确认

报告者在 Arc B580 上追踪到相邻分块之间的状态读写跨越多个 warp。在 #9146 对应版本的 76 次对照中，原内核每次都与首轮不同，在循环末尾加入屏障后差异降为零。

调度变化暴露了已有的同步问题，重复执行同一输入就能观察到偏差。对照使用 IGC 2.42.6。消除重复运行差异仍不足以证明所有输出数值都正确。

### 3.3 模型 & 技术｜[\[Intel\] IGC crashes with a floating point exception on the SGLang Mamba2 \`\_chunk\_state\_fwd\` kernel since #9181（\[Intel\] 自 #9181 起，IGC 在编译 SGLang Mamba2 的 \`\_chunk\_state\_fwd\` 内核时因浮点异常崩溃）](https://github.com/intel/intel-xpu-backend-for-triton/issues/9408)

北京时间 2026-12-25 16:04:44｜来源类型 问题报告｜事件状态 作者报告，待确认

报告者在 PVC 和 BMG 上离线编译，发现引入运行时步距检查后的版本在两版 IGC 上各有 12 个组合崩溃，共测试 16 个组合。

关闭该版本选择后，原先失败的组合均能编译，问题范围缩小到带二维块加载的循环路径。结果针对特定内核和参数，编译通过未验证运行结果。

### 3.4 模型 & 技术｜[triton\_fused\_layer\_norm backward raises ZeroDivisionError or returns a wrong dW when M is small relative to the SM count（M 相对 SM 数量较小时，triton\_fused\_layer\_norm 的反向传播抛出 ZeroDivisionError 或返回错误的 dW）](https://github.com/meta-pytorch/tritonbench/issues/1384)

北京时间 2026-12-25 13:56:22｜来源类型 问题报告｜事件状态 作者报告，待确认

在 156 个 SM 的 RTX 6000D 上，M 为 512 时每块行数算成零。另一组测试中，自动调优复用的行增量超过块高，相邻程序重复计入部分行的权重梯度。

按列数缓存调优参数的基准可能随行数变化失去正确性。报告使用 Triton 3.7.1，范围限于 TritonBench 这份实现。

### 3.5 模型 & 技术｜[\[AMD\] Fix scratch allocation and program counts for multi-CTA launches（\[AMD\] 修复多 CTA 启动的临时存储分配和程序计数）](https://github.com/triton-lang/triton/pull/13310)

北京时间 2026-12-26 02:30:49｜来源类型 GitHub PR｜事件状态 已合入 main

HIP 启动器按 num_ctas 放大全局和性能分析临时区，生成 num_programs(0) 的目标代码时也把 X 维工作组数换算为簇数。

两项改动一起修正多维网格的临时区偏移，并处理 ConSan 下可能出现的越界访问。变更针对 AMD 多 CTA 路径，尚无正式版本或吞吐提升结论。

## 四、RISC-V 核心新闻

### 4.1 重磅｜[Ruyi Firmware 20261225.2（Ruyi 固件 20261225.2）](https://github.com/openRuyi-Project/ruyifirmware/releases/tag/20261225.2)

北京时间 2026-12-25 20:52:08｜来源类型 项目发行｜事件状态 已发布

K1 和 SG2044 默认只模拟缺失的 RVA23U64 指令，Linux 设备树继续报告原生 ISA。保留变量存储时沿用已保存的选项。SG2044 的 SPI0 变量分区从 192 KiB 扩到 576 KiB，启动时会先检查能否从备用区恢复中断的写入。

依赖设备树判断扩展的程序可以区分原生能力与固件模拟。如需向 Linux 声明模拟扩展，需单独配置。SG2044 从出厂固件或 192 KiB 分区升级会重置启动项、平台设置等 UEFI 变量。

### 4.2 模型 & 技术｜[v0.2.8（v0.2.8）](https://github.com/spacemit-com/llama.cpp/releases/tag/v0.2.8)

北京时间 2026-12-26 00:32:35｜来源类型 项目发行｜事件状态 已发布

进迭为 llama.cpp 的 spacemit-mtmd 构建发布 riscv64 和 riscv64 OHOS 两个归档，发行页标明构建提交为 8dac0f51。[该版本包含 IME2 的 Q8_0 别名视图与局部切片读写变更，未触及的行和分块保持原样。](https://github.com/spacemit-com/llama.cpp/pull/143)

部署时可按目标系统区分软件包。两个平台在上一版已有制品，发行说明没有提供这次更新的性能对照。

### 4.3 模型 & 技术｜[\[PATCH\] irqchip/riscv-imsic: Add support for split IPI（\[补丁\] irqchip/riscv-imsic：添加对拆分 IPI 的支持）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107656.html)

北京时间 2026-12-25 19:49:32｜来源类型 内核邮件列表｜事件状态 补丁待评审

Yicong Yang 提议给各类处理器间中断分配独立标识符，减少软件维护共享中断状态的同步开销。作者平台上，向 31 个目标发送回调的完成延迟下降 31.21%。

中断标识符充足的服务器可用更多硬件资源换取较低的核间通知成本。提案需通过内核命令行显式开启，默认仍使用 ipi-mux。数据只来自作者平台。

### 4.4 模型 & 技术｜[\[PATCH 0/4\] riscv: lib: Optimize memory and string routines（\[补丁 0/4\] riscv：lib：优化内存和字符串例程）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107647.html)

北京时间 2026-12-25 12:53:05｜来源类型 内核邮件列表｜事件状态 补丁待评审

Yunhui Cui 提交四个补丁，为 memchr 和 RV64 memcmp 增加汇编实现，展开大块 memmove，并以 Zbb 加速字符串扫描。

在作者的 RV64 测试中，memcmp 变更使 1 KiB 键的 BPF 哈希表查询耗时减少约 28%。memmove 和字符串函数的计时来自用户态直接调用汇编，不能套用同一降幅。

### 4.5 模型 & 技术｜[\[PATCH 0/2\] Fix Milk-V Duo S pin power-source voltages（\[补丁 0/2\] 修正 Milk-V Duo S 引脚供电电压）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107659.html)

北京时间 2026-12-26 01:49:39｜来源类型 内核邮件列表｜事件状态 补丁待评审

补丁根据 Duo S v1.1 原理图，将 RISC-V 与 arm64 设备树中的 eMMC、I²C4 设置为 3.3 V，UART4 设为 1.8 V。

作者在 Linux 7.4 上观察到原先无法绑定的控制器注册为 mmc1，另两组引脚的配置读数也已变化。这是特定板卡修订版的实测，补丁仍待评审。

### 4.6 模型 & 技术｜[\[RFC PATCH 0/3\] Add polling temperature monitoring for SpacemiT K3（\[RFC 补丁 0/3\] 为 SpacemiT K3 添加轮询温度监测）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107652.html)

北京时间 2026-12-25 12:58:48｜来源类型 内核邮件列表｜事件状态 讨论新进展

K3 轮询测温提案涉及自动校零和换通道后的等待时间。Jiayu Du 转述厂商答复，换通道后至少要等 100 微秒，v1 计划保留自动校零和 1 至 2 毫秒延时。

厂商反馈关闭校零可能产生 3 至 5 摄氏度误差，这会影响负载测试中的温度判断。回复说明拟采用的设置，仍待新版驱动验证。

### 4.7 模型 & 技术｜[lpi4a UEFI](https://ruyisdk.cn/t/2896/4)

北京时间 2026-12-25 19:06:38｜来源类型 社区回复｜事件状态 讨论新进展

lzzhzh 报告在 LPI4A 上使用 Debian 13 RevyOS 网络安装镜像后，通过更换 PowerVR 固件并使用 Mesa 26 成功启用 GPU。

该案例指出镜像配套的 Mesa 25 与所需图形栈之间存在版本差异。发帖者还报告整体升级到 Debian 14 或 sid 会遇到 GRUB 启动问题。结论限于其个人配置。

### 4.8 模型 & 技术｜[\[Clarification\] - Is implementing exactly 32 PMP entries compliant with the RISC-V Privileged Specification?（\[澄清\] - 恰好实现 32 个 PMP 条目是否符合 RISC-V 特权规范？）](https://github.com/riscv/riscv-isa-manual/issues/3683#issuecomment-8069102759)

北京时间 2026-12-25 22:48:25｜来源类型 规范讨论｜事件状态 讨论新进展

针对只需要 32 个可用物理内存保护条目的设计，aswaterman 答复，合规做法是实现 64 个条目并将第 32 至 63 项硬连为零。

这区分了软件可见的条目数量与能实际配置的条目数量。答复解释现行约束，未引入新的规范版本。

### 4.9 模型 & 技术｜[L2TLB: walker ignores G-stage PBMT NC/IO for guest page tables and gets stale PTEs from the cache hierarchy（L2TLB：页表遍历器忽略客户机页表的 G 阶段 PBMT NC/IO，从缓存层次中取得过期 PTE）](https://github.com/OpenXiangShan/XiangShan/issues/7462)

北京时间 2026-12-26 04:13:29｜来源类型 问题报告｜事件状态 作者报告，待确认

香山昆明湖 v3 的仿真报告显示，客户机更新页表项并执行 sfence.vma 后，页表遍历器在特定非缓存或 I/O 映射下仍可能使用旧翻译。

客户机读回的新页表项与实际访存位置可能不一致，影响虚拟化内存属性的验证。这是提交者提供的仿真对照，尚无实芯片结论。

### 4.10 模型 & 技术｜[MMU: bitmap wakeup racing with L0 cache refill bypasses page isolation（MMU：位图唤醒与 L0 缓存回填竞争导致页面隔离被绕过）](https://github.com/OpenXiangShan/XiangShan/issues/7456)

北京时间 2026-12-25 19:41:36｜来源类型 问题报告｜事件状态 作者报告，待确认

昆明湖 v2 的问题报告给出了单核配置波形，指出页表缓存回填与位图更新重叠时，新表项可能沿用旧页面的检查结果。

该现象涉及页级隔离，验证需要同时覆盖缓存替换和权限检查。作者报告限定在启用位图检查的配置，未确认其他分支或实际芯片受影响。

### 4.11 模型 & 技术｜[ml-dtypes-v0.7.0（ml-dtypes-v0.7.0）](https://github.com/riseproject-dev/python-wheels/releases/tag/ml-dtypes-v0.7.0-20261225074233)

北京时间 2026-12-25 15:42:53｜来源类型 RISE 软件包发行｜事件状态 已发布

RISE 发布 ml-dtypes 0.7.0 的 riscv64 wheel，索引中可见 CPython 3.11 到 3.15 构建，以及 3.14t、3.15t 对应制品。 [↗ RISE 索引](https://pypi.riseproject.dev/simple/ml-dtypes/)

依赖这些数值类型的 Python 项目多了预编译包选择。架构与 Python ABI 仍需匹配，发行记录未验证具体推理框架的算子支持。

### 4.12 模型 & 技术｜[onnxruntime-ep-webgpu-v0.6.0（onnxruntime-ep-webgpu-v0.6.0）](https://github.com/riseproject-dev/python-wheels/releases/tag/onnxruntime-ep-webgpu-v0.6.0-20261224224241)

北京时间 2026-12-25 06:42:45｜来源类型 RISE 软件包发行｜事件状态 已发布

RISE 发布了 onnxruntime-ep-webgpu 0.6.0 的 py3-none-manylinux_2_39_riscv64 软件包。

RISC-V Linux 上集成 ONNX Runtime WebGPU 执行提供程序有了对应的分发制品。包的架构标签不能证明具体板卡的驱动可用或算子能在 GPU 上执行。

### 4.13 模型 & 技术｜[feat(ext): add CoreExtPlugin framework and ExtProxyFu execution channel（feat(ext)：添加 CoreExtPlugin 框架和 ExtProxyFu 执行通道）](https://github.com/OpenXiangShan/XiangShan/pull/7067)

北京时间 2026-12-25 19:29:26｜来源类型 GitHub PR｜事件状态 已合入 kunminghu-v3

昆明湖 v3 增加核扩展插件注册、译码和执行接口，外部加速器可以接入 XSCore 或 XSTile。插件列表为空时不增加额外端口。

独立测试覆盖配置连接、自定义译码、冲刷取消和序列号过滤，外部状态可以与核内实现分开维护。接口已合入，具体加速器仍需单独完成集成和验证。

### 4.14 模型 & 技术｜[\[COMPILER\] Migrate EPC Tile to v2 kernels and fuse Conv1x1/MatMul+Add（\[COMPILER\] 将 EPC Tile 迁移到 v2 内核并融合 Conv1x1/MatMul+Add）](https://github.com/spacemit-com/spacemit-ep/pull/20)

北京时间 2026-12-25 12:25:43｜来源类型 GitHub PR｜事件状态 已合入 main

进迭把 EPC Tile 的算子转换和 EmitC 代码生成迁到 v2 内核接口，同时支持符合布局条件的 1×1 卷积或常量右操作数矩阵乘与 Add 融合。

作者在四线程测试中报告，默认 EP 的 71 个模型几何平均提速 0.60%，EPC Tile 的 58 个模型则下降 0.94%。两组模型集不同，不能直接横向比较，也不能由单个融合案例推出普遍加速。

### 4.15 模型 & 技术｜[feat(virt): package existing workloads as nested KVM guests（feat(virt)：将现有工作负载打包为嵌套 KVM 客户机）](https://github.com/OpenXiangShan/workload-builder/pull/74)

北京时间 2026-12-25 15:36:17｜来源类型 GitHub PR｜事件状态 已合入 main

香山 workload-builder 增加独立打包目标，在外层模拟器内启动宿主，再用 KVM 运行原有负载。串口把客户机终止状态传回外层。

作者用正常退出和返回码 7 两个例子验证了成功与失败能被区分。多虚拟核尚不能保持逐核采样语义，完整 SPEC 和性能开销未验证。

### 4.16 模型 & 技术｜[fix(sim): use RAM-relative addresses with YuQuan MAP3（fix(sim)：在 YuQuan MAP3 下使用相对于 RAM 的地址）](https://github.com/OpenXiangShan/XiangShan/pull/7402)

北京时间 2026-12-25 12:57:28｜来源类型 GitHub PR｜事件状态 已合入 kunminghu-v3

32 GiB 的客户机 RAM 从物理地址 0x80000000 起算，直接转发会使末尾 2 GiB 越出 35 位窗口。仿真接口现在把两条 AXI 地址通道都换算成 RAM 偏移，并在收窄前校验。

这恢复了该配置下高端内存的可寻址范围。变更限于 YuQuan MAP3 仿真地址转换。

### 4.17 模型 & 技术｜[feat(g1): add a continuous LocoManiLab drawer demo with GR00T and SONIC v1.1（feat(g1)：添加结合 GR00T 和 SONIC v1.1 的连续 LocoManiLab 抽屉演示）](https://github.com/spacemit-robotics/humanoid_unitree_g1/pull/56)

北京时间 2026-12-25 14:05:59｜来源类型 GitHub PR｜事件状态 已合入 main

G1 SDK 的仿真场景允许机器人从行走切换至开关抽屉，再回到行走，中间无需重置。作者在变基前用 K3 连接 PC 模拟器，首次断连，重启后完成一次开关循环。

这让移动和操作策略的连续切换可以放在同一场景里检查。场景自行判断完成条件，尚未测量策略成功率或验证真机操作。

### 4.18 模型 & 技术｜[feat(go2): add UWB range fallback and restore person-follow speed limits（feat(go2)：添加 UWB 测距回退并恢复人员跟随速度限制）](https://github.com/spacemit-robotics/unitree-go2/pull/24)

北京时间 2026-12-25 10:51:10｜来源类型 GitHub PR｜事件状态 已合入 main

Go2 跟随模式可选启用 UWB。目标的双目深度失效时改用有效的 UWB 距离，深度恢复后立即切回。跟随模式的前进和偏航上限分别为每秒 1.2 米和每秒 2 弧度。

距离来源与转向判断分开，摄像头继续提供方向，双目避障保持工作。系统仍要求有最新的前方深度信息才能运动，UWB 无法独立接管导航。

### 4.19 模型 & 技术｜[platform: generic: anlogic: Add DR1V90 support（platform：generic：anlogic：添加 DR1V90 支持）](https://github.com/riscv-software-src/opensbi/commit/5146a9be2ade3151f277fa50b1ad214b2f587c25)

北京时间 2026-12-25 13:41:42｜来源类型 主干提交｜事件状态 已进入主干

OpenSBI 为安路 DR1V90 增加通用平台适配，选择 ACLINT 时钟源、限制 PMP 使用量，并配置非缓存 DMA 内存池。

平台初始化还启用缓存并允许 S 模式维护缓存，补齐启动后与设备共享内存的配置。这是固件主干的板级适配，实际镜像仍取决于平台构建。

### 4.20 模型 & 技术｜[Add ae350 Linux demo RTL and documentation（添加 ae350 Linux 演示 RTL 和文档）](https://github.com/sipeed/TangMega-138KPro-example/commit/8b35ca40d80c18b9987bf7619192912bd83650e0)

北京时间 2026-12-25 22:51:03｜来源类型 主干提交｜事件状态 已进入主干

Sipeed 为 Tang MEGA 138K Pro 提交 AE350 Linux 演示硬件设计，连接 1 GiB DDR3、带 DMA 的四位 SD 卡接口和 RGMII 千兆以太网。 [↗ AE350 硬件说明](https://raw.githubusercontent.com/sipeed/TangMega-138KPro-example/8b35ca40d80c18b9987bf7619192912bd83650e0/ae350/readme.md)

开发者可以查看 A25 硬核与板上存储和外设的连接方式。仓库将其标为 FPGA 演示，Linux 内核、OpenSBI 和 SD 卡镜像在配套项目维护。

## 五、AI 业界重磅

### 5.1 重磅｜[v0.36.0（v0.36.0）](https://github.com/vllm-project/vllm/releases/tag/v0.36.0)

北京时间 2026-12-25 18:21:27｜来源类型 项目发行｜事件状态 已发布

vLLM 0.36.0 支持在 NVIDIA、AMD ROCm 和 Intel XPU 上运行 Qwen4 MoE。Hopper SM90 可通过 FlashAttention 4 使用原生 FP8 KV 注意力，Intel XPU 也新增 XPU_ATTN 后端。

同一模型有了更多部署目标。发行说明还列出全注意力层用 NVFP4、滑动窗口层用 FP8 的混合 KV 缓存配置。旧版 gptq_gemm 和 ExllamaLinearKernel 已由 Humming 替代，Rust 前端移除了 gRPC Render 服务。

### 5.2 工具 & 产品｜[MoonshotAI: Kimi K3.2 Flash（MoonshotAI：Kimi K3.2 Flash）](https://openrouter.ai/moonshotai/kimi-k3.2-flash)

北京时间 2026-12-25 21:57:46｜来源类型 平台模型目录｜事件状态 已上架

OpenRouter 上架 Kimi K3.2 Flash，目录标注上下文为 1,048,576 个 token。每百万输入、输出 token 分别定价 0.30 美元和 1.20 美元。 [↗ OpenRouter 模型目录](https://openrouter.ai/api/v1/models)

这次上线增加了第三方 API 入口，模型可接收文本、图像和视频。平台说明视频必须以 Base64 数据发送，不接受视频 URL，也不接受自定义 temperature 和 top_p。

### 5.3 行业 & 人事｜[AI应用月报｜通用AI加速“智能体化”，大厂集体打出“多模型聚合”牌](https://www.bjnews.com.cn/detail/1798203423129836.html)

北京时间 2026-12-25 22:04｜来源类型 新京报联合月报｜事件状态 已发布

新京报 AI 研究院、鲸算π与 Xsignal 联合发布的月报显示，11 月 WorkBuddy 月活为 4054.96 万，环比增长 30.9%。千问办公环比增长 45.1%，月活为 161.85 万。

月报同时记录豆包工作、千问办公向个人用户开放第三方模型选择，办公应用正在为多个模型提供统一入口。两款应用的用户基数相差较大，月活增幅不能直接归因于接入第三方模型。

## 六、总结与趋势观察

- **共享存储给图复用增加了一个检查维度。** 即使切片形状与步幅一致，换成更大的基张量也可能改变图的执行结果（1.3）。重建输出别名时，偏移量还决定了程序实际读到哪个元素（1.5）。这两个问题分别发生在图复用和输出恢复阶段。

- **布局和融合优化的收益取决于计时范围。** Inductor 原型测得的是 QKV 预处理子图的收益（1.1）。进迭在整组模型上测量时，默认 EP 和 EPC Tile 的平均变化方向相反（4.14）。判断端到端效果还需要在同一组负载上比较完整执行时间。

- **固件默认值会影响操作系统看到的硬件。** Ruyi 固件把指令模拟和设备树声明分开（4.1）。Milk-V Duo S 的案例则显示，引脚供电描述会影响控制器能否绑定驱动（4.5）。同一块板的测试结果需要结合固件设置和设备树版本解读。

## 附录：信源说明

PyTorch、LLVM、RuyiSDK、Linux 内核邮件列表和项目议题提供提案、复现及评审记录。Buddy、torch-mlir、Triton、香山、OpenSBI 与进迭等项目的提交和合并记录对应特定分支。仿真结果只描述所测配置。

Ruyi Firmware、RISE、vLLM 和 OpenRouter 的发行页或目录用于核对版本、架构和服务范围。新京报等机构的月活统计采用其报告月份与产品口径。

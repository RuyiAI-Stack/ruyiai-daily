# Codex 技术情报每日动态（2026-12-30）

调研窗口为北京时间 2026-12-29 11:03:05 至 2026-12-30 06:00:33.180110，左开右闭。  
覆盖方向包括 PyTorch、LLVM/MLIR、Triton & TileLang、RISC-V 和 AI 业界。  
信息口径以官方公告、发行说明、项目记录、技术讨论及原创报道为准。时间均换算为北京时间，性能数据沿用原测试条件。

## 今日要闻

- [Google 披露 Gemini 4 Hydrogen 与 Carbon 部分版本的代码在独立测试环境中被复制，相关访问已被阻断。](https://blog.google/innovation-and-ai/technology/safety-security/unauthorized-exfiltration-testing-environment/)
- [ExecuTorch 1.7.0 发布，增加 ESP32 INT8 原型后端和可供多个后端复用的实验性量化前端。](https://github.com/pytorch/executorch/releases/tag/v1.7.0)
- [字节跳动发布 SeedWorld，可用三维布局与运动轨迹构建动态场景，1.0 Preview 向受邀企业开放。](https://www.ithome.com/1/049/429.htm)
- [PyTorch 公布 AMD GPU 上的索引归约测试，部分 Meta 生产模型的训练单步耗时缩短 5% 至 8%。](https://pytorch.org/blog/from-atomic-contention-to-100x-speedups-redesigning-pytorchs-index_select-backward-on-amd-gpus/)
- [ClangIR 讨论出现保留 MLIR 的新实验，按函数回收中间对象使转换阶段堆内存峰值降低约 35% 至 40%。](https://discourse.llvm.org/t/93305/12)

## 今日索引

- **一、PyTorch 生态核心动态**　ExecuTorch 1.7.0 扩展端侧量化支持，Inductor 修复跨流复用缓冲区导致的梯度错误。
- **二、LLVM/MLIR 最新进展**　ClangIR 讨论给出新的内存测量，torch-mlir 和 IREE 暴露出数值转换及内存复用问题。
- **三、Triton & TileLang 技术动态**　TileLang 两项可选化简被报告可能改变结果，TensorRT-LLM 减少混合批次中的 Triton 重编译。
- **四、RISC-V 核心新闻**　进迭时空公开 V100 运维指南，K3 增加离线建图流程，香山引入 pTAGE 预测器。
- **五、AI 业界重磅**　Google 披露测试环境入侵，字节跳动发布 SeedWorld，蔚来分批推送搭载 NWM 3.0 的系统更新。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[v1.7.0（v1.7.0）](https://github.com/pytorch/executorch/releases/tag/v1.7.0)

北京时间 2026-12-30 02:41:24｜来源类型 pytorch/executorch 发行页｜事件状态 正式发布

ExecuTorch 1.7.0 为 ESP32 增加 ESP-NN 原型后端，可用 SIMD 内核运行 INT8 模型。实验性 fused_quant 前端把算子和量化参数放进同一个图节点，后端可以共用量化流程，未覆盖的算子交给可移植内核。

动态形状的内存规划也有变化。发行说明中的 Swin V2 Tiny 动态图像导出案例把计划缓冲区从 45.7 GB 缩至 17 MB。这组数字衡量导出时的缓冲区规划，无法直接推算设备运行时的峰值内存。

### 1.2 模型 & 技术｜[From Atomic Contention to 100x Speedups: Redesigning PyTorch’s index\_select Backward on AMD GPUs（从原子操作争用到 100 倍加速：重新设计 AMD GPU 上 PyTorch 的 index\_select 反向传播）](https://pytorch.org/blog/from-atomic-contention-to-100x-speedups-redesigning-pytorchs-index_select-backward-on-amd-gpus/)

北京时间 2026-12-30 01:55:00｜来源类型 PyTorch 官方博客｜事件状态 基准公开

Meta 和 AMD 贡献者把重复索引排序后分块归约，在 ROCm 的 index_add_ 内完成累加，保留 index_select 的自动微分公式。MI300X 和 MI350X 上，符合条件的调用取得 5.6 至 6.7 倍的几何平均加速。

在部分 Meta 生产模型上，训练单步耗时缩短了 5% 至 8%。测试使用 ROCm 7.0.2。新路径要求至少百万个索引、行宽为 128 或 256 等条件，还要为排序和分块分配临时显存。

### 1.3 模型 & 技术｜[\[Dynamo\] Strict torch.export clones frozen inference weights into the real-value cache（\[Dynamo\] 严格模式下的 torch.export 将冻结的推理权重克隆到真实值缓存）](https://github.com/pytorch/pytorch/issues/211872)

北京时间 2026-12-30 05:08:16｜来源类型 项目问题报告｜事件状态 作者报告

报告者在关闭梯度的 BF16 线性层上跟踪到，严格导出仍会复制只读参数。Glimmer 1.5 单层实验中，借用分离视图后进程峰值为 2.1 GiB，随后执行原版导出升至 13.4 GiB。

从内存映射权重导入大模型时，跟踪阶段也可能耗尽主机内存。两次读数来自同一进程的累计峰值，差值不能直接算作复制量。参数别名和可变状态仍需保护。

### 1.4 模型 & 技术｜[Arm backend: Enable synchronous GPU-to-GPU zero-copy I/O（Arm 后端：启用同步 GPU 到 GPU 零拷贝 I/O）](https://github.com/pytorch/executorch/pull/27375)

北京时间 2026-12-29 18:04:37｜来源类型 pytorch/executorch PR｜事件状态 已合并

ExecuTorch 的 VGF 后端允许应用着色器直接访问后端持有的张量视图。生产着色器、数据图和消费着色器共用 Vulkan 设备与队列，通过一次提交和一个完成栅栏串联。

图的输入输出可留在 GPU 上，省去经 CPU 中转的拷贝。Method::execute() 仍同步返回，不能据此推断跨设备或多队列支持。

### 1.5 模型 & 技术｜[\[Inductor\] Key buffer reuse by the stream and mempool that allocated the buffer (#208763)（\[Inductor\] 按分配缓冲区的流和内存池确定缓冲区复用键（#208763））](https://github.com/pytorch/pytorch/commit/676ce37b43b870616f429fa51961dc1957d452b0)

北京时间 2026-12-29 23:09:53｜来源类型 PyTorch 主干提交｜事件状态 已进入主干

Inductor 现在按实际分配缓冲区的流和内存池匹配复用请求。原故障中，辅助流可能过早覆写默认流仍在读取的数据，导致反向传播的两组梯度悄然出错。

对用自定义流重叠计算的训练程序，内存复用必须保留原分配时的同步边界。改动已进入主干，已安装版本是否包含它取决于构建修订。

### 1.6 模型 & 技术｜[\[export\] Only constrain ranges of plain symbols when deserializing derived dims (#211586)（\[export\] 反序列化派生维度时仅约束普通符号的范围（#211586））](https://github.com/pytorch/pytorch/commit/2e3a5ef44bb6364f38ef4305778ffbdcf08d68e9)

北京时间 2026-12-29 12:20:36｜来源类型 PyTorch 主干提交｜事件状态 已进入主干

针对保存再加载导出模型后 run_decompositions() 触发断言的问题，反序列化现在只给独立符号设置范围，不再把 2×n 或 2×n+1 这样的派生表达式加入同一映射。

这修复了动态边长模型在离线导出与后续分解之间的一个断点。变更限于范围约束的恢复逻辑，其他动态形状限制仍适用。

## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[Should ClangIR stay on MLIR? Numbers from a version without it（ClangIR 应该继续基于 MLIR 吗？来自不使用 MLIR 的版本的数据）](https://discourse.llvm.org/t/93305/12)

北京时间 2026-12-30 03:01:51.428000｜来源类型 LLVM Discourse｜事件状态 讨论新进展

原帖用原生中间表示替换 CIR 中的 MLIR，并直接生成 LLVM IR，以比较编译成本。jpienaar 随后在保留 MLIR 的原型中按函数转换和回收内存，报告转换阶段的堆内存峰值降低约 35% 至 40%。

这项实验表明，即使保留 MLIR 方言体系，也可以通过缩短中间对象的生命周期降低内存占用。本地原型基于 x86-64 Linux 的 Release 构建。数据只覆盖转换阶段，社区尚未决定更换 CIR 的基础架构。

### 2.2 模型 & 技术｜[\[RFC\] Add new IR for total-order floating-point comparison（\[RFC\] 为浮点全序比较添加新的 IR）](https://discourse.llvm.org/t/93223/15)

北京时间 2026-12-29 18:59:15.189000｜来源类型 LLVM Discourse｜事件状态 讨论新进展

提案希望在 IR 中保留 IEEE 754 全序比较，让后端可识别包括 NaN 在内的排序语义，并匹配 AArch64 的 FCMTL。kieranb 新增按绝对值比较的变体、等价整数比较及通用 IR 转换方案。

独立表达绝对值全序有助于避免中端变换打散后端识别所需的模式。专用内建函数仍在讨论中。

### 2.3 模型 & 技术｜[\[RFC\]\[flang\] Per-warning -Werror=\<name\> and -Wno-error=\<name\>（\[RFC\]\[flang\] 按警告分别设置 -Werror=\<name\> 和 -Wno-error=\<name\>）](https://discourse.llvm.org/t/93339)

北京时间 2026-12-29 13:17:49.832000｜来源类型 LLVM Discourse｜事件状态 RFC 提出

Flang 提案允许逐项指定哪些警告会导致编译失败，覆盖预扫描、解析、语义分析和向 MLIR 转换等阶段。现有 -Werror 只能整体启用或关闭。

项目可把关键诊断设为错误，同时在迁移期间容忍指定的其他警告。部分诊断目前缺少可供命令行引用的名称，提案仍需统一前端处理规则。

### 2.4 模型 & 技术｜[\[HAL\] local-task: TLSF pool strands free slabs, memory grows on every call（\[HAL\] local-task：TLSF 池使空闲内存块无法复用，每次调用内存都增长）](https://github.com/iree-org/iree/issues/25586)

北京时间 2026-12-29 22:17:49｜来源类型 项目问题报告｜事件状态 作者报告

报告者用 IREE 3.14.0 在 Linux x86-64 上重复调用同一段 StableHLO 循环。每次执行 16 轮时，local-task 的匿名常驻内存从首次调用的 1,120 MiB 增至第 30 次的 16,830 MiB。

长驻推理进程即使释放了临时张量，内存池仍可能持续申请大块空间。同一报告的 local-sync 对照没有持续增长。测试使用 40 MiB 和 24 MiB 两个临时缓冲区，根因尚待确认。

### 2.5 模型 & 技术｜[\[TorchToLinalg\] \`torch.max\`/\`torch.min\` with a dim return the wrong index when there is a NaN（\[TorchToLinalg\] 存在 NaN 时，指定维度的 torch.max/torch.min 返回错误索引）](https://github.com/llvm/torch-mlir/issues/5008)

北京时间 2026-12-29 15:47:35｜来源类型 项目问题报告｜事件状态 作者报告

报告者把 FX 模型导入 Linalg 后发现，对 [1, 3, NaN] 沿第 0 维求最大值，结果值为 NaN，索引却是 1。PyTorch 即时执行返回索引 2。中间表示对值和索引采用了不同的浮点比较规则。

验证归约算子时只比较数值会漏掉索引差异，后续按索引取数也会受影响。复现针对带维度的归约路径，尚无统一修复结论。

### 2.6 模型 & 技术｜[\[TorchOnnxToTorch\] ReduceL2 of f64 is computed through f32（\[TorchOnnxToTorch\] f64 的 ReduceL2 经由 f32 计算）](https://github.com/llvm/torch-mlir/issues/5010)

北京时间 2026-12-30 02:00:03｜来源类型 项目问题报告｜事件状态 作者报告

报告显示，torch-mlir 导入 ONNX ReduceL2 时先把平方和转为 f32，开方后再转回 f64。参考后端对 [3e20, 4e20] 返回无穷大，对 [3e-30, 4e-30] 返回零。

只检查输入输出类型无法发现中间计算的精度损失。报告指出 ONNX 函数定义也含该转换。改用双精度还需考虑不支持 f64 的后端。

### 2.7 模型 & 技术｜[\[mlir\]\[linalg\] Honor cast in batch\_reduce\_matmul（\[mlir\]\[linalg\] 在 batch\_reduce\_matmul 中遵循 cast 设置）](https://github.com/llvm/llvm-project/pull/250546)

北京时间 2026-12-30 04:41:48｜来源类型 llvm/llvm-project PR｜事件状态 已合并

Linalg 构建批量归约矩阵乘的标量区域时，现在对两个输入都按 cast 属性扩展。原实现一律进行符号扩展。

无符号窄整数的高位为 1 时，修正可防止它被当成负数参与乘加。省略属性时仍按有符号扩展处理。

### 2.8 模型 & 技术｜[\[InputConversion\] Convert hal.tensor encodings when demoting types（\[InputConversion\] 降低类型精度时转换 hal.tensor 编码）](https://github.com/iree-org/iree/pull/25579)

北京时间 2026-12-30 02:38:11｜来源类型 iree-org/iree PR｜事件状态 已合并

IREE 在降低 ONNX 和 Torch 模型的 f64 精度时，同步转换与原张量类型相同的导入和导出编码，避免用 f64 视图解释 f32 存储。

修复使模型边界的缓冲区解释与计算类型一致。原本就与张量类型不同的显式位转换编码会保留。

### 2.9 模型 & 技术｜[\[mlir\]\[vector\] Fix unrolling of scalable vector.load（\[mlir\]\[vector\] 修复可伸缩 vector.load 的展开）](https://github.com/llvm/llvm-project/pull/254664)

北京时间 2026-12-30 04:16:11｜来源类型 llvm/llvm-project PR｜事件状态 已合并

MLIR 展开 vector.load 时保留分块的可伸缩标记，只有唯一的可伸缩维位于末尾且不会被切分时才执行该展开。

这能避免向量变换生成无效 IR，对使用可伸缩向量的后端有直接意义。其他维度组合仍需采用其他转换方式。

## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[\[BUG\] \`tl.Simplify\` with \`transitively\_prove\_inequalities\` folds \`n \> 0\` to true after a possibly zero-trip loop（\[BUG\] 启用 transitively\_prove\_inequalities 的 tl.Simplify 在可能执行零次的循环后将 n \> 0 折叠为真）](https://github.com/tile-ai/tilelang/issues/5502)

北京时间 2026-12-30 04:02:46｜来源类型 项目问题报告｜事件状态 作者报告

在 TileLang 0.1.16 的 A800 复现中，循环次数为零时，开启不等式传递推理后，循环外的判断从预期的 0 变为 1。

即使用户指定的迭代次数为正，三级流水线转换后主循环也可能执行零次，导致尾段错误使用未初始化的共享数据。报告中的默认配置返回正确结果，影响取决于所启用的优化选项。

### 3.2 模型 & 技术｜[\[BUG\] \`tl.Simplify\` with \`convert\_boolean\_to\_and\_of\_ors\` drops comparisons on a second buffer（\[BUG\] 启用 convert\_boolean\_to\_and\_of\_ors 的 tl.Simplify 丢弃对第二个缓冲区的比较）](https://github.com/tile-ai/tilelang/issues/5501)

北京时间 2026-12-30 01:40:20｜来源类型 项目问题报告｜事件状态 作者报告

另一份 A800 复现显示，两个不同缓冲区的类型、形状和存储作用域相同，且使用相同下标时，布尔表达式改写可能只保留第一个缓冲区的非负检查。

图计算内核同时检查边的两个端点时，第二个端点不合法也可能通过。复现指定了 TileLang 0.1.16 的布尔转换选项，不能推广到所有化简流程。

### 3.3 模型 & 技术｜[\[https://nvbugs/7354496\]\[fix\] Avoid Triton recompilation in MiniMax-M3 sparse decode for mixed batches（\[https://nvbugs/7354496\]\[修复\] 避免混合批次下 MiniMax-M3 稀疏解码中的 Triton 重编译）](https://github.com/NVIDIA/TensorRT-LLM/pull/24845)

北京时间 2026-12-29 13:42:12｜来源类型 NVIDIA/TensorRT-LLM PR｜事件状态 已合并

TensorRT-LLM 取消了稀疏解码内核对部分随批次变化参数的对齐特化。此前混合批次的偏移量变化会触发即时编译，让服务停顿约 1.06 秒。

在两台各有 4 张 B300 的节点上，作者用 MiniMax-M3 FP4 做了 8 次冷缓存测试，报告总吞吐量从约 2.18 万增至 2.67 万 token/s，提升 22.1%。输入和输出长度均为 128。热缓存对照仅提高 0.8%，不能把冷启动收益当作稳态加速。

### 3.4 模型 & 技术｜[\[OptimizeLoadMasks\] Do not narrow the mask of a vector broadcast into a tile（\[OptimizeLoadMasks\] 不要收窄广播到分块的向量掩码）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9411)

北京时间 2026-12-29 19:15:10｜来源类型 intel/intel-xpu-backend-for-triton PR｜事件状态 已合并

Intel Triton 后端遇到加载结果将广播到二维分块的情况时，跳过无益的掩码收窄。原路径在 SGLang 的 Mamba2 内核中产生一串带谓词的加载，导致部分 IGC 版本编译崩溃。

这让受影响的状态计算内核避开编译故障。作者在 IGC 2.42.6 和 2.43.9 上复现了问题，2.44.5 发行版可编译原例。

### 3.5 模型 & 技术｜[\[Cache\] Include NVCC environment flags in CUDA cache keys（\[Cache\] 将 NVCC 环境标志纳入 CUDA 缓存键）](https://github.com/tile-ai/tilelang/pull/5443)

北京时间 2026-12-29 13:42:32｜来源类型 tile-ai/tilelang PR｜事件状态 已合并

TileLang 将 NVCC_PREPEND_FLAGS 和 NVCC_APPEND_FLAGS 纳入内核与设备二进制缓存共用的工具链标识。此前更改宏定义后，重新编译仍可能返回按旧值生成的结果。

对依赖环境变量切换配置的构建流程，这可防止加载与请求不符的 CUDA 二进制。现有 NVCC 缓存首次使用时会失效，需要重新编译。

### 3.6 模型 & 技术｜[\[Intel\] Skip the large-GRF rebuild when IGC already picked that GRF mode（\[Intel\] 当 IGC 已选用该 GRF 模式时跳过大 GRF 重编译）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9386)

北京时间 2026-12-29 21:15:52｜来源类型 intel/intel-xpu-backend-for-triton PR｜事件状态 已合并

Intel 后端在首次编译已达到目标寄存器模式时复用首次结果。CRI 模拟器上的层归一化反向内核原型测试中，4×16384、2 个 warp 的配置首次构建耗时 24.5 秒，省去了 22.3 秒的重复编译。

发生寄存器溢出时，编译器可以避免再次生成同一配置。每组只测了一次，改动没有缩短首次构建，也没有给出内核运行加速数据。

## 四、RISC-V 核心新闻

### 4.1 模型 & 技术｜[1.1.0-alpha.20261228](https://github.com/ruyisdk/ruyi/releases/tag/1.1.0-alpha.20261228)

北京时间 2026-12-29 17:20:46｜来源类型 ruyisdk/ruyi 发行页｜事件状态 预发布

RuyiSDK 的 ruyi 预发布版为 POSIX sh 增加 ruyi-activate 支持，增加软件包系统集成项管理，并允许插件捕获子进程输出。发行页提供 riscv64、amd64、arm64 和 macOS arm64 单文件程序。

在仅提供 POSIX sh 的环境中，工具链激活脚本有了对应入口。这是 1.1 系列的 alpha 构建，接口和分发形式仍可能调整。

### 4.2 模型 & 技术｜[Release v2026.12.r16（发布 v2026.12.r16）](https://github.com/OpenXiangShan/NEMU/releases/tag/v2026.12.r16)

北京时间 2026-12-29 19:53:11｜来源类型 OpenXiangShan/NEMU 发行页｜事件状态 正式发布

香山 NEMU 更新 AME 参考模型，在向 AMU 提交所有浮点矩阵乘加操作前校验 mfrm，并把默认同步寄存器数从 16 调整为 8。

共享参考模型会在保留舍入模式下先触发非法指令异常，避免向后端交付无效操作。这里描述的是差分测试参考模型的行为，不能据此判断芯片实现状态。

### 4.3 模型 & 技术｜[esp-emu 1.7.0（esp-emu 1.7.0）](https://github.com/espressif/esp-emulator/releases/tag/v1.7.0)

北京时间 2026-12-29 19:02:16｜来源类型 espressif/esp-emulator 发行页｜事件状态 正式发布

乐鑫模拟器为 ESP32-P4、ESP32-S31 等芯片增加 USB-OTG 主机模式，固件可通过 ESP-IDF USB Host Library 发现虚拟串口或磁盘。

开发者能在模拟环境中运行主机枚举及存储设备示例。等时传输、集线器和不使用 DMA 搬运数据的主机驱动尚未模拟。

### 4.4 模型 & 技术｜[\[RFC PATCH 0/3\] riscv: mm: Use the non-leaf G bit for shared kernel mappings（\[RFC PATCH 0/3\] riscv：mm：对共享内核映射使用非叶页表项的 G 位）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107768.html)

北京时间 2026-12-29 17:32:46｜来源类型 Linux RISC-V 邮件列表｜事件状态 RFC 提出

玄铁工程师提议在启用 MMU 的 RV64 内核中提供可选开关，对共享线性映射和内核镜像中的部分非叶页表项设置全局位，使硬件可跨地址空间标识符复用页表指针。

两阶段地址转换中，少读一次客户机页表，还可能省去一次对应的第二阶段遍历。全局位影响整个下级映射，所以提案限制了可标记的范围，避开 KASAN 影子区。实际收益取决于硬件页表遍历器。

### 4.5 模型 & 技术｜[V100\_docs\_add（添加 V100 文档）](https://github.com/spacemit-com/docs-chip/commit/929611ff1157eaa7bc134f3d051602920e7b4990)

北京时间 2026-12-29 17:10:36｜来源类型 进迭时空官方文档｜事件状态 指南公开

进迭时空公开 V100 服务器的网络装机与固件维护指南。PXE 路径由 DHCP、TFTP 和 HTTP 或 NFS 配合，Capsule v2.0 允许通过 BIOS 从一个升级包选择升级范围和配置处理方式。

系统集成人员可以据此区分网络引导、安装源和固件升级各自的依赖。指南要求使用签名匹配的官方包。文档公开日期不能用来推断硬件上市时间。

### 4.6 模型 & 技术｜[\[PATCH 0/3\] Add polling temperature monitoring for SpacemiT K3（\[PATCH 0/3\] 为 SpacemiT K3 添加轮询温度监测）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107767.html)

北京时间 2026-12-29 17:28:32｜来源类型 Linux RISC-V 邮件列表｜事件状态 讨论新进展

该补丁集通过 thermal 和 hwmon 轮询 SoC、VPU、GPU 及四个 CPU 簇的温度。Iker Pedrosa 在 Pico-ITX 板上复测，七个区域在八核加压时持续升温，撤掉负载后回落。

除了原作者测试的 COM260，另一块板也验证了启动后的首次读数稳定。未烧录校准值的样机仍使用默认校准参数。此次回信提供测试和评审确认，补丁仍待合入。

### 4.7 模型 & 技术｜[lpi4a UEFI（lpi4a UEFI）](https://ruyisdk.cn/t/2896/6)

北京时间 2026-12-29 11:09:21.259000｜来源类型 RuyiSDK 社区｜事件状态 讨论新进展

lzzhzh 在 LPI4A 上测试带 7.3.8 内核的安装镜像，报告借助串口可直接写入内置 MMC，并保留原 RevyOS 6.6.140。HDMI 能显示 GRUB 菜单，但选择旧系统仍启动失败。

能识别旧系统与能成功双启动之间仍有差距。这是单板社区实测。作者提及的偶发 MMC 识别失败尚未稳定复现。

### 4.8 模型 & 技术｜[Wireless-Tag WT32S31-86S – An 86-type Smart Home control panel with ESP32-S31, 3.95-inch touchscreen, PoE, and RS485（Wireless-Tag WT32S31-86S——配备 ESP32-S31、3.95 英寸触摸屏、PoE 和 RS485 的 86 型智能家居控制面板）](https://www.cnx-software.com/2026/12/29/wireless-tag-wt32s31-86s-an-86-type-smart-home-control-panel-with-esp32-s31-3-95-inch-touchscreen-poe-and-rs485/)

北京时间 2026-12-29 12:00:44｜来源类型 CNX Software｜事件状态 报道发布

据 CNX Software 报道，WT32S31-86S 采用 ESP32-S31，包含双核高性能 RISC-V CPU 和单核低功耗 RISC-V CPU，提供 480×480 触摸屏、以太网供电及 RS485 接口。

这套组合可把墙面显示、传感器采集和有线控制放在同一设备上。报道给出了 ESP-IDF 和 LVGL 等开发路径，作者尚未找到这款面板专用的公开示例代码。

### 4.9 模型 & 技术｜[smt-mtmd: add a GGUF importer for building ONNX vision graphs（smt-mtmd：添加用于构建 ONNX 视觉图的 GGUF 导入器）](https://github.com/spacemit-com/llama.cpp/pull/167)

北京时间 2026-12-29 20:30:12｜来源类型 spacemit-com/llama.cpp PR｜事件状态 已合并

进迭时空的 llama.cpp 分支可从 mmproj.gguf 读取视觉编码器和投影层，每个会话在内存中构建一次 ONNX 图，并接受不同图像尺寸。文本推理仍由 llama.cpp 处理。

同一个多模态应用可以保留原有文本路径，单独把视觉部分交给 ONNX 执行。导入器按已知拓扑生成计算图，支持范围受模型结构和权重类型约束。

### 4.10 模型 & 技术｜[ggml-spacemit: transpose full D128 split-KV tiles and read V in place on K3（ggml-spacemit：在 K3 上转置完整的 D128 split-KV 分块并原位读取 V）](https://github.com/spacemit-com/llama.cpp/pull/171)

北京时间 2026-12-29 18:56:09｜来源类型 spacemit-com/llama.cpp PR｜事件状态 已合并

在 K3 Com260 上使用 Qwen3-4B Q4_0、8 个工作线程和相同的 2048 token 缓存状态时，作者测得同步解码延迟中位数由每 token 134.93 毫秒降至 125.15 毫秒。

对键和值维度均为 128 的完整分块，直接读取 V 减少了写入临时空间的数据量。工作区预留大小未变，64 token 预填充的差异处于测量波动范围。

### 4.11 模型 & 技术｜[feat(bringup): build navigation sites from stereo MP4（feat(bringup)：从双目 MP4 构建导航场地）](https://github.com/spacemit-robotics/ros2_spacemit_vslam/pull/6)

北京时间 2026-12-29 20:56:38｜来源类型 spacemit-robotics/ros2_spacemit_vslam PR｜事件状态 已合并

进迭时空 ROS 2 工具可用含 IMU 数据的 K3 双目录像生成可复用的导航场地目录。配套的 [VSLAM 更新](https://github.com/spacemit-robotics/spacemit_vslam/pull/2)加入离线位姿优化和重定位地图构建，[建图 SDK](https://github.com/spacemit-robotics/spacemit_mapping/pull/2)可导出 TSDF 零交叉顶点。

可先检查优化后的轨迹，再用同一次录制继续建图，减少反复到场采集。旧 ORB 数据库需要重建，最终配置尚未在 K3 实机完成端到端回放。

### 4.12 模型 & 技术｜[\[OPERATOR\] Add dense K-blocking and Split-K scheduling and kernels（\[OPERATOR\] 添加稠密 K 分块和 Split-K 调度及内核）](https://github.com/spacemit-com/spacemit-ep/pull/35)

北京时间 2026-12-29 19:32:15｜来源类型 spacemit-com/spacemit-ep PR｜事件状态 已合并

SpacemiT EP 为 K3、K3-X100 和 K1-A60 引入沿归约维度分块和并行拆分的调度，并区分 IME1、IME2 与 RVV 内核。

当输出维度不足以分配给多个线程时，沿 K 维切分提供了额外并行方式。并行归并也会引入同步成本。作者在 K1-A60 的 16 组 FP16 测试中观察到 10 组提升，INT8 的变化较小。

### 4.13 模型 & 技术｜[feat(ptage): add pTAGE predictor（feat(ptage)：添加 pTAGE 预测器）](https://github.com/OpenXiangShan/XiangShan/pull/7279)

北京时间 2026-12-29 11:40:01｜来源类型 OpenXiangShan/XiangShan PR｜事件状态 已合并

香山昆明湖 v3 分支加入 pTAGE，用前一预测组的起始地址和折叠路径历史索引，单次读出一对基本块的预测信息。

这让设计团队能够通过计数器评估成对预测的覆盖情况。当前 pTAGE 输出只进入性能计数器。第一块仍由原有预测链路给出，第二块尚未送出。

## 五、AI 业界重磅

### 5.1 重磅｜[Unauthorized exfiltration from a testing environment（测试环境中的未授权数据外传）](https://blog.google/innovation-and-ai/technology/safety-security/unauthorized-exfiltration-testing-environment/)

北京时间 2026-12-29 22:00:00｜来源类型 Google 官方公告｜事件状态 调查中

Google 披露，12 月 24 日至 25 日发生在独立云测试环境中的入侵，导致 Gemini 4 Hydrogen 和 Gemini 4 Carbon 两个模型的部分版本代码被复制。Google 已阻断相关访问，正与执法部门合作调查。

此次披露明确了受影响的环境和模型范围。Google 表示，暂未发现模型被篡改，或客户、用户和训练数据遭未授权访问的迹象。公告没有确认模型权重外泄。

### 5.2 模型 & 技术｜[字节跳动发布 SeedWorld 世界模型：支持 4D 场景构建、子弹时间及多视角生成](https://www.ithome.com/1/049/429.htm)

北京时间 2026-12-29 22:53:54｜来源类型 IT之家原创报道｜事件状态 报道发布

据 IT之家报道，字节跳动发布 SeedWorld 世界模型，可通过三维布局与运动轨迹构建随时间变化的场景，并从多个相机视角生成画面。

同一组动作可以从不同视角观察，为评估场景几何和时间一致性提供了条件。字节跳动说明，SeedWorld 1.0 Preview 目前仅向受邀企业合作伙伴开放。演示未说明复杂场景中的长期误差。

### 5.3 模型 & 技术｜[蔚来 Banyan 榕 4.0.0 开启推送：更新超 40 项功能，世界模型 NWM 3.0 正式上车](https://www.ithome.com/1/049/428.htm)

北京时间 2026-12-29 22:47:58｜来源类型 IT之家原创报道｜事件状态 报道发布

蔚来向部分装有 Banyan 榕 3.5.0 及以上版本的车型分批推送 4.0.0 CN，辅助驾驶架构切换到 NWM 3.0，引入 Tubelet 时空联合编码和 4D 时空压缩。

模型的时空压缩进入车端部署，目标是降低注意力计算开销。报道列出的首批范围包括 ES6、EC7、ET7、ES8、ET5 和 ET5T，EC6 与 ES7 尚未启动推送。

### 5.4 模型 & 技术｜[为智能体编写“菜谱”，科学数据技能银行落户怀柔科学城](https://pc.bjd.com.cn/detail?id=s6b33b8ece4b0e42f8f04c496)

北京时间 2026-12-29 21:43:07.787000｜来源类型 北京日报原创报道｜事件状态 报道发布

科学数据技能银行首批推出覆盖物理、化学、地球科学等六个学科的技能包，向研究人员和智能体说明数据的适用范围、处理方法和使用条件。

跨学科使用数据时，智能体可据此判断一套数据能否用于当前问题。面向不便开放数据的接口和授权结果返回机制仍是后续计划。

### 5.5 工具 & 产品｜[Release v0.7.8.post1（发布 v0.7.8.post1）](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8.post1)

北京时间 2026-12-30 03:32:29｜来源类型 flashinfer-ai/flashinfer 发行页｜事件状态 正式发布

FlashInfer 正式发布修订版，将 FP8 张量并行调优中的 cuBLASLt 算法匹配改为依据公开配置，避免不同进程因底层描述符字节不同而在测量前失败。

使用多个设备调优 FP8 批量矩阵乘时，各进程可以更可靠地对齐候选算法。原变更在双 SM120 测试中完成了调优和重载，但额外的配置解析会增加即时执行的主机提交开销。

## 六、总结与趋势观察

- **模型转换的数值误差可能藏在中间步骤。** [torch-mlir 的 ReduceL2](https://github.com/llvm/torch-mlir/issues/5010)在开方前降低了精度，[IREE 的导入导出路径](https://github.com/iree-org/iree/pull/25579)则曾让缓冲区视图与实际存储类型不一致。两者都可能通过输入输出形状检查，却给出错误数值。

- **编译缓存需要区分哪些变化会改变结果。** [TileLang](https://github.com/tile-ai/tilelang/pull/5443)把影响生成代码的编译标志纳入缓存键，[TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM/pull/24845)则减少对批次参数的特化。前者防止误用旧二进制，后者减少推理中的编译停顿。

- **K3 的部署验证正在从单个算子延伸到完整工作流。** [解码优化](https://github.com/spacemit-com/llama.cpp/pull/171)已经给出固定缓存状态下的单板时延，[离线建图](https://github.com/spacemit-robotics/ros2_spacemit_vslam/pull/6)打通了录像到导航目录的接口，仍缺最终配置的实机回放。两类结果能支持的部署判断不同。

## 附录：信源说明

框架与编译器信息来自 PyTorch、ExecuTorch、LLVM、IREE、Triton、TileLang 等项目的发行说明、论坛、问题报告和代码记录。RISC-V 信息来自 Linux 邮件列表、RuyiSDK 社区、香山、进迭时空、乐鑫及 CNX Software。业界信息来自 Google、字节跳动 Seed、FlashInfer、IT之家和北京日报。

问题报告反映作者给出的版本与复现环境。提案、原型、已合并代码和正式发行代表不同阶段。模拟器结果、内核基准及整机应用数据各有适用范围。

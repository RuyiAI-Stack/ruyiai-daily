# Codex 技术情报每日动态（2026-12-17）

调研窗口为北京时间（2026-12-15 05:54:29，2026-12-17 07:25:23]。  
覆盖 PyTorch 生态、LLVM／MLIR、Triton／TileLang、RISC-V 软硬件与 AI 业界。  
公告与报道以首次公开时间为准。论坛和邮件标明具体讨论进展，工程记录区分提案、合入和发行。

## 今日要闻

- [RISE 在 5 块 A210 真机上运行 Yocto、Android 17 和隔离 Runner 验证，已查出仿真难复现的启动与存储问题。](https://riseproject.dev/2026/12/16/building-the-risc-v-developer-cloud-first-boards-online-and-real-silicon-in-ci/)
- [Google 推出全双工 Gemini Live Duplex 1，并开放两个 Live 模型的开发入口。](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-live-duplex-1/)
- [意法半导体与 AWS 扩大多年期合作，将为 AI 数据中心光互连批量供应磷化铟激光器。](https://newsroom.st.com/media-center/press-item.html/stmicroelectronics-further-expands-strategic-engagement-with-amazon-web-services-to-supply-lasers-at-scale-for-cloud-optical-interconnect-deployment-in-ai-data-centers-2026-c3431.html)
- [IREE 3.15.0 发布，扩展 ppc64le 和实验性 Hexagon DSP 支持，并将 Python 下限提高到 3.11。](https://github.com/iree-org/iree/releases/tag/v3.15.0)
- [QEMU v11.2.0 加入 Milk-V Duo 和 RISC-V 服务器参考机型，可用于固件和操作系统测试。](https://gitlab.com/qemu-project/qemu/-/tags/v11.2.0)
- [Ruyi Firmware 发布双路 SG2042 Pisces 专用固件包，提供调试版和发布版。](https://github.com/openRuyi-Project/ruyifirmware/releases/tag/20261217)
- [火山引擎发布 Seedance 2.6，提供旗舰和 Flash 两种版本规划，API 仍待上线。](https://www.ithome.com/1/042/676.htm)

## 今日索引

- **一、PyTorch 生态核心动态**　PyTorch 描述如何将 CUDA Graph 热点定位到模型层，主干加入无状态 dropout，并补齐部分动态形状图的导出序列化。
- **二、LLVM/MLIR 最新进展**　IREE 3.15.0 与 firtool-1.166.0 发布。LLVM 和 MLIR 提议共享枚举定义，LLVM libc 更新 AArch64 memmove。
- **三、Triton & TileLang 技术动态**　ThorInfer 公布 Jetson AGX Thor 实测。RuyiAI 提议独立 RISC-V provider，Triton 和 TileLang 更新共享内存、归约和矩阵布局。
- **四、RISC-V 核心新闻**　RISE 的 A210 真机接入 CI，Ruyi Firmware 提供双路 SG2042 Pisces 固件，QEMU v11.2.0 增加 Milk-V Duo 和服务器参考机型。
- **五、AI 业界重磅**　Google 与火山引擎公布新模型，FlashInfer 扩展 Rubin 推理算子，意法半导体与 AWS 扩大光互连供应合作。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[Running seven-camera Cosmos Transfer 2.5 AV on four 24 GB GPUs（在四块 24 GB GPU 上运行七摄像头 Cosmos Transfer 2.5 AV）](https://discuss.pytorch.org/t/226383)

北京时间 2026-12-17 04:52:07｜来源类型 项目论坛｜事件状态 实验结果已公开

**事实**　社区作者在四块 24 GB RTX A5000 上将七路视频分组编解码，保持七视角联合去噪，并串行运行两路 classifier-free guidance。单机用时 53 分 58 秒，两台同规格机器用时 50 分 23 秒。

**重要性**　在单机难以获得八块 GPU 的集群中提供了一种可复查的切分方式。

**风险与限制**　两种配置各测一次，七个输出视频在这两次运行中逐字节一致，原版八卡方案未纳入比较。

### 1.2 模型 & 技术｜[Performant Profiling: Mapping CUDA Graph Kernels to Fully Qualified PyTorch Layer Names（高效性能剖析：将 CUDA Graph 内核映射到 PyTorch 层的全限定名称）](https://pytorch.org/blog/performant-profiling-mapping-cuda-graph-kernels-to-fully-qualified-pytorch-layer-names/)

北京时间 2026-12-17 02:50:09｜来源类型 官方博客｜事件状态 性能剖析方法已公开

**事实**　PyTorch 官方展示 Inductor 如何在编译和捕获阶段保存 CUDA Graph 节点 ID 到层全限定名称的映射，事后与 trace 对接。多个算子融合成 Triton 内核时可显示多个层名。

**重要性**　让使用 CUDA Graph 和 torch.compile 的推理团队能把 GPU 热点定位回模型层。

**风险与限制**　示例依赖 CUDA 13.1 的节点 ID 接口。相关实现已有主干提交，本次公开的是方法和实测经验。

### 1.3 模型 & 技术｜[\[export\] Serialize abs, floor, ceil, round and sym\_sum symbolic ops (#209753)（\[export\] 序列化 abs、floor、ceil、round 和 sym\_sum 符号操作（#209753））](https://github.com/pytorch/pytorch/commit/a5d3c288116ae0d9f2521199a9664a4f150099ef)

北京时间 2026-12-17 01:47:12｜来源类型 官方主干提交｜事件状态 已进入主干

**事实**　torch.export 为 abs、floor、ceil、round 和 sym_sum 补齐 Python 序列化和反序列化，涵盖动态形状和用户 Triton 内核网格表达式使用的 floor。

**重要性**　让这类已经能导出的图可以再保存和加载，覆盖模型交付链路。

**风险与限制**　测试标明 NativeRT 仍缺 builtins.round 内核，不能据此视为 C++ 运行时全面支持。

### 1.4 模型 & 技术｜[Implement stateless RNG dropout (#204280)（实现无状态 RNG dropout（#204280））](https://github.com/pytorch/pytorch/commit/89f2dfaa3bd2052d8da1f5569377c23ce9fd6b6b)

北京时间 2026-12-16 06:38:50｜来源类型 官方主干提交｜事件状态 已进入主干

**事实**　PyTorch 主干增加 CPU、CUDA 的 Philox 无状态 dropout。掩码由显式随机键和元素位置决定，反向传播用相同键重建掩码。

**重要性**　可减少保存掩码的需要，并让 activation checkpointing 重算得到相同掩码。

**风险与限制**　当前接口位于 torch.func._random，只提供非原地版本。

### 1.5 模型 & 技术｜[\[HOP\] Detect input mutations through kwarg-only arguments (#207663)（\[HOP\] 检测通过仅限关键字参数发生的输入变更（#207663））](https://github.com/pytorch/pytorch/commit/0cfeae42fa09744c6b40a2864471816e70304d95)

北京时间 2026-12-16 07:04:18｜来源类型 官方主干提交｜事件状态 已进入主干

**事实**　PyTorch 主干修正高阶算子的副作用分析。嵌套编译区域和 torch.cond 分支中仅由 out 等关键字参数传入的写入现在计入输入变更。

**重要性**　避免 AOTAutograd 在这个路径上按纯函数处理子图，导致调用方张量漏写。

**风险与限制**　变更范围是高阶算子输入变更归纳，发行覆盖取决于后续版本。

### 1.6 模型 & 技术｜[\[dynamo\] Bind nested functions like CPython (#209452)（\[dynamo\] 像 CPython 一样绑定嵌套函数（#209452））](https://github.com/pytorch/pytorch/commit/96f8910b359585b1d2829d7a505694aea0abe5d2)

北京时间 2026-12-17 06:59:21｜来源类型 官方主干提交｜事件状态 已进入主干

**事实**　TorchDynamo 对嵌套函数实现了 CPython 的描述符绑定行为。通过类访问时返回函数，通过实例访问时绑定接收者。现有 functools 测试有三项由预期失败改为通过。

**重要性**　改善 torch.compile 对嵌套定义及 partialmethod 代码的执行语义。

**风险与限制**　部分静态方法、类方法与闭包转换场景仍有单独限制。

### 1.7 模型 & 技术｜[\[executorch\]\[examples\] Muse Glimmer: export NVFP4 checkpoints on CUDA（\[executorch\]\[examples\] Muse Glimmer：在 CUDA 上导出 NVFP4 检查点）](https://github.com/pytorch/executorch/pull/25428)

北京时间 2026-12-17 03:05:31｜来源类型 GitHub PR｜事件状态 已合并

**事实**　ExecuTorch 的 Muse Glimmer CUDA 导出接入 NVFP4 GGUF 权重及全局缩放值，增加静态激活缩放入口，并接上面向 MLP 的 NVFP4 门控线性算子。

**重要性**　把低比特模型的权重格式连接到可部署的导出流程。

**风险与限制**　这条链路针对 CUDA，缺少所需静态缩放值时导出会报错。

### 1.8 模型 & 技术｜[\[Inductor\] Round float64 to float16, bfloat16 and float8 once in Triton conversions (#208775)（\[Inductor\] 在 Triton 转换中将 float64 转为 float16、bfloat16 和 float8 时只舍入一次（#208775））](https://github.com/pytorch/pytorch/commit/73d0efa73756500e3d9801abbdd2e82d4c3a91f0)

北京时间 2026-12-17 01:26:40｜来源类型 官方主干提交｜事件状态 已进入主干

**事实**　TorchInductor 的 Triton 转换调整 float64 到低精度的舍入路径。CUDA 上避免 float64 转 float16、bfloat16 时经 float32 双重舍入，并为可支持的 float8 路径提供降级处理。

**重要性**　减少编译态与 eager 的数值偏差，融合运算可看到中间低精度值。

**风险与限制**　不同后端和目标格式仍有边界，提交说明 CUDA 上 float8_e5m2 的饱和行为仍与 eager 的溢出行为不同。


## 二、LLVM/MLIR 最新进展

### 2.1 重磅｜[Release v3.15.0（发布 v3.15.0）](https://github.com/iree-org/iree/releases/tag/v3.15.0)

北京时间 2026-12-15 06:03:08｜来源类型 官方 Release｜事件状态 正式发布

**事实**　IREE 3.15.0 将 Python 下限提高到 3.11，编译器包新增 iree-base-core 依赖。发行新增 ppc64le 目标、实验性 Hexagon DSP 目标及单次设备分配上限相关的编译支持。

**重要性**　影响依赖锁定、部署平台选择和设备内存规划。

**风险与限制**　Hexagon DSP 仍为实验目标，原先基于 Python 3.10 的环境需更新。

### 2.2 模型 & 技术｜[\[RFC\] Generate LLVM and MLIR enums from shared TableGen records（\[RFC\] 从共享的 TableGen 记录生成 LLVM 和 MLIR 枚举）](https://discourse.llvm.org/t/93206)

北京时间 2026-12-16 18:26:42｜来源类型 官方论坛 RFC｜事件状态 RFC 已提出

**事实**　RFC 提议在 TableGen 中统一定义目标枚举，从同一记录生成 LLVM C++ 枚举、字面值查询与范围，以及 MLIR 方言的枚举声明。例子包括 NVVM TMA 归约。

**重要性**　降低 NVVM、ROCDL 等方言与 LLVM 内建函数之间因枚举值或拼写分叉而发生的降级问题。

**风险与限制**　仍在评审，文档生成、fast-math flags 和 EnumProp 覆盖仍需在草案中验证。

### 2.3 工具 & 产品｜[firtool-1.166.0（firtool-1.166.0）](https://github.com/llvm/circt/releases/tag/firtool-1.166.0)

北京时间 2026-12-16 03:02:05｜来源类型 官方 Release｜事件状态 正式发布

**事实**　CIRCT 发布 firtool-1.166.0。ESI 协同仿真以原子 64 位字存储主机内存写入，综合的 TechMapper 接入输入电容与线性时序弧参数。

**重要性**　仿真内存接口以及映射阶段的成本模型均有可用版本。

**风险与限制**　效果取决于电路、库参数和协同仿真配置。

### 2.4 行业 & 人事｜[LLVM Security Response Group public sync-ups meeting minutes（LLVM 安全响应组公开同步会议纪要）](https://discourse.llvm.org/t/62735/65)

北京时间 2026-12-16 16:43:22｜来源类型 项目论坛｜事件状态 讨论新进展，董事会已批准

**事实**　讨论新进展。12 月 16 日发布的纪要显示，LLVM 基金会董事会已批准安全响应组为 LLVM 项目担任 CVE 编号机构，并同意新增厂商观察员机制；HighTec 和 IBM 代表获准加入。

**重要性**　这明确了 LLVM 漏洞编号和厂商协调的组织责任。

**风险与限制**　纪要记录董事会决定和联系人，外部 CVE 项目的生效状态需以其登记为准。

### 2.5 模型 & 技术｜[\[TorchToStablehlo\] Prevent OOM when lowering open-ended slice\_scatter（\[TorchToStablehlo\] 防止降级无结束边界的 slice\_scatter 时内存耗尽）](https://github.com/llvm/torch-mlir/pull/4987)

北京时间 2026-12-16 19:12:47｜来源类型 GitHub PR｜事件状态 已合并

**事实**　torch-mlir 将 torch.export 用 INT64_MAX 表示的无结束边界切片收敛到实际尺寸。连续更新使用 dynamic_update_slice，带步长更新按输入长度产生索引。

**重要性**　避免 PyTorch FX 模型中的简单切片在 StableHLO 导入时耗尽编译内存。

**风险与限制**　降级要求正步长，形状与边界支持以该 pass 为准。

### 2.6 模型 & 技术｜[perf(frontend): quantize W4G32 weights in blocks（perf(frontend)：分块量化 W4G32 权重）](https://github.com/buddy-compiler/buddy-mlir/pull/1118)

北京时间 2026-12-15 21:40:20｜来源类型 GitHub PR｜事件状态 提案已提交，待评审

**事实**　Buddy Compiler 提议按列分块对 K3 的 W4G32 权重执行量化。补丁预分配量化结果和缩放数组，再逐块转换为 float32，避免同时转换整块大型权重矩阵。

**重要性**　可降低模型导入阶段量化临时缓冲区的峰值，影响大权重的 K3 部署准备。

**风险与限制**　PR 待合入，公开差异没有给出端到端内存或耗时测量。

### 2.7 模型 & 技术｜[\[LinalgExt\] Add iree\_linalg\_ext.choose\_qparams\_affine for PT2E choose\_qparams ops（\[LinalgExt\] 为 PT2E choose\_qparams 操作添加 iree\_linalg\_ext.choose\_qparams\_affine）](https://github.com/iree-org/iree/pull/25300)

北京时间 2026-12-16 20:02:35｜来源类型 GitHub PR｜事件状态 已合并

**事实**　IREE 用一个 LinalgExt 操作承接多种 PyTorch PT2E 量化参数选择模式，以 indexing_maps 表达参数布局。降级在量化和反量化的上下文中处理。

**重要性**　让 scale 和 zero-point 的计算在导入后保留显式结构，便于后续端到端量化编译。

**风险与限制**　需要与参考实现保持逐位一致的部分半精度场景仍回退 Torch-to-Linalg，torchao 对应操作留待后续。

### 2.8 模型 & 技术｜[\[libc\]\[string\] Optimize inline\_memmove routine for Aarch64 (#232494)（\[libc\]\[string\] 优化 AArch64 的 inline\_memmove 例程（#232494））](https://github.com/llvm/llvm-project/commit/532719d0acff9263665f0583539ff020445b05c3)

北京时间 2026-12-17 07:15:53｜来源类型 官方主干提交｜事件状态 已进入主干

**事实**　LLVM libc 更新 AArch64 memmove 的小尺寸路径与批量拷贝循环。提交报告在 Fleetbench 与 llvm-libc 微基准对照中，Neoverse N1 提升 10% 至 51%，Neoverse V2 提升 7% 至 32%。在 384–4096 B 的单列测试中，N1 提升 3.3%，V2 的 −1.1% 被提交说明列为测量噪声。

**重要性**　影响采用 LLVM libc 的 AArch64 运行时和内存密集路径。

**风险与限制**　数据来自该提交披露的处理器与负载组合，其他系统需独立测量。


## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[ThorInfer: Triton + Gluon (tcgen05, warp\_specialize, TMA, PDL) for π0.5 VLA on Blackwell SM110 (27.8–32.2 ms)（ThorInfer：Blackwell SM110 上用于 π0.5 VLA 的 Triton + Gluon（tcgen05、warp\_specialize、TMA、PDL）（27.8–32.2 ms））](https://github.com/triton-lang/triton/discussions/13270)

北京时间 2026-12-15 19:10:36｜来源类型 项目论坛｜事件状态 实验结果和代码已公开

**事实**　作者公布 ThorInfer，在 Jetson AGX Thor 上用 Triton 和 Gluon 实现 π0.5 的 FP8 运行时。MAXN 模式下，10 步去噪在双图、三图配置分别耗时 27.8 ms 和 32.2 ms。

**重要性**　展示了同一边缘 GPU 上的布局、预取和 warp specialization 如何影响 VLA 推理。

**风险与限制**　数字为作者的特定模型、硬件及功耗档测量，去噪延迟与整机控制周期需分开看。

### 3.2 模型 & 技术｜[\[Backend\] Register the RISC-V Triton provider under its own target（\[Backend\] 将 RISC-V Triton provider 注册到独立目标下）](https://github.com/RuyiAI-Stack/triton-riscv/pull/163)

北京时间 2026-12-16 20:05:28｜来源类型 GitHub PR｜事件状态 提案已提交，待评审

**事实**　RuyiAI 提交将插件注册为独立 riscv provider 的方案，让它和通用 CPU provider 共存。提案保留旧 triton_shared 调用的兼容入口，并为缺少本机 C++ 工具链的 Linux 串行 wheel 路径准备链接器和运行库。

**重要性**　涉及 PyTorch Inductor 的 provider 选择、wheel 冷启动和 BOSCAME AOT 兼容性。

**风险与限制**　PR 仍开放。OpenMP 和 sanitizer 路径依旧需要本机编译器，当前发布包不能按提案能力解读。

### 3.3 模型 & 技术｜[\[TritonGPU\] Support reinterpretation of partitioned shared memory（\[TritonGPU\] 支持重解释分区共享内存）](https://github.com/triton-lang/triton/pull/13186)

北京时间 2026-12-16 16:42:16｜来源类型 GitHub PR｜事件状态 已合并

**事实**　TritonGPU 允许在原有分区中重解释共享内存描述符，降级阶段保留底层分区，使用同一分配的另一种布局视图。

**重要性**　避免内核仅为改变同一共享内存的视图而发生额外数据搬运。

**风险与限制**　分区数必须兼容，布局子视图等规则仍受限制。

### 3.4 模型 & 技术｜[\[AMD\]\[CDNA5\] Emulate descriptor reductions with global atomics（\[AMD\]\[CDNA5\] 使用全局原子操作模拟描述符归约）](https://github.com/triton-lang/triton/pull/12593)

北京时间 2026-12-15 22:06:40｜来源类型 GitHub PR｜事件状态 已合并

**事实**　Triton 的 AMD CDNA5 后端将描述符归约展开为全局原子操作，并在归约与相关执行边界加入同步。

**重要性**　给 CDNA5 补齐描述符归约的可执行降级路径。

**风险与限制**　当前同步规则较保守，发行覆盖和吞吐收益仍需单独测量。

### 3.5 模型 & 技术｜[\[Intel\] Turn on the FP4 block scaled DPAS feature by default on CRI（\[Intel\] 在 CRI 上默认启用 FP4 分块缩放 DPAS 功能）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9292)

北京时间 2026-12-15 23:58:55｜来源类型 GitHub PR｜事件状态 已合并

**事实**　Intel Triton 后端对 CRI 默认启用 K 打包的 FP4×FP4 分块缩放 DPAS，设备显式报告仍优先。K=32 继续使用分解路径。

**重要性**　原生矩阵指令可覆盖更多 FP4 内核，PR 记录了 CRI 真机上的相关测试。

**风险与限制**　E4M3 缩放等情形仍按原设计走分解路径。

### 3.6 模型 & 技术｜[\[AMD\] Fix out-of-bounds MFMA swizzle layout for non-power-of-two inner dims（\[AMD\] 修复内维度非 2 的幂时 MFMA swizzle 布局越界）](https://github.com/tile-ai/tilelang/pull/5290)

北京时间 2026-12-16 07:14:26｜来源类型 GitHub PR｜事件状态 已合并

**事实**　TileLang 缩小非 2 次幂内维度下 MFMA 共享内存重排的 maxPhase，避免 XOR 计算越过行尾或产生索引碰撞。

**重要性**　修复 AMD 矩阵乘在部分非规则分块形状下的布局正确性。

**风险与限制**　原作者验证了索引映射及 CPU 回归测试，未在本地运行 ROCm 硬件执行。


## 四、RISC-V 核心新闻

### 4.1 重磅｜[Building the RISC-V Developer Cloud: First Boards Online and Real Silicon in CI（建设 RISC-V 开发者云：首批板卡上线，真实芯片进入 CI）](https://riseproject.dev/2026/12/16/building-the-risc-v-developer-cloud-first-boards-online-and-real-silicon-in-ci/)

北京时间 2026-12-17 05:14:18｜来源类型 官方博客｜事件状态 真机 CI 已运行

**事实**　RISE 公布 OSU-OSL 的 5 块玄铁 A210 已通过 Labgrid 接入 CI，运行 Yocto 网络引导、Android 17 刷写启动验证及隔离的 GitHub Runner 试验。实测发现 OpenSBI 保留区冲突与 Android 温重启后 eMMC 挂起等问题。

**重要性**　为 RISC-V BSP、内核与部署团队提供可复用的真机验证路径。

**风险与限制**　目前服务自动化流水线，公开自助队列及 K3 扩容仍在计划中。

### 4.2 模型 & 技术｜[Relax vector segment or misaligned non-idempotent load/store traps（放宽向量分段或未对齐非幂等加载／存储的陷阱约束）](https://github.com/riscv/riscv-isa-manual/pull/3604)

北京时间 2026-12-15 08:49:56｜来源类型 官方规范修订｜事件状态 规范文本已合入

**事实**　RISC-V ISA 手册调整向量访问非幂等内存遇同步异常时的语义，允许部分可分解的未对齐或分段访问在陷阱前产生副作用，同时覆盖加载与存储。

**重要性**　影响 RTL、参考模型及一致性测试对设备内存副作用的判定。

**风险与限制**　变更已合入文档主干，具体采用范围以正式规范版本为准。

### 4.3 模型 & 技术｜[Re: \[BUG\] SpacemiT K1 (Orange Pi RV2): crashes and hangs with cpufreq-dt DVFS, stable with a single OPP（回复：\[BUG\] SpacemiT K1（Orange Pi RV2）：cpufreq-dt DVFS 下崩溃和挂起，使用单个 OPP 时稳定）](https://lore-kernel.gnuweeb.org/linux-riscv/20261215222341.64978-1-varadi@v-m.hu/)

北京时间 2026-12-16 06:23:41｜来源类型 公开邮件列表｜事件状态 讨论新进展

**事实**　讨论新进展。原帖报告 Orange Pi RV2 在多档 DVFS 下出现启动故障和运行挂起。测试者补充，将所有 OPP 固定在 1.05 V 后，启动失败由 6/13 降为 0/12，但长时间负载仍出现挂起。

**重要性**　这组对照将启动故障与运行挂起分开，供内核和板卡团队评估补丁覆盖范围。

**风险与限制**　结果来自单块板卡及特定内核，另有 BPI-F3 测试未复现故障。长时间挂起的原因尚未确定。

### 4.4 模型 & 技术｜[\[PATCH v2 0/4\] pinctrl: k230: Keep the IOMUX APB clock enabled（\[PATCH v2 0/4\] pinctrl: k230：保持 IOMUX APB 时钟启用）](https://lore-kernel.gnuweeb.org/linux-riscv/20261217-zehuang-k230-b4-pinctrl-iomux-clk-v2-0-c22810a91272@linux.dev/)

北京时间 2026-12-17 00:59:47｜来源类型 公开邮件列表｜事件状态 补丁系列已提出

**事实**　Linux K230 pinctrl 补丁 v2 将 IOMUX APB 时钟设为新设备树绑定的必需项，驱动探测时启用可取得的时钟，仍兼容旧 DTB 缺少该属性的情况。

**重要性**　时钟清理后仍需能够访问 IOMUX 寄存器，影响板级引脚控制。

**风险与限制**　v2 是邮件列表补丁系列，尚待合入。

### 4.5 工具 & 产品｜[Ruyi Firmware 20261217（Ruyi 固件 20261217）](https://github.com/openRuyi-Project/ruyifirmware/releases/tag/20261217)

北京时间 2026-12-17 06:32:34｜来源类型 官方 Release｜事件状态 预发行

**事实**　Ruyi Firmware 20261217 新增双路 SG2042 Pisces 的独立调试和发布归档。对应提交为两个插槽启用板级支持，并在指南中说明如何通过 OpenBMC 将同一镜像写到两个启动闪存。 内核补丁讨论同时指出两插槽的 mtime 需要固件处理。

**重要性**　给双路 SG2042 bring-up 提供了可下载固件和配套板级部署说明。

**风险与限制**　镜像对应 Pisces 双路板卡。配套 Linux 版本及内存布局以该镜像的安装说明为准。

关联来源见 [sg2042: Support both sockets on Pisces](https://github.com/openRuyi-Project/ruyifirmware/commit/fd1806aa75d09223dc0992f6c812fec479ee5146)、[sg2042: Build dedicated Pisces boot images](https://github.com/openRuyi-Project/ruyifirmware/commit/9e4e7d47517cf27a3ad6947048a563db958e1929)、[docs/sg2042: Document Pisces installation and memory settings](https://github.com/openRuyi-Project/ruyifirmware/commit/b194531f14be7b0d9154616c2d0bc731edf9a706)、[Re: \[PATCH 01/12\] dt-bindings: soc: sophgo: Add the dual-socket SG2042 and the Pisces board](https://lore-kernel.gnuweeb.org/linux-riscv/20261216185157.339088-1-rabenda.cn@gmail.com/)。

### 4.6 工具 & 产品｜[v11.2.0（v11.2.0）](https://gitlab.com/qemu-project/qemu/-/tags/v11.2.0)

北京时间 2026-12-16 16:23:46｜来源类型 官方 Release｜事件状态 正式版本标签已公开

**事实**　QEMU v11.2.0 的正式标签已公开。版本中加入基于 CV1800B 的 Milk-V Duo 和对应 RISC-V Server Platform 1.0 规范的服务器参考机型。后者包含 AIA 和平台 IOMMU 设备。

**重要性**　分别为嵌入式 Linux 启动与服务器固件、操作系统测试提供可复用的模拟目标。

**风险与限制**　Milk-V Duo 机型覆盖文档列出的外设子集。服务器参考机型的默认设备与真实服务器配置有差异。

关联来源见 [Milk-V Duo board (milkv-duo)](https://raw.githubusercontent.com/qemu/qemu/v11.2.0/docs/system/riscv/milkv-duo.rst)、[RISC-V Server Platform Reference board (riscv-server-ref)](https://raw.githubusercontent.com/qemu/qemu/v11.2.0/docs/system/riscv/riscv-server-ref.rst)。

### 4.7 工具 & 产品｜[robotpy-wpimath-v2026.2.2（robotpy-wpimath-v2026.2.2）](https://github.com/riseproject-dev/python-wheels/releases/tag/robotpy-wpimath-v2026.2.2-20261216093310)

北京时间 2026-12-16 17:33:16｜来源类型 官方 Release｜事件状态 正式发布

**事实**　RISE 发布 RobotPy WPIMath 2026.2.2 的 riscv64 manylinux_2_39 wheel。包索引列出 CPython 3.11 至 3.14 的构建。

**重要性**　让使用 WPIMath 的机器人软件可从已构建包部署到适配的 RISC-V Linux 用户态。

**风险与限制**　发布覆盖指定 Python 和 manylinux 基线，应用端功能需结合目标机器人环境验证。

### 4.8 行业 & 人事｜[Bosch, SiFive partner to advance RISC-V in safety-critical sectors（博世与 SiFive 合作推进 RISC-V 在安全关键行业的应用）](https://electronics.economictimes.indiatimes.com/news/semiconductors/bosch-sifive-partner-to-advance-risc-v-in-safety-critical-sectors/136748319)

北京时间 2026-12-15 14:07｜来源类型 媒体原始报道｜事件状态 合作公布，开放早期采用

**事实**　博世全球软件技术公司与 SiFive 将 Rust 原生 TrusteD-V 开发平台与 RISC-V 处理器 IP 集成，涉及启动保护、软件自动生成、RTOS 和测试套件，并面向客户开放早期采用。

**重要性**　把车规等安全关键场景的处理器 IP、软件栈和评估流程连接起来。

**风险与限制**　当前公告为早期采用，具体系统的功能安全认证仍取决于目标项目。

### 4.9 模型 & 技术｜[perf(onnx): optimize SmolVLA for the K3 system EP（perf(onnx)：为 K3 系统 EP 优化 SmolVLA）](https://github.com/spacemit-robotics/lerobot/pull/18)

北京时间 2026-12-16 17:01:11｜来源类型 GitHub PR｜事件状态 已合并

**事实**　进迭的 LeRobot 分支为 K3 系统执行提供程序加入可选 SmolVLA 优化路径。它批处理双摄输入、裁减填充并以 FP16 保存 KV 缓存。项目记录在 K3-com260 的三次迭代平均 767.7 ms，回放对照匹配全部 4800 个动作值。

**重要性**　把双摄 SO-101 推理与板载 ONNX 部署链路接起来，并给出回放对照。

**风险与限制**　仅有离线及只读验证，尚无实体机械臂动作测试。


## 五、AI 业界重磅

### 5.1 重磅｜[Pushing the frontier of natural conversations with Gemini Live 1 and Gemini Live Duplex 1（用 Gemini Live 1 和 Gemini Live Duplex 1 推进自然对话的前沿）](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-live-duplex-1/)

北京时间 2026-12-17 04:00:00｜来源类型 官方博客｜事件状态 模型已宣布，开发入口开放

**事实**　Google 发布两款实时音视频对话模型。Gemini Live 1 面向规模化语音应用并开始在 Gemini 移动端提供，Gemini Live Duplex 1 支持同时看、听、说。两个模型都可在 AI Studio 体验，并提供 Live Interactions API。

**重要性**　全双工交互能在模型回话时继续接收用户的音视频，缩短多轮工具操作中的等待。

**风险与限制**　Duplex 1 主要针对英语优化，移动端公告仅涉及 Live 1。

### 5.2 重磅｜[AI“再现”李连杰武打场面：字节跳动发布 Seedance 2.6，号称能力覆盖最全面、表现最均衡新一代 SOTA 视频生成模型](https://www.ithome.com/1/042/676.htm)

北京时间 2026-12-16 13:15:40｜来源类型 媒体原始报道｜事件状态 模型已发布，API 待上线

**事实**　IT之家现场报道，火山引擎发布 Seedance 2.6，计划提供旗舰版与 Flash 版。新版本加强多模态参考、编辑和延长能力，发布会上同时说明 API 将在近期上线。

**重要性**　视频生成的编辑和续写稳健性关系到多轮制作工作流。

**风险与限制**　报告所依据的发布会口径未给出 API 正式上线时间及第三方对照测试。

### 5.3 模型 & 技术｜[NVIDIA Nemotron 3.5 Decision Brings Fast, Accurate Decisions to AI Agents（NVIDIA Nemotron 3.5 Decision 为 AI 智能体带来快速、准确的决策）](https://developer.nvidia.com/blog/nvidia-nemotron-3-5-decision-brings-fast-accurate-decisions-to-ai-agents/)

北京时间 2026-12-16 00:00:00｜来源类型 官方博客｜事件状态 开放权重已发布

**事实**　NVIDIA 发布 8B Nemotron 3.5 Decision。快速模式一次读取输入以回答多个问题，准确模式用每个问题单独读取输入，均以选项概率作为输出。

**重要性**　支持将常见判断部署在应用本地，并把低置信度任务交给其他模型或人工。

**风险与限制**　官方所列约 18 ms 中位延迟针对单块 RTX PRO 6000 的 Decision Index 设置，不能直接与其他服务的端到端延迟比较。

### 5.4 模型 & 技术｜[Arm and Anthropic join forces to connect AI agents to the physical world（Arm 与 Anthropic 联手将 AI 智能体连接到物理世界）](https://newsroom.arm.com/news/arm-anthropic-model-hardware-standard)

北京时间 2026-12-16 23:50:43｜来源类型 官方公告｜事件状态 合作公布，研究预览

**事实**　Arm、Anthropic 和 HHMI Janelia 推进 Model Hardware Standard。Arm 作为共同开发者参与联网能力和受限设备适配。当前研究预览支持经授权的智能体通过统一接口发现设备并在设备级限制内发起操作。

**重要性**　减少实验室和工厂逐设备搭建控制接口的工作。

**风险与限制**　标准仍处于研究预览，开源和第三方产品集成按各自计划推进。

### 5.5 融资 & 商业｜[STMicroelectronics further expands strategic engagement with Amazon Web Services to supply lasers at scale for cloud optical interconnect deployment in AI data centers（意法半导体进一步扩大与亚马逊云科技的战略合作，为 AI 数据中心部署云端光互连大规模供应激光器）](https://newsroom.st.com/media-center/press-item.html/stmicroelectronics-further-expands-strategic-engagement-with-amazon-web-services-to-supply-lasers-at-scale-for-cloud-optical-interconnect-deployment-in-ai-data-centers-2026-c3431.html)

北京时间 2026-12-16 14:15:48｜来源类型 官方公告｜事件状态 供应合作已宣布

**事实**　意法半导体宣布与 AWS 签署第二项为期多年的数十亿美元级商业协议，将开发并规模化供应磷化铟连续波激光器，用于 AWS 数据中心的光互连。

**重要性**　该协议把磷化铟光源纳入 AI 集群互连的长期供应。

**风险与限制**　公告未给出精确金额、首批部署规模或交付时间。

### 5.6 工具 & 产品｜[Release v0.7.8（发布 v0.7.8）](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8)

北京时间 2026-12-17 03:04:09｜来源类型 官方 Release｜事件状态 正式发布

**事实**　FlashInfer 0.7.8 为 Rubin 加入分块稀疏注意力索引器、DeCo-Attention 和实验性 NVFP4 MoE，还扩展了 SM103 上的稀疏注意力和 MLA prefill，以及 Hopper 的稀疏 MLA 解码。

**重要性**　面向新旧 GPU 提供可按架构选择的推理算子路径。

**风险与限制**　Rubin 的部分能力为实验功能，且要区分 SM107、SM103 与 Hopper 的支持矩阵。

### 5.7 工具 & 产品｜[MCP Apps in the GitHub Copilot app（GitHub Copilot 应用中的 MCP Apps）](https://blog.github.com/changelog/2026-12-16-mcp-apps-in-ghcp-app-public-preview/)

北京时间 2026-12-17 00:50:08｜来源类型 官方公告｜事件状态 公开预览

**事实**　GitHub Copilot 应用在公开预览中支持交互式 MCP Apps。已连接的服务器返回交互视图时，用户可在对话里操作图表、仪表板或表单，也可以将支持的视图固定在会话侧栏。

**重要性**　MCP 工具可以直接在客户端呈现交互界面。

**风险与限制**　需要服务器提供 MCP App，侧栏仅支持部分视图。

### 5.8 工具 & 产品｜[tokenizers v1.0.0: Faster. Correct. Everywhere.（tokenizers v1.0.0：更快。正确。无处不在。）](https://huggingface.co/blog/tokenizers-v1-release)

北京时间 2026-12-16 08:00:00｜来源类型 官方博客｜事件状态 v1.0.0 已发布

**事实**　Hugging Face 公布 tokenizers v1.0.0，加入 WebAssembly 绑定，并更新 SIMD 文本处理与 BPE 热路径。项目将 3,611 个常用分词器纳入与 0.23.3 的对照。

**重要性**　影响训练、推理与浏览器预处理的一致性及 CPU 侧开销。

**风险与限制**　Unicode 表更新会改变少数输入的 token ID，迁移时应以对应模型的实际文本进行对照。

关联来源见 [tokenizers 1.0.0](https://pypi.org/pypi/tokenizers/1.0.0/json)。

## 六、总结与趋势观察

- PyTorch 动态图的交付取决于导出与降级同时覆盖运行时边界。PyTorch 补齐动态符号操作的序列化，torch-mlir 为无结束边界的更新切片收敛实际索引范围，IREE 将 PyTorch PT2E 的量化参数选择留在 LinalgExt。见 [1.3](https://github.com/pytorch/pytorch/commit/a5d3c288116ae0d9f2521199a9664a4f150099ef)、[2.5](https://github.com/llvm/torch-mlir/pull/4987)、[2.7](https://github.com/iree-org/iree/pull/25300)。
- RISC-V 真机 bring-up 仍需要固件与内核协同。RISE 在 A210 的自动化启动测试中发现保留内存和温重启问题，Pisces 固件又把双路 SG2042 的硬件支持落实到专用镜像与双闪存安装路径。见 [4.1](https://riseproject.dev/2026/12/16/building-the-risc-v-developer-cloud-first-boards-online-and-real-silicon-in-ci/)、[4.5](https://github.com/openRuyi-Project/ruyifirmware/releases/tag/20261217)。
- AI 推理基础设施的更新同时出现在算子和互连两层。FlashInfer 为 Rubin 增加稀疏注意力与量化 MoE 路径，意法半导体与 AWS 的新协议面向数据中心光互连供应。两项进展分别处于软件发行和商业合作阶段。见 [5.6](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8)、[5.5](https://newsroom.st.com/media-center/press-item.html/stmicroelectronics-further-expands-strategic-engagement-with-amazon-web-services-to-supply-lasers-at-scale-for-cloud-optical-interconnect-deployment-in-ai-data-centers-2026-c3431.html)。

## 附录：信源说明

信源包括项目公告、发行说明、公开论坛和邮件、GitHub 官方工程记录，以及有署名的原始报道。主要技术来源涵盖 PyTorch、ExecuTorch、LLVM、MLIR、IREE、Triton、TileLang、RISE 与 RISC-V 软硬件项目。实验和性能数字适用于原始来源所披露的设备、版本、输入与测量条件。

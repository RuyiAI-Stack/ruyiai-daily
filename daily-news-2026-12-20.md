# Codex 技术情报每日动态（2026-12-20）

调研窗口为北京时间 2026-12-19 05:55:35 至 2026-12-20 06:00:27.929527，左开右闭。  
覆盖方向包括 PyTorch 生态、LLVM/MLIR、Triton & TileLang、RISC-V 软硬件和 AI 业界。  
信息口径以原始公告、技术讨论、发行记录及代码合入时间为准。测试数据来自各项目或作者披露的环境。

## 今日要闻

- [Ruyi Firmware 20261220.1 预发布包增加 K1 镜像，支持双 Rank LPDDR4X 的 Banana Pi BPI-F3。](https://github.com/openRuyi-Project/ruyifirmware/releases/tag/20261220.1)
- [MLIR Pass Lens 可在 VS Code 中比较 IREE、Triton 和 torch-mlir 的 pass 转储，无需安装 MLIR 工具链。](https://discourse.llvm.org/t/93239)

## 今日索引

- **一、PyTorch 生态核心动态**　MPS 接通 c10d 分派，NVSHMEM 修正不均匀传输，RISE 扩展 torch 构建配方。
- **二、LLVM/MLIR 最新进展**　两款工具展示 MLIR 变换过程，XeGPU 和 SPIR-V 分别调整内存布局处理。
- **三、Triton & TileLang 技术动态**　TileLang 修正 HIP 浮点常量和 FP4 访存，TritonBench 改写 int4 解包。
- **四、RISC-V 核心新闻**　K1 固件新增 BPI-F3 启动路径，C908 更新缓存补丁，香山调整地址翻译与矩阵验证。
- **五、AI 业界重磅**　研究人员追踪图片来源标记在转码时的丢失，赛迪顾问发布中国 AI 产业预测。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[\[MPS\]\[TCCL 1/7\] Register the c10d ops for the MPS dispatch key (#207175)（\[MPS\]\[TCCL 1/7\] 为 MPS 分派键注册 c10d 算子 (#207175)）](https://github.com/pytorch/pytorch/commit/d0a416365ba3d84c2ec8e29e2d543a8ea752fbb1)

北京时间 2026-12-19 19:35:03｜来源类型 主干提交｜事件状态 已进入主干

PyTorch 为 MPS 注册了 c10d 算子，张量可以经过分派器到达已注册的分布式后端。Gloo 的收发等路径也增加了设备检查，避免把 MTLBuffer 指针当作主机内存。

这为第三方 MPS 通信后端打通了入口。Gloo 仍会拒绝 MPS 张量，完整的 TCCL 支持还需要后续工作。

### 1.2 模型 & 技术｜[Reject model-provided library selection in Meta builds (#27076)（在 Meta 构建中拒绝由模型指定库 (#27076)）](https://github.com/pytorch/executorch/pull/27076)

北京时间 2026-12-19 09:28:15｜来源类型 项目 PR｜事件状态 已合并

ExecuTorch 的两个 Meta Buck 运行时在创建或复用 QNN 委托前验证序列化配置，拒绝模型元数据覆盖后端库或注册原生算子包。

部署方可以限制模型文件对原生代码加载的控制。改动范围限于这两个构建变体，独立主机编译入口仍沿用原配置。

### 1.3 模型 & 技术｜[\[SymmMem\]\[NVSHMEM\] Fix \`all-to-all-v\` offset race and uneven transfers (#210133)（\[SymmMem\]\[NVSHMEM\] 修复 \`all-to-all-v\` 偏移量竞争和不均匀传输问题 (#210133)）](https://github.com/pytorch/pytorch/commit/b9524c02299e7c56990a1d735c7edc0b24db175e)

北京时间 2026-12-19 22:03:23｜来源类型 主干提交｜事件状态 已进入主干

NVSHMEM 的 all_to_all_vdev 将输出偏移写入移到同一流的后续内核，避免其他线程块还在读源偏移时数据就被覆盖。非整除传输按行分摊余数，空传输直接跳过。

各进程发送行数不同的任务可避免偏移竞争和整除断言。提交中的验证以不均匀和空分片对照 all_to_all_single，未给出额外内核的性能代价。

### 1.4 模型 & 技术｜[\[custom\_op\] Call the PyObject dispatch fast path directly (#202585)（\[custom\_op\] 直接调用 PyObject 分派快速路径 (#202585)）](https://github.com/pytorch/pytorch/commit/8f71ab70b92e97003e7f401cbd7c4f2f1ec0af69)

北京时间 2026-12-20 02:20:34｜来源类型 主干提交｜事件状态 已进入主干

自定义算子调用跳过两层 Python 调用帧，直接进入 PyObject 分派。作者在整组改动上测试空算子，单参数 f(x) 的每次调用耗时从 1407–1586 纳秒降至 1044–1063 纳秒。

短小算子频繁调用时，分派本身的开销更容易显现。该数据只衡量空算子。在编译函数里显式调用 op.__call__ 仍可能导致断图。

### 1.5 模型 & 技术｜[\[accelerator\] Add get\_allocator\_settings and set\_allocator\_settings (#209301)（\[accelerator\] 增加 get\_allocator\_settings 和 set\_allocator\_settings (#209301)）](https://github.com/pytorch/pytorch/commit/4255d0856895abd2da05f42ed7047179783fb703)

北京时间 2026-12-19 14:07:24｜来源类型 主干提交｜事件状态 已进入主干

torch.accelerator 新增分配器设置的字典读写接口。读取会返回包括默认值在内的生效选项，写入先整体验证，再只修改指定字段。

内存调优实验可以保存并恢复配置，减少手工拼接字符串的错误。旧字符串接口仍保留最后传入的配置串，不能用它替代当前设置快照。

### 1.6 模型 & 技术｜[Enable scaled\_fp4\_quant on the SM120 family (#6999)（在 SM120 系列上启用 scaled\_fp4\_quant (#6999)）](https://github.com/pytorch/FBGEMM/commit/c3c9d095a3fa942e371a4b4f983cc2bfc5943c1d)

北京时间 2026-12-19 08:41:49｜来源类型 主干提交｜事件状态 已进入主干

FBGEMM 扩展 NVFP4 转换的编译条件，允许 SM120 系列执行 scaled_fp4_quant。作者在 SM120 上报告，8192×8192 的 FP16 输入耗时 133.5 微秒。

这让部分消费级和工作站 GPU 能运行相同的量化入口。仍需包含对应目标的构建。作者未在计算能力 12.1 的硬件上运行验证。

### 1.7 模型 & 技术｜[Add opt-in UVM placement for element-wise optimizer state (#7016)（为逐元素优化器状态增加可选的 UVM 放置方式 (#7016)）](https://github.com/pytorch/FBGEMM/commit/56f16f989e4e4ee1fe42c08f825c87b357e8f7cf)

北京时间 2026-12-19 06:05:42｜来源类型 主干提交｜事件状态 已进入主干

使用 RocksDB 的普通 SSD 嵌入表可以选择把 Adam 和 Partial Rowwise Adam 的逐元素状态放入统一虚拟内存，并沿用 uvm_host_mapped 选项。

训练时可独立调整这部分状态的存放位置。默认关闭，逐行状态和虚拟表不变。原始 state_dict 缓冲区不能据此跨存放方式迁移。

### 1.8 模型 & 技术｜[torch: add versions 2.14.0 2.14.1 2.15.0（torch：增加版本 2.14.0、2.14.1、2.15.0）](https://github.com/riseproject-dev/python-wheels/pull/5194)

北京时间 2026-12-20 02:28:41｜来源类型 项目 PR｜事件状态 已合并

RISE 合入 riscv64 的 torch 构建配方。在已有的 2.14.0+cpu 记录之后，新增 2.14.1+cpu 与 2.15.0+cpu，后者还列出 Python 3.15 和 3.15t。

这给 RISC-V CPU 环境规划 Python 与 PyTorch 组合提供了版本依据。这些是构建目标，不能据此认定两个新版本的 wheel 已经上架。

## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[Upstreaming new backend for educational word-addressable ISA（将面向教学用按字寻址 ISA 的新后端贡献给上游）](https://discourse.llvm.org/t/93234)

北京时间 2026-12-19 06:14:14｜来源类型 技术社区｜事件状态 征求上游意见

LC2K 后端作者提出把这套教学后端贡献给 LLVM。LC2K 每个地址对应一个 32 位字。作者用 GlobalISel 选指令，把移位、比较和乘法等交给 compiler-rt 例程，并报告在模拟器和流水线实现上运行了编译结果。

这个实例展示了按字寻址目标如何接入 C 编译链。原型依赖尚未合入的非 8 位字节支持，验证用的两套实现尚未公开。

### 2.2 深度洞见｜[2026 LLVM-libc Year in Review（2026 年 LLVM-libc 年度回顾）](https://discourse.llvm.org/t/93235)

北京时间 2026-12-19 06:33:46｜来源类型 技术社区｜事件状态 项目回顾已发布

LLVM-libc 年度回顾显示，Linux 接口入口从 1221 个增至接近 1700 个。以 LLVM-libc 构建 libc++ 时，测试通过率约为 87%，作为参照的 generic-cxx29 构建为 90.81%。

数据将库函数覆盖与上层 C++ 兼容性联系起来。部分测试在 x86_64 Linux 上不受支持，差距不能全部算作库实现缺陷。

### 2.3 工具 & 产品｜[MLIR Pass Lens: a VS Code extension for reading pass dumps（MLIR Pass Lens：用于阅读 pass 转储的 VS Code 扩展）](https://discourse.llvm.org/t/93239)

北京时间 2026-12-20 04:43:40｜来源类型 技术社区｜事件状态 作者公布扩展

MLIR Pass Lens 作者发布了 VS Code 扩展，可直接打开 mlir-opt、IREE、Triton 和 torch-mlir 的 pass 转储。它按执行顺序组织变换，支持任意两步对比，并能显示一个值的生产者与使用者。

排查模型导入或降级问题时，接收日志的一方无需安装相同的 MLIR 工具链就能追踪数据流。工具仍处早期，分析范围取决于转储保留的 IR。

### 2.4 工具 & 产品｜[MLIR pass timeline visualizer（MLIR pass 时间线可视化工具）](https://discourse.llvm.org/t/93236)

北京时间 2026-12-19 15:51:13｜来源类型 技术社区｜事件状态 原型公开征求反馈

MLIRViz 作者展示了针对自定义加速器后端的调试工具。它按 pass 时间线追踪 IR，给操作重命名以便识别，并提供快照差异和操作关系图。

这能帮助开发者在多步变换中找到图结构从哪一步开始变化。图中名称经过处理，映射回原始 IR 时要结合快照核对。

### 2.5 模型 & 技术｜[\[mlir\]\[xegpu\] Lower transfer\_read from column-major memrefs（\[mlir\]\[xegpu\] 对列主序 memref 的 transfer\_read 进行降级）](https://github.com/llvm/llvm-project/pull/253109)

北京时间 2026-12-19 14:25:45｜来源类型 项目 PR｜事件状态 已合并

XeGPU 将内层两维按列存储的读取改写为对行主序转置视图的转置读取。能按块加载时使用 load_nd 和向量转置，否则可以走分散加载。

转置矩阵乘的 B 操作数由此可以继续参与工作组到子组的分配。这条规则未处理带掩码的读取。

### 2.6 模型 & 技术｜[\[mlir\]\[SPIR-V\] Skip memref.copy lowering for non-identity layouts（\[mlir\]\[SPIR-V\] 对非恒等布局跳过 memref.copy 降级）](https://github.com/llvm/llvm-project/pull/253138)

北京时间 2026-12-19 22:02:13｜来源类型 项目 PR｜事件状态 已合并

MLIR 在规范化步长布局后检查是否为恒等布局。非恒等布局不再通过这条模式转换成 spirv.CopyMemory，后者会忽略步长和偏移，可能复制错误的元素。

这能防止带视图的缓冲区在转换时静默读错数据。受影响的复制仍需其他合法化路径。

### 2.7 模型 & 技术｜[\[RISCV\]\[GISel\] Support scalable vector select with a scalar condition（\[RISCV\]\[GISel\] 支持以标量为条件的可伸缩向量选择）](https://github.com/llvm/llvm-project/pull/254390)

北京时间 2026-12-19 18:49:44｜来源类型 项目 PR｜事件状态 已合并

RISC-V GlobalISel 把标量条件广播为 i8 向量，与零比较生成掩码，再执行向量选择。[同一后端已支持掩码向量上的与、或、异或及选择，尚不能生成 vmnot.m 和 vmandn.mm。](https://github.com/llvm/llvm-project/pull/254211)

这条路径让编译器在运行时向量长度未知时也能处理整个向量共享一个条件的选择。掩码的部分取反组合仍未形成专用指令。

### 2.8 模型 & 技术｜[\[RISCV\]\[GISel\] Support inserting 64-bit elements into scalable vectors on RV32（\[RISCV\]\[GISel\] 支持在 RV32 上向可伸缩向量插入 64 位元素）](https://github.com/llvm/llvm-project/pull/253220)

北京时间 2026-12-19 18:36:10｜来源类型 项目 PR｜事件状态 已合并

RV32 的通用寄存器放不下完整的 64 位元素。GlobalISel 将其拆成两半，把向量视作 i32 元素，用两次 vslide1down 放入第 0 个元素位置。

这给 32 位目标补上了宽元素插入的选指路径。可直接从浮点寄存器通过 vfmv.s.f 插入的情况仍单独处理。

### 2.9 模型 & 技术｜[Support cross-memory-kind IFRT CopyArraySlices and UpdateArraySlices.（支持跨内存类型的 IFRT CopyArraySlices 和 UpdateArraySlices。）](https://github.com/openxla/xla/pull/55911)

北京时间 2026-12-19 10:24:14｜来源类型 项目 PR｜事件状态 已合并

XLA 的 IFRT 接口允许切片在不同类型的内存之间复制和更新，复制时可指定目标内存类型，未指定时保留原类型。

主机和设备之间只交换部分张量时，可以省去整数组复制或中间暂存。目标布局必须有效。不支持的组合也可能在等待返回数组就绪时才报错。

### 2.10 模型 & 技术｜[\[Mosaic TPU\] Add \`tpu.top\_k\` op.（\[Mosaic TPU\] 增加 \`tpu.top\_k\` 算子。）](https://github.com/openxla/xla/pull/55605)

北京时间 2026-12-19 13:08:28｜来源类型 项目 PR｜事件状态 已合并

Mosaic TPU 将 Top-K 表示为单独的 IR 操作，提供轴、取最大值和稳定性属性，并验证 i16 或 i32 索引。

前端可保留完整的 Top-K 语义，减少过早展开归约和掩码操作带来的 IR 膨胀。稳定模式默认关闭，新增操作本身没有给出设备端加速幅度。

## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[\[BugFix\]\[ROCm\] Print float constants exactly in the HIP codegen（\[BugFix\]\[ROCm\] 在 HIP 代码生成中精确输出浮点常量）](https://github.com/tile-ai/tilelang/pull/5299)

北京时间 2026-12-20 02:14:01｜来源类型 项目 PR｜事件状态 已合并

TileLang 改用十六进制浮点字面量生成常量。原先七位有效数字会把 FP32 的 1/6 向上偏移两个末位单位，导致 MXFP4 量化在块最大绝对值为 6 时把缩放因子从 1 算成 2。

这解释了很小的常量误差如何在取二次幂上界时被放大。作者在 gfx950 和 gfx942 验证了所列常量，模型端精度还取决于其他运算。

### 3.2 模型 & 技术｜[\[BugFix\]\[ROCm\] Fix vectorized FP4 loads and stores in the HIP codegen（\[BugFix\]\[ROCm\] 修复 HIP 代码生成中的向量化 FP4 加载和存储）](https://github.com/tile-ai/tilelang/pull/5298)

北京时间 2026-12-20 03:00:19｜来源类型 项目 PR｜事件状态 已合并

TileLang 修复 gfx950 上 FP4 分块复制的打包地址计算。无法证明对齐时，读取改为逐元素操作，写入则在编译期拒绝，防止改写同一字节里其他线程的元素。

这直接影响 MXFP4 权重导出。作者报告 gfx950 的这组测试全部 12 项通过。内层维度动态变化时，即便实际地址对齐，也可能无法通过静态检查。

### 3.3 模型 & 技术｜[Unpack int4 weights with one broadcast shift in int4\_gemm (#1381)（在 int4\_gemm 中用一次广播移位解包 int4 权重 (#1381)）](https://github.com/meta-pytorch/tritonbench/pull/1381)

北京时间 2026-12-20 02:25:04｜来源类型 项目 PR｜事件状态 已合并

TritonBench 的 int4_gemm 用广播移位替换两次移位和堆叠，使 Inductor 对每个打包字节的读取从两次降为一次，去掉区分奇偶位置的掩码。

在 AMD 上，这消除了阻碍合并访存的一项因素。作者报告解包结果逐位相同。文中 23%–45% 是旧实现在 M=1 时关闭缓冲区操作的对照差异，不能当作此次改动的提速。

## 四、RISC-V 核心新闻

### 4.1 重磅｜[Ruyi Firmware 20261220.1（Ruyi Firmware 20261220.1）](https://github.com/openRuyi-Project/ruyifirmware/releases/tag/20261220.1)

北京时间 2026-12-20 03:50:34｜来源类型 项目发行记录｜事件状态 预发布

openRuyi 的固件预发布包新增 K1 调试版和发行配置两套镜像。[板级指南限定为双 Rank LPDDR4X 的 Banana Pi BPI-F3，可从 eMMC boot0 或恢复用 microSD 启动，镜像包含 coreboot、OpenSBI 和 EDK2。](https://github.com/openRuyi-Project/ruyifirmware/commit/2ed38d76c1bfd276b0eb664e8e6081f1b92e83e0)

BPI-F3 用户可以从可移除介质启动恢复环境，再评估板载存储上的启动路径。预发布版只适用于接受开发签名密钥的相应板卡，不能推及所有 K1 设备。

### 4.2 模型 & 技术｜[\[PATCH v2\] riscv: errata: use the T-Head cache operations on the C908（\[PATCH v2\] riscv：勘误：在 C908 上使用玄铁缓存操作）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107364.html)

北京时间 2026-12-19 21:36:01｜来源类型 Linux RISC-V 邮件列表｜事件状态 第二版补丁提议

C908 缓存一致性补丁第二版改为优先使用已有的玄铁缓存操作，取代第一版在 Zicbom 操作后追加同步指令的做法。作者在 SF21H8898 上测试，采用新版补丁后发送 350 万个包未观察到坏包。

原故障会让网卡发出内存里的旧内容。新版改变了非一致性 DMA 设备所用的缓存维护路径。结果来自单一平台的压力测试，补丁仍在评审。

### 4.3 模型 & 技术｜[\[BUG\] SpacemiT K1 (Orange Pi RV2): crashes and hangs with cpufreq-dt DVFS, stable with a single OPP（\[BUG\] 进迭时空 K1（Orange Pi RV2）：使用 cpufreq-dt DVFS 时崩溃和挂起，单个 OPP 下稳定）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107374.html)

北京时间 2026-12-20 02:50:54｜来源类型 Linux RISC-V 邮件列表｜事件状态 讨论新进展

讨论新进展。Orange Pi RV2 此前在多档调频时出现启动故障和运行挂起。Imre Váradi 在 4 GB 板上使用基于 Linux 7.3.5 的系统，保留默认工作点表并应用调频补丁后，12 次启动全部成功，持续负载下仍在 18.8 小时后挂起。

这次新增了固定 1228.8 MHz 的对照。与固定 1.6 GHz 一样，在 1.05 V 下均连续运行 48 小时未出错，排查重点因而转向频率切换。各组只有一次长测，结论可能只适用于这块板或该内核树。

### 4.4 模型 & 技术｜[\[PATCH RFC 00/10\] riscv: Add support for rva23（\[PATCH RFC 00/10\] riscv：增加对 rva23 的支持）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107361.html)

北京时间 2026-12-19 19:14:08｜来源类型 Linux RISC-V 邮件列表｜事件状态 讨论新进展

围绕让内核编译器直接使用目标 ISA 扩展的提案，Rani Hod 补充了非 RVA23 的 SF21H8898 实测。在玄铁 C908、Linux 6.18、GCC 15、tcrypt 1 KiB 条件下，给默认 -march 增加 Zba、Zbb、Zbs 后，SHA-224/256 的速度为原来的 1.41 倍，AES 为 1.01 倍。

即使内核已有手写优化，编译器生成的其他代码仍可能受益，收益随工作负载而变。作者没有 RVA23 硬件，结果不能当作 RVA23 跑分。专用内核也无法在缺少这些扩展的核心上启动。

### 4.5 模型 & 技术｜[\[PATCH v4 0/4\] rtc: Add StarFive JH7110 RTC support（\[PATCH v4 0/4\] rtc：增加对 StarFive JH7110 RTC 的支持）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107368.html)

北京时间 2026-12-19 23:56:50｜来源类型 Linux RISC-V 邮件列表｜事件状态 第四版补丁提议

JH7110 常开域 RTC 驱动第四版改变了复位后的处理方式。发现计数器已停时，驱动会报告时间无效，直到重新设时。此前重启计数器会把重启耗时丢掉。

在 VisionFive 2 v1.3B 上，作者验证了热重启和冷上电后都能识别无效时间，系统可以据此重新校时。计数器使能位由复位逻辑还是启动固件清除仍未确定。

### 4.6 工具 & 产品｜[opencv-python-headless-v5.1.0.95（opencv-python-headless-v5.1.0.95）](https://github.com/riseproject-dev/python-wheels/releases/tag/opencv-python-headless-v5.1.0.95-20261219204054)

北京时间 2026-12-20 04:41:00｜来源类型 项目发行记录｜事件状态 架构包已发布

RISE 发布 opencv-python-headless 5.1.0.95 的 riscv64 wheel，文件标签为 cp311-abi3 和 manylinux_2_39_riscv64。

无桌面环境的视觉预处理服务有了对应的预编译包。目标系统仍须满足 Python ABI 和系统库要求，文件标签不能证明特定板卡的硬件加速可用。

### 4.7 工具 & 产品｜[LILYGO T-CAN485 C5 – An ESP32-C5 board with CAN Bus, RS485, Ethernet, digital and analog inputs（LILYGO T-CAN485 C5 – 一款带 CAN 总线、RS485、以太网、数字和模拟输入的 ESP32-C5 开发板）](https://www.cnx-software.com/2026/12/19/lilygo-t-can485-c5-an-esp32-c5-board-with-can-bus-rs485-ethernet-digital-and-analog-inputs/)

北京时间 2026-12-19 11:53:50｜来源类型 专业媒体｜事件状态 板卡技术报道

据 CNX Software 报道，T-CAN485 C5 以带 RISC-V 内核的 ESP32-C5 为主控，通过 W5500 接入百兆以太网，同时提供 CAN、RS485、数字和模拟输入。

ESP-IDF 示例覆盖总线、网络和采样，便于把现场设备和网络接到同一块板上。报道指出，厂商列出了多种开发平台，但当时公开的说明和样例仅覆盖 ESP-IDF。

### 4.8 模型 & 技术｜[\[should rebase & merge\] cherry-pick v2 TLB pf & multihit（\[应变基并合并\] 拣选 v2 的 TLB 页故障与多重命中改动）](https://github.com/OpenXiangShan/XiangShan/pull/6953)

北京时间 2026-12-19 14:42:25｜来源类型 项目 PR｜事件状态 已合入 kunminghu-v3

香山把 v2 的四项改动移植到 kunminghu-v3 分支。页表遍历器清理一级命中后的残留状态，二级 TLB 停止缓存页故障页表项，一级 TLB 可刷新故障项，并在多重命中时使冲突项失效、返回未命中。

验证 v3 时需要重新覆盖故障页恢复和多重命中的行为。这些逻辑来自 v2，本次变化是 v3 分支接入。

### 4.9 模型 & 技术｜[config(xsai): inherit KMHv2 for matrix REF（config(xsai)：矩阵 REF 继承 KMHv2）](https://github.com/OpenXiangShan/NEMU/pull/1363)

北京时间 2026-12-19 22:10:10｜来源类型 项目 PR｜事件状态 已合并

香山 NEMU 将多项矩阵差分测试配置的基础层从 KMHv3 切到 KMHv2，最小参考配置也改用 v2 的 REF 层并启用 RV_SSTATUS_MS。

复现矩阵指令差分结果时，需要记录所用参考配置，避免把基线差异当成处理器错误。此次变更针对矩阵相关配置，不能推及全部 NEMU 目标。

### 4.10 模型 & 技术｜[rtl: add DTI-ATS request bypass and refactor cache and SRAM integration（rtl：增加 DTI-ATS 请求旁路并重构缓存和 SRAM 集成）](https://github.com/OpenXiangShan/OpenIOMMU/pull/21)

北京时间 2026-12-19 12:23:27｜来源类型 项目 PR｜事件状态 已合并

香山 OpenIOMMU 在 ATD 中增加 DTI-ATS 地址翻译请求旁路，为多种缓存配置独立的 SRAM 封装。缓存和 AXI 监视器默认使用 RTL 存储模型。

仿真环境可以直接使用默认模型，FPGA 和 ASIC 实现可显式覆盖。合入说明没有给出旁路对时延或面积的量化影响。

### 4.11 模型 & 技术｜[feat(manifest): register VSLAM and Mapping（feat(manifest)：注册 VSLAM 和 Mapping）](https://github.com/spacemit-robotics/manifest/pull/36)

北京时间 2026-12-19 16:03:32｜来源类型 项目 PR｜事件状态 已合并

进迭时空 Robot SDK 的默认清单新增两个 SLAM 仓库，项目数由 82 个增至 84 个。原有 ROS 2 应用的同步路径保持不变。

开发者可以按固定目录同步定位和建图组件，作者已验证定向同步。作者检查时两仓的 main 分支只有许可证，尚未验证全量同步和板端构建。

## 五、AI 业界重磅

### 5.1 深度洞见｜[Deepfake Detection Tech Rises Under California AI Law（加州 AI 法律下的深度伪造检测技术兴起）](https://spectrum.ieee.org/california-deepfake-law)

北京时间 2026-12-19 22:00:01｜来源类型 专业媒体｜事件状态 技术采访报道

IEEE Spectrum 采访了测试内容来源标记的研究人员。加州大学伯克利分校的 David Evan Harris 发现，一款相机的 RAW 文件经 Lightroom 转成 JPEG 后，LinkedIn 无法再识别原有的 C2PA 凭证。部分 Pixel 手机生成的 JPEG 也带有不准确的来源信息。

从采集、编辑到平台显示，任何一步都可能影响用户最终看到的来源标记。只检查原始文件会漏掉转码环节的问题。报道列举的是特定设备和软件的测试个案，缺少标记本身不足以证明内容由 AI 生成。

### 5.2 融资 & 商业｜[前瞻“2027年IT趋势”：AI核心产业规模将达2.1万亿元](https://m.21jingji.com/article/20261219/herald/23f9c2755d6a14d70ae1f2990a27a9aa.html)

北京时间 2026-12-19 17:00:07｜来源类型 财经媒体｜事件状态 机构预测报道

据《21世纪经济报道》对赛迪顾问年度趋势发布会的报道，赛迪预计 2027 年中国人工智能核心产业规模约为 2.1 万亿元。其中，大模型服务占 24%，智能体应用占 12%，具身智能整机及服务占 10%。

分析师预计，推理调用量、企业采购和按效果付费将共同带动增长。对部署团队而言，持续服务成本会影响按效果计价的可行性。这些数字是机构预测。报道另列的智能体市场规模采用独立统计口径，不能用上述占比直接换算。

## 六、总结与趋势观察

- **本期 MLIR 工具展示了变换过程，两项降级改动涉及内存布局。** MLIR Pass Lens 和 MLIRViz 分别提供数据流和快照对比（2.3、2.4）。XeGPU 通过转置视图保留列主序语义（2.5），SPIR-V 则拒绝会忽略步长的复制转换（2.6）。两例都说明仅比较张量形状可能漏掉问题。

- **同一架构上的软件支持，交付状态各不相同。** RISE 的 torch 新版本已进入构建配方（1.8），OpenCV 已有带 ABI 标签的 wheel（4.6）。进迭时空的 SLAM 仓库虽然可以同步，板端构建仍待验证（4.11）。

## 附录：信源说明

- 项目发行记录、代码与板级文档来自 PyTorch、ExecuTorch、FBGEMM、LLVM、XLA、TileLang、TritonBench、RISE、openRuyi、香山与进迭时空。分支合入和预发布状态只适用于相应版本。
- LLVM Discourse 和 Linux RISC-V 邮件列表提供设计讨论与验证记录。性能及稳定性数字限于原作者报告的硬件、构建参数和负载。
- CNX Software、IEEE Spectrum 和《21世纪经济报道》分别提供板卡资料、技术采访和产业报道。市场预测采用受访机构的口径。

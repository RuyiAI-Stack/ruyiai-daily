# Codex 技术情报每日动态（2026-12-19）

调研窗口为北京时间 2026-12-18 06:34:15 至 2026-12-19 06:00:36.799030，左开右闭。  
覆盖方向包括 PyTorch 生态、LLVM/MLIR、Triton & TileLang、RISC-V 软硬件和 AI 业界。  
信息口径以原始公告、技术讨论、发行记录及代码合入时间为准。测试数据来自各项目或作者披露的环境。

## 今日要闻

- [openKylin 公布 RISC-V 主机驱动 Wormhole n150 的双平台验证，K3 已跑通 Qwen2.5 推理。](https://www.openkylin.top/news/4276-cn.html)
- [ONNX 1.24.0 将算子集升至 29，新增分组矩阵乘和打包反量化等八个算子，IR 仍为 14。](https://github.com/onnx/onnx/releases/tag/v1.24.0)
- [OpenAI 为 GPT‑Live‑1.2 开放全双工视频，API 可在语音交互中接收实时画面。](https://openai.com/index/introducing-gpt-live-1-2)
- [PyTorch 和 vLLM 镜像已上架 Hugging Face 的 Xet 容器仓库，可跨镜像层复用相同数据块。](https://pytorch.org/blog/pytorch-and-vllm-partner-with-hugging-face-on-xet-optimized-container-images/)
- [Google 开始推送 Gemini Helium，公布与 Hydrogen 对照的输出 token 用量。](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/)
- [Ruyi Firmware 20261219 预发布，K3 CoM260 IFX 与 Pico ITX 可共用镜像，由 EEPROM 选择设备树。](https://github.com/openRuyi-Project/ruyifirmware/releases/tag/20261219)
- [Dynamo 1.8.0 支持把推理引擎与调度组件拆到同一 Pod 的不同容器中。](https://developer.nvidia.com/blog/run-any-inference-engine-in-its-own-container-with-a-more-modular-dynamo/)
- [进迭时空 llama.cpp v0.2.7 支持 Qwen4，公布了 K3 上预填充与解码的分项数据。](https://github.com/spacemit-com/llama.cpp/releases/tag/v0.2.7)

## 今日索引

- **一、PyTorch 生态核心动态**　PyTorch 与 vLLM 开放 Xet 镜像，Inductor 修正归约分块，ExecuTorch 增加视频输入。
- **二、LLVM/MLIR 最新进展**　IREE 导入 .pt2，Linalg 更新掩码处理，RISC-V 后端修正向量窄化误差。
- **三、Triton & TileLang 技术动态**　Gluon 开放同步栅栏，AMD 扩展访存检查，Intel 调整矩阵行距约束。
- **四、RISC-V 核心新闻**　openKylin 验证 Wormhole 推理，K3 增加固件与模型支持，香山扩展向量仿真和矩阵验证。
- **五、AI 业界重磅**　ONNX 进入算子集 29，Gemini Helium 与 GPT‑Live‑1.2 发布，Dynamo 支持独立引擎容器。

## 一、PyTorch 生态核心动态

### 1.1 重磅｜[PyTorch and vLLM partner with Hugging Face on Xet-optimized container images（PyTorch 和 vLLM 与 Hugging Face 合作推出经 Xet 优化的容器镜像）](https://pytorch.org/blog/pytorch-and-vllm-partner-with-hugging-face-on-xet-optimized-container-images/)

北京时间 2026-12-19 02:57:04｜来源类型 官方博客｜事件状态 镜像已开放

cr.hf.co 已提供 PyTorch 每夜构建、CI 和 CD 镜像，以及 vLLM 正式版和每夜构建镜像。Xet 按内容切分镜像层，重建一层时可复用其中没变的数据块。

频繁切换 CUDA 环境和框架版本时，可以减少重复传输。镜像目前从 Docker Hub 和 GHCR 复制。本地块缓存仍属实验功能，默认关闭。

### 1.2 模型 & 技术｜[Capturing a Diffusion Trajectory in a CUDA Graph Inside a Running Speech Service（在运行中的语音服务内用 CUDA Graph 捕获扩散轨迹）](https://pytorch.org/blog/capturing-a-diffusion-trajectory-in-a-cuda-graph-inside-a-running-speech-service/)

北京时间 2026-12-19 05:55:35｜来源类型 官方博客｜事件状态 服务实测已公开

Diffio 将初始噪声采样留在图外，用私有缓冲区重放确定性去噪步骤。在单张 RTX PRO 6000 Blackwell 上，处理一分钟输入的请求中位耗时从 16.445 秒降至 12.916 秒，232 段评测音频的解码样本与基线一致。

这个案例展示了多线程服务怎样隔离图输入，同时检验重放前后的音频结果。测试使用 PyTorch 2.9 和 CUDA 12.8，约 21% 的降幅只对应所测模型与输入。

### 1.3 深度洞见｜[Direction for rotary positional embeddings in torch.nn (#149534): standalone function vs. opt-in MHA hook（torch.nn 中旋转位置嵌入的方向（#149534）：独立函数还是可选的 MHA 钩子）](https://dev-discuss.pytorch.org/t/3534/2)

北京时间 2026-12-18 12:45:15｜来源类型 技术社区｜事件状态 讨论新进展

原提案比较独立的交错布局 rotary_embedding 与在多头注意力和 Transformer 层中按需启用 use_rotary 两条路径。noahjackson 建议先约定独立算子的布局、缓存精度、位置偏移和反向行为，再让 MHA 按需调用。

先统一缓存扩容和低精度语义，模型导入器就能围绕同一算子实现转换。这是社区建议，torch.nn 维护者尚未据此确定接口。

### 1.4 模型 & 技术｜[Add NVFP4 support to tensor quantization APIs (#208182)（为张量量化 API 增加 NVFP4 支持（#208182））](https://github.com/pytorch/pytorch/commit/a5ca97e9050dce3d24dd3692e6b2e33f2b394f5f)

北京时间 2026-12-19 01:55:58｜来源类型 主干提交｜事件状态 已进入主干

quantize_tensor 和 quantize_tensor_dual 新增 precalculated_scale 参数接收外层尺度，内层分块尺度可用 NVFP4_E4M3_RN 计算。[同系列提交给出了 NVFP4 转换的参考输入输出。](https://github.com/pytorch/pytorch/commit/adddc4616e7c4bf3bcd812231c04cb14bdba6745)

量化工具可以分别控制两级缩放，便于后端核对编码。当前只覆盖部分 NVFP4 路径，尚不含随机舍入等变体。

### 1.5 模型 & 技术｜[\[inductor\] Reject tilings that move the reduction into pointwise dims (#210119)（\[inductor\] 拒绝把归约移入逐点维度的分块方案（#210119））](https://github.com/pytorch/pytorch/commit/bb2e6a2a837a321325d99b35539c9077e37c6339)

北京时间 2026-12-19 04:21:35｜来源类型 主干提交｜事件状态 已进入主干

同时打开 tile_reductions、关闭 coalesce_tiling_analysis 时，Inductor 可能把 softmax、RMSNorm 的行归约当作逐点计算。现在归约分块的元素数乘积不匹配时会退回默认分块。

这能避免内核成功编译却返回错误数值。复现依赖上述选项组合，两者任一保留默认值时未复现。

### 1.6 模型 & 技术｜[\[executorch\] Muse Glimmer 1.5: model, video input, serving and Native export updates（\[executorch\] Muse Glimmer 1.5：模型、视频输入、服务和 Native 导出更新）](https://github.com/pytorch/executorch/pull/27071)

北京时间 2026-12-19 05:23:17｜来源类型 项目 PR｜事件状态 已合并

ExecuTorch 为图像和视频共用视觉编码器，并将官方 INT4、NVFP4 检查点转换成导出器接受的 TorchAO 格式。批处理 HTTP 服务可异步解码内嵌 MP4。

模型权重、视频预处理与 Native 导出可以串成同一条部署路径。CUDA 端只覆盖受限的 H.264 输入，服务还设有像素预算。

### 1.7 模型 & 技术｜[\[spmd\] Fix doubled TP gradients for attention\_norm and eh\_proj when SP is disabled（\[spmd\] 修复关闭 SP 时 attention\_norm 和 eh\_proj 的 TP 梯度翻倍问题）](https://github.com/pytorch/torchtitan/pull/6888)

北京时间 2026-12-18 12:55:09｜来源类型 项目 PR｜事件状态 已合并

TorchTitan 修正了关闭序列并行时两类参数在张量并行轴上的分片标记。此前 TP 为 2 时，对应梯度可能变成两倍。

作者在 Qwen3.5 和 DeepSeek V3 上核对了单进程参考梯度，可据此排查切换并行策略后的训练偏差。验证范围限于所测模型和并行配置。

## 二、LLVM/MLIR 最新进展

### 2.1 模型 & 技术｜[firtool-1.166.1（firtool-1.166.1）](https://github.com/llvm/circt/releases/tag/firtool-1.166.1)

北京时间 2026-12-18 23:01:17｜来源类型 项目发行记录｜事件状态 正式版已发布

CIRCT 的 CombToSynth 现在用对数级桶形移位器降低宽位移操作，HWToBTOR2 分别将 ModS 和 ModU 输出为 srem 和 urem。

这会改变宽移位电路的生成结构和余数运算的形式化表示。发行说明没有给出综合后面积或时序收益。

### 2.2 模型 & 技术｜[Growing an LLDB Language Plugin API（发展 LLDB 语言插件 API）](https://discourse.llvm.org/t/92504/11)

北京时间 2026-12-19 05:21:13｜来源类型 技术社区｜事件状态 讨论新进展

原方案希望把 Swift 等语言插件从 LLDB 内部接口中拆出，在 SBAPI 与 lldb_private 之间提供兼容期有限的接口。adrian.prantl 报告第一步已完成，Swift 插件可以构建为共享库。

语言插件可以先独立构建，再逐步缩小对调试器内部实现的依赖。下一步仍需私有库转接接口，跨版本兼容性尚无保证。

### 2.3 深度洞见｜[\[LoopIdiom\] Should loop-idiom skip memcpy formation when the trip count has upperbound?（\[LoopIdiom\] 当循环次数有上界时，loop-idiom 是否应跳过生成 memcpy？）](https://discourse.llvm.org/t/92963/11)

北京时间 2026-12-18 18:46:12｜来源类型 技术社区｜事件状态 讨论新进展

原讨论关注有界短循环被识别为 memcpy 后，展开优化可能失去机会。osa1 提出用内联内存内建函数保留原循环的内联性质，已写出原型。

很短的复制可能因额外函数调用而变慢，保留内联约束会影响优化器的选择。原型还未跑基准，讨论中的 1% 至 2% 收益来自另一项改动。

### 2.4 模型 & 技术｜[\[Integrations\] Add IREE importer for torch models（\[Integrations\] 为 torch 模型添加 IREE 导入器）](https://github.com/iree-org/iree/pull/25337)

北京时间 2026-12-18 16:27:02｜来源类型 项目 PR｜事件状态 已合并

IREE 基于 Turbine 引入 torch.export 导入路径。iree-import-torch 能读入 .pt2，同一模块的多个程序可共享权重。分解后再外置参数，使 TorchAO 量化权重以 int8 数据和尺度保存。[配套的 iree-model 命令行工具支持模型导入、编译和查看剖析结果。](https://github.com/iree-org/iree/pull/25490)

这为排查模型从 PyTorch 到 IREE 的权重表示和状态共享问题提供了明确边界。这条路径不包含 Turbine 的过程式跟踪或设备亲和性接口。

### 2.5 模型 & 技术｜[\[RISCV\] Avoid double rounding in vector i64 -> bf16 conversions（\[RISCV\] 避免向量 i64 -> bf16 转换中的双重舍入）](https://github.com/llvm/llvm-project/pull/251399)

北京时间 2026-12-18 11:03:41｜来源类型 项目 PR｜事件状态 已合并

原路径先把 i64 向量转成 f32，再转成 bf16，部分输入会偏差一个末位单位。有 f64 向量能力时，后端改为先合成向奇数舍入的 i64 到 f64 转换，再复用窄化路径。

这可消除大整数转低精度向量时由中间格式引入的误差。不覆盖缺少 f64 向量的目标、标量及严格浮点转换。

### 2.6 模型 & 技术｜[\[mlir\]\[linalg\] Make \`vectorizeCopy\` use masks instead of \`in\_bounds\`（\[mlir\]\[linalg\] 让 \`vectorizeCopy\` 使用掩码代替 \`in\_bounds\`）](https://github.com/llvm/llvm-project/pull/253829)

北京时间 2026-12-18 23:57:48｜来源类型 项目 PR｜事件状态 已合并

Linalg 的拷贝向量化改用能按需生成掩码的向量读写构造函数，在边界处显式表达有效元素。[LinalgCopyVTRForwardingPattern 也改用掩码。](https://github.com/llvm/llvm-project/pull/253838)

下游变换能保留不完整向量块的访问条件。具体生成的访存指令仍取决于目标后端。

### 2.7 模型 & 技术｜[\[RISCV\]\[GISel\] Support scalable vector select in the IRTranslator（\[RISCV\]\[GISel\] 在 IRTranslator 中支持可伸缩向量选择）](https://github.com/llvm/llvm-project/pull/253786)

北京时间 2026-12-18 17:46:25｜来源类型 项目 PR｜事件状态 已合并

IRTranslator 放行由向量掩码控制的整数和浮点可伸缩向量选择，可经现有模式选为 vmerge.vvm。

新增 RV32、RV64 用例的输出与 SelectionDAG 一致，GlobalISel 可处理更多 RVV 路径。被选值本身是掩码向量，或条件是标量时仍回退到 SelectionDAG。

### 2.8 工具 & 产品｜[Add RunONNXModelJava: run --EmitJNI models like RunONNXModel.py, without numpy（添加 RunONNXModelJava：像 RunONNXModel.py 一样运行 --EmitJNI 模型，无需 numpy）](https://github.com/onnx/onnx-mlir/pull/3775)

北京时间 2026-12-18 22:18:58｜来源类型 项目 PR｜事件状态 已合并

ONNX-MLIR 新增 Java 工具，能为 --EmitJNI 生成的 JAR 构造随机输入并计时，沿用 Python 工具的参数名和输入规则。

只有 JVM 和模型 Java 运行库的部署环境也能做执行检查。随机输入计时不能替代真实业务数据的精度验证。

## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[\[Gluon\]\[NVIDIA\] Expose shared-memory sync\_restrict fences（\[Gluon\]\[NVIDIA\] 开放共享内存 sync\_restrict 栅栏）](https://github.com/triton-lang/triton/pull/13326)

北京时间 2026-12-19 00:56:03｜来源类型 项目 PR｜事件状态 已合并

Gluon 为 Hopper、Blackwell 和 Rubin 暴露 fence_sync_restrict。多个 warp 写入共享块、单个线程发出就绪信号时，编译器会在信号前后协调块内访存顺序。

内核可以更精确地表达共享数据的生产与消费顺序，同时允许无关全局读取通过。一般形式需要 SM90 和 PTX 8.6，非累积的 async_release_read 需要 PTX 9.4。

### 3.2 模型 & 技术｜[\[AMD\]\[GSan\] expand support to buffer ops and direct async copies（\[AMD\]\[GSan\] 将支持扩展到缓冲区操作和直接异步复制）](https://github.com/triton-lang/triton/pull/13307)

北京时间 2026-12-19 03:54:40｜来源类型 项目 PR｜事件状态 已合并

gfx1250 上的 GSan 现在能重建缓冲区访问的全局地址和掩码，为读写、原子操作及直接异步复制插入检查。硬件会丢弃的越界元素不计入访问。

启用缓冲区优化后仍可定位竞争，减少无效通道引起的误报。变更针对 gfx1250，不能推及所有 AMD 设备。

### 3.3 模型 & 技术｜[\[BACKEND\] Improve the matrix stride alignment check based on GPU ARCH.（\[BACKEND\] 根据 GPU 架构改进矩阵步幅对齐检查。）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9198)

北京时间 2026-12-18 12:27:54｜来源类型 项目 PR｜事件状态 已合并

Intel XPU 后端按目标判断二维块访问的行距对齐。CRI 可用 4 字节，其他目标默认仍为 16 字节。5080 字节的行距因此可在 CRI 上免填充。[配套改动在无法证明打包坐标对齐时退回普通读写，避免取错元素。](https://github.com/intel/intel-xpu-backend-for-triton/pull/9296)

可避免部分矩阵布局为适配块访存而增加填充。主机端 TensorDescriptor 仍要求 16 字节步幅对齐。

### 3.4 模型 & 技术｜[\[tritongpu\] fix crash when an accumulator reset sits outside the loop（\[tritongpu\] 修复累加器重置位于循环外时的崩溃）](https://github.com/triton-lang/triton/pull/13323)

北京时间 2026-12-18 22:39:11｜来源类型 项目 PR｜事件状态 已合并

在 SM100 上，循环不变条件可能让优化器把 tl.dot 的累加器清零移到循环外。现在只把循环体内的重置转换成 MMA 的累加标志，外提值保留为初值。

这消除了合法循环变换触发编译断言的一条路径。作者用 B200 复现程序和 MLIR 用例验证，未报告吞吐变化。

### 3.5 模型 & 技术｜[Launch one program per output block in the 2-D triton\_sum kernels（在二维 triton\_sum 内核中为每个输出块启动一个程序实例）](https://github.com/meta-pytorch/tritonbench/pull/1379)

北京时间 2026-12-19 01:48:40｜来源类型 项目 PR｜事件状态 已合并

TritonBench 改为按非归约维的输出块数启动程序。原示例启动 8192 个实例，只有 32 个写出结果，其余实例仍遍历归约维。

在 AMD 上，无效实例的越界缓冲区加载会扭曲对两种访存路径的比较。此前关闭缓冲区操作所得的优势不能直接解释为有效计算加速。

### 3.6 模型 & 技术｜[Fix xsmtvdot feature name and stale imports in examples（修正 xsmtvdot 特性名和示例中的过时导入）](https://github.com/spacemit-com/spine-triton/pull/38)

北京时间 2026-12-18 11:19:30｜来源类型 项目 PR｜事件状态 已合并

进迭时空 spine-triton 修正传给 LLVM 的扩展名。作者在运行 Bianbu 2.1.1 的 Milk-V Jupiter 上确认，目标文件的 ISA 属性已包含 xsmtvdot1p0，11 个示例文件可导入。

K1 用户能区分 LLVM 忽略目标特性与算子本身的错误。所测 9 个内核的指令没有改变。示例测试仍有 7 项失败，包括 softmax 输出为零。

## 四、RISC-V 核心新闻

### 4.1 重磅｜[openKylin RISC-V AI 算力生态再扩容！成功适配Tenstorrent Wormhole AI 加速卡](https://www.openkylin.top/news/4276-cn.html)

北京时间 2026-12-18 09:19:56｜来源类型 社区官方公告｜事件状态 双平台验证已公布

openKylin 在超睿 UR-DP1000 和进迭时空 K3 上验证了 Wormhole n150 的设备识别和推理。K3 搭配 n150 跑通 Qwen2.5-1.5B-Instruct。UR-DP1000 上的 add、matmul、exp 和 softmax 结果与 x86_64 逐位一致。

这条路径把 RISC-V 主机上的 tt-metal 构建、加速卡驱动与模型推理连在了一起。n300 只确认双芯片识别。主机支持仍属实验性，K3 快调度的缓存一致性修复还在上游评审中。

### 4.2 模型 & 技术｜[v0.2.7（v0.2.7）](https://github.com/spacemit-com/llama.cpp/releases/tag/v0.2.7)

北京时间 2026-12-18 16:43:24｜来源类型 项目发行记录｜事件状态 正式版已发布

进迭时空的 llama.cpp 分支新增 Qwen4 支持。K3 使用 IME2、Spine Runtime 0.7.5 和 8 线程运行 Qwen4-35B-A3B Q4_K_S，1024 上下文下微批从 128 调到 512，预填充从 85.36 提至 90.91 token/s，TG128 解码均为 7.59 token/s。

在该配置下，增大微批的收益集中在预填充阶段。各配置仅在预热后测一次，不含加载和预热时间。

### 4.3 模型 & 技术｜[\[PATCH\] riscv: errata: wait for cache operations on the T-Head C908（\[PATCH\] riscv：勘误：在玄铁 C908 上等待缓存操作完成）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107355.html)

北京时间 2026-12-19 03:46:13｜来源类型 Linux RISC-V 邮件列表｜事件状态 补丁提议

补丁作者报告，C908 执行 Zicbom 缓存清理后，即便经过 fence，设备也可能读到旧内存内容。在 Siflower SF21H8898 发包测试中，未加额外同步时 340 万包有 23 包异常，补丁加入 th.sync.s 后 290 万包未见异常。

问题涉及非缓存一致性设备读取 DMA 数据的时序，可能使报文夹带旧数据。这是单个平台的补丁测试，尚不能保证其他平台或负载下完全消除问题。

### 4.4 模型 & 技术｜[\[PATCH\] KVM: riscv: Preserve lower-level G-stage tables on huge-page mappings（\[PATCH\] KVM：riscv：在大页映射时保留下级 G 阶段页表）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107334.html)

北京时间 2026-12-18 23:55:07｜来源类型 Linux RISC-V 邮件列表｜事件状态 补丁提议

提案要求保留原始故障客户机物理地址，按查到的页表层级限制映射大小。原逻辑可能覆盖非叶表项，或在关闭脏页记录后更新错误的 4 KiB 页。

前者可能泄漏下级页表，后者可能使虚拟 CPU 在同一指令重复触发异常。邮件给出修正方案，尚未确认进入稳定内核。

### 4.5 模型 & 技术｜[\[PATCH 0/2\] Add CAN support for SpacemiT K3（\[PATCH 0/2\] 为进迭时空 K3 增加 CAN 支持）](https://lists.infradead.org/pipermail/linux-riscv/2026-December/107339.html)

北京时间 2026-12-19 01:38:46｜来源类型 Linux RISC-V 邮件列表｜事件状态 补丁提议

补丁系列描述 K3 应用处理器侧的五个 FlexCAN 控制器。作者在基于 Linux 7.4-rc1 的测试内核上逐口进行内部回环，每口分别通过 100 帧经典 CAN、100 帧无 BRS 和 100 帧带 BRS 的 CAN FD 测试。

这给出了验证设备树、中断和驱动配合的实板基线。测试没有接外部总线，也不涉及 RCPU 一侧的控制器。

### 4.6 模型 & 技术｜[K3上该如何使用输入输出类型为bf16 x bf16 -> fp32的smt.vfwmadot指令？](https://forum.spacemit.com/t/1798/6)

北京时间 2026-12-18 22:30:38｜来源类型 技术社区｜事件状态 讨论新进展

针对 K3 的 BF16 矩阵点积配置问题，figual 修改 OpenSBI，在八个 A100 核上读回 CSR 0x7c1，确认配置保持到 Linux 运行期。8×8 常量矩阵输入位模式 0x3f80 时，smt.vfwmadot 得到 28.125，按 BF16 预期应为 8。

这组数据表明，仅凭 CSR 回读值无法确认内核实际采用的浮点格式。实测与 FP16 解释一致，寄存器含义和其他初始化条件仍待厂商确认。

### 4.7 工具 & 产品｜[Ruyi Firmware 20261219（Ruyi 固件 20261219）](https://github.com/openRuyi-Project/ruyifirmware/releases/tag/20261219)

北京时间 2026-12-19 00:41:12｜来源类型 项目发行记录｜事件状态 预发布

Ruyi Firmware 为 K3 CoM260 IFX 和 Pico ITX 提供同一镜像。启动时读取模组 EEPROM 选择设备树，固件更新时核对镜像是否包含对应设备树。CoM260 IFX 可通过下载口使用 USB Fastboot。

共用镜像减少了分板维护工作，系统信息与 Fastboot 都能显示识别到的板型。EEPROM 读取失败或记录损坏时默认使用 Pico ITX 配置。本次为预发布。

### 4.8 工具 & 产品｜[RuyiSDK 双周进展汇报 第 083 期 : \`ruyi install\` 支持 XDG 桌面集成了,libmvec/LLVM/OpenJDK 多点推进](https://ruyisdk.cn/t/2980)

北京时间 2026-12-18 16:21:20｜来源类型 技术社区｜事件状态 双周进展已公布

RuyiSDK 通报 ruyi install 可随图形软件安装、更新和移除 XDG 启动器与图标。手工改动过的集成文件会触发差异提示。报告还披露 RISE-CI 将 12 种配置的 196 条新增失败追到同一项汇编检查，发现 RV64 向量栈帧回溯偏差 16 字节。

前者简化桌面启动，后者为定位跨配置失败提供了共同的复现线索。报告所述 0.56.0 仍是测试版本，栈帧偏差还在跟踪。

### 4.9 工具 & 产品｜[M5Stamp Stamp-C6 – A tiny ESP32-C6 USB-C IoT board with 8MB flash, up to 18x GPIO pins, battery support（M5Stamp Stamp-C6 – 一款配备 8MB 闪存、最多 18 个 GPIO 引脚并支持电池的微型 ESP32-C6 USB-C 物联网板）](https://www.cnx-software.com/2026/12/18/m5stamp-stamp-c6-a-tiny-esp32-c6-usb-c-iot-board-with-8mb-flash-up-to-18x-gpio-pins-battery-support/)

北京时间 2026-12-18 17:53:22｜来源类型 专业媒体｜事件状态 产品报道已发布

CNX Software 报道，这块 18 × 17.6 毫米的板卡采用 ESP32-C6，集成 2.4 GHz Wi-Fi 6、蓝牙低功耗和 802.15.4，可通过 FPC 扩展外设。

小型传感节点可以在同一板上使用多种无线协议。Wi-Fi 仅覆盖 2.4 GHz。报道列出 Arduino 资料，未确认 UIFlow2 支持。

### 4.10 模型 & 技术｜[Specify zero-extension for Zvbc scalar operands（明确规定 Zvbc 标量操作数的零扩展）](https://github.com/riscv/riscv-isa-manual/pull/3646)

北京时间 2026-12-18 08:12:53｜来源类型 项目 PR｜事件状态 已合并

ISA 手册补明 vclmul.vx 和 vclmulh.vx 的例外规则。XLEN 小于 SEW 时，rs1 应零扩展。以向量元素 1 和标量 0x80000000 为例，低半乘积高位应补零。

这为 RV32 模型和向量密码扩展测试提供了一致的判定依据。本次文字与已有伪代码对齐，不能推断各模拟器都已修正。

### 4.11 模型 & 技术｜[Add ACT configuration for Rocket with the Saturn vector unit and the H extension（为带 Saturn 向量单元和 H 扩展的 Rocket 添加 ACT 配置）](https://github.com/riscv/riscv-arch-test/pull/2652)

北京时间 2026-12-19 03:18:00｜来源类型 项目 PR｜事件状态 已合并

架构测试增加 rocket-saturn-rv64gcvh 目标，在 Chipyard 1.14.0 和 Verilator 上组合 VLEN 128 的 Saturn 向量单元与 H 扩展。

同一仿真目标可检查向量状态初始化和虚拟化相关行为。Rocket 没有实现 time 和 htimedelta，测试需模拟时间读取，部分用例仍受限。

### 4.12 模型 & 技术｜[fix(lsu): nuke Load S1 from cross-16B store head（fix(lsu)：从跨 16B 存储的首段撤销 Load S1）](https://github.com/OpenXiangShan/XiangShan/pull/6388)

北京时间 2026-12-18 11:59:33｜来源类型 项目 PR｜事件状态 已合并

香山昆明湖 v3 分支修复了一种读到旧数据的时序。存储跨越 16 字节边界时，尾段地址尚未有效，紧随其后的重叠加载可能既收不到转发数据，也没被撤销。现在存储首段在 S2 发出专用请求，撤销受影响的 S1 加载。

这项改动补上了拆分存储和后续加载之间的冲突检测。变更针对该分支的 RTL，未提供已交付芯片的受影响范围。

### 4.13 模型 & 技术｜[feat(cpu-o3): Execute vset out of order and fix RVV handling（feat(cpu-o3)：乱序执行 vset 并修复 RVV 处理）](https://github.com/OpenXiangShan/GEM5/pull/1478)

北京时间 2026-12-18 11:34:08｜来源类型 项目 PR｜事件状态 已合并

香山 GEM5 的 O3 模型取消向量配置指令前后的无条件串行化。解码阶段可验证立即数 VTYPE，后续指令按 VL 依赖执行。保留的 vsetvl 编码会在修改目标和向量状态前触发异常。

这改变了模拟器估算向量配置开销和检查异常顺序的方式。寄存器指定的 vsetvl 仍在提交时重定向，仿真变化不能直接换算成芯片加速。

### 4.14 模型 & 技术｜[feat(amu): verify block-scaled MMA and track scale stores（feat(amu)：验证分块缩放 MMA 并跟踪尺度存储）](https://github.com/OpenXiangShan/difftest/pull/1084)

北京时间 2026-12-19 03:10:28｜来源类型 项目 PR｜事件状态 已合并

香山 difftest 在发射矩阵乘加时同时保存两组尺度和矩阵操作数，在 CPU 模型中重现 CUTE 的归约并比较有效 FP32 结果。尺度写入也纳入存储确认跟踪。

即便后续指令复用寄存器，延迟进行的差分检查仍能取得原始尺度。这是验证链路的扩展，实际吞吐仍需独立测量。

### 4.15 模型 & 技术｜[feat(go2): share SuperMimic across control modes and smooth small-core dance（feat(go2)：在控制模式间共享 SuperMimic 并平滑小核舞蹈动作）](https://github.com/spacemit-robotics/unitree-go2/pull/12)

北京时间 2026-12-18 12:04:39｜来源类型 项目 PR｜事件状态 已合并

进迭时空 Go2 项目让导航与 AI 控制共用 SuperMimic 策略，分别接收速度指令，切换来源时清空缓存。小核舞蹈控制采用本地 PD 和 12 毫秒目标插值。

这能减少控制源切换时沿用旧速度的风险。作者在 x86_64 和 ROS 2 Jazzy 上通过八组测试，尚未在实体机器人复测，小核模式还依赖相应固件。

## 五、AI 业界重磅

### 5.1 重磅｜[v1.24.0（v1.24.0）](https://github.com/onnx/onnx/releases/tag/v1.24.0)

北京时间 2026-12-18 18:02:59｜来源类型 项目发行记录｜事件状态 正式版已发布

ONNX 将默认算子集从 28 提升到 29，IR 版本仍为 14。新增八个算子，包括 GroupedMatMul、DequantizePacked 和 GeGLU。GatherND 和 ScatterND 现在接受 int32 索引。

模型导入器需要分别核对算子集和 IR 版本，尤其是分组矩阵乘与打包量化权重。旧运行时即使能读取 IR 14，也可能缺少新版算子的实现。

### 5.2 重磅｜[Introducing Gemini Helium（推出 Gemini Helium）](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/)

北京时间 2026-12-19 00:00:00｜来源类型 官方博客｜事件状态 开始推送

Google 开始向 Gemini API、AI Studio 和 Gemini 应用等入口推送 Helium。按 Google 的评测，默认思考档达到 Hydrogen 的最高智能评分，输出 token 用量减少超过 40%。

高频多步任务可在相同评分目标下减少生成量。比较采用厂商指定的思考档与评测，不能把 token 降幅直接换算成业务成本降幅。

### 5.3 重磅｜[Introducing GPT‑Live‑1.2 with full-duplex video（推出支持全双工视频的 GPT‑Live‑1.2）](https://openai.com/index/introducing-gpt-live-1-2)

北京时间 2026-12-18 16:00:00｜来源类型 官方博客｜事件状态 已发布

GPT‑Live‑1.2 支持在语音对话中同时听、说和处理实时视频。OpenAI API 开放视频输入，ChatGPT 的 Plus、Pro、Business 和 Enterprise 用户可在 iOS 和 Android 共享实时画面或屏幕。

开发者可让语音助手在对话过程中持续获得变化中的视觉上下文。Free 和 Go 的默认语音模型是 GPT‑Live‑1.2 Quip，不能据此推断这些套餐有相同的视频权限。

### 5.4 模型 & 技术｜[Run Any Inference Engine in Its Own Container with a More Modular Dynamo（借助模块化程度更高的 Dynamo 在独立容器中运行任意推理引擎）](https://developer.nvidia.com/blog/run-any-inference-engine-in-its-own-container-with-a-more-modular-dynamo/)

北京时间 2026-12-19 01:00:00｜来源类型 官方博客｜事件状态 部署方案已公布

NVIDIA 介绍 Dynamo 1.8.0 的边车部署方式。Rust 服务与 vLLM、SGLang 或 TensorRT-LLM 运行在同一 Kubernetes Pod 的不同容器内，通过带版本的 gRPC 接口通信。

引擎镜像和调度组件可分别升级。NVIDIA 在 GB200 NVL72 的 AgentX 高并发负载下测得，相比进程内方案，输出 token 数增加 20%。该结果取决于并发度和 CPU 资源，进程内 Python 后端仍可用。

### 5.5 模型 & 技术｜[The finest Qwen4 harness adapters: a single LoRA adapter for efficient agentic coding at every reasoning level（最出色的 Qwen4 智能体运行框架适配器：单个 LoRA 适配器在各推理级别实现高效智能体编程）](https://huggingface.co/blog/qwen4-harness-adapters)

北京时间 2026-12-18 08:00:00｜来源类型 官方博客｜事件状态 适配器与评测已公布

Hugging Face 团队冻结 Qwen4-35B-A3B 基础模型，在智能体框架内用强化学习训练一套 LoRA 权重。SWE-bench Pro Hard 上，同为 high 档时，适配版和基座的三次平均解题率均为 69.3%。

在两者以相同档位都解出的任务上，适配版在 SWE-bench Pro 每次成功尝试少用 19% 至 33% 的输出 token。节省比例来自配对成功样本，无法据此推算所有失败重试的开销。

### 5.6 模型 & 技术｜[Arabic ASR with NVIDIA Nemotron 3.5 Transcribe: Why the Prompt Language Matters（使用 NVIDIA Nemotron 3.5 Transcribe 进行阿拉伯语语音识别：提示语言为何重要）](https://huggingface.co/blog/nvidia/nemotron-transcribe-arabic-prompts)

北京时间 2026-12-18 13:00:13｜来源类型 官方博客｜事件状态 配对实验已公开

NVIDIA 作者对 SADA 的 6189 段录音做配对测试。将英文指令换成阿拉伯文指令后，词错误率由 56.55% 降到 45.27%，主要输出非阿拉伯文的片段由 2317 段降到 422 段。

同一模型和音频也会因指令语言而出现不同转写结果，语音评测需要记录提示文本。交叉实验显示措辞也会影响结果，11.28 个百分点的差距不能全部归因于语言。

### 5.7 深度洞见｜[Staying in the loop: Measuring human oversight of agent-mediated AI research（保持参与：衡量人类对智能体介入的 AI 研究的监督）](https://openai.com/index/human-oversight-of-ai-research)

北京时间 2026-12-18 19:30:00｜来源类型 官方博客｜事件状态 研究结果已公布

OpenAI 请研究人员回答有关近期 Codex 会话的选择题。在本人认为最重要的决策上，研究人员正确识别智能体实际做法的比例为 51%，随机基线为 33%。

仅保存实验结果很难还原智能体如何选择研究方案，决策记录关系到复核质量。调查面向 OpenAI 内部研究人员，答题正确率不能当作智能体任务成功率。

## 六、总结与趋势观察

- **模型导入需要同时核对算子版本和权重表示。** ONNX 在 IR 版本不变时新增了打包反量化算子（5.1），IREE 在分解后才外置量化参数（2.4）。两条路径都说明，能读取模型文件只是第一步，尺度和数据的对应关系还要由后端保留。

- **K3 上的主机推理与本地计算已有两套不同的验证结果。** openKylin 测试了主机经 tt-metal 驱动 n150 的完整路径（4.1），进迭时空则分别报告 IME2 上的预填充和解码速度（4.2）。模型与硬件路径都不同，两组数据不能直接排出快慢。

- **容器分发和服务升级可以分别进行。** Xet 让镜像重建后仍有机会复用相同的数据块（1.1），Dynamo 把推理引擎与调度服务拆成独立容器（5.4）。前者影响传输量，后者改变升级边界，两项收益需要分开测量。

## 附录：信源说明

- 项目公告与技术博客包括 PyTorch、openKylin、Google、OpenAI、Hugging Face 和 NVIDIA。媒体产品资料来自 CNX Software。

- 项目发行和代码记录来自 ONNX、CIRCT、IREE、LLVM、PyTorch、Triton、openRuyi、进迭时空、香山及 RISC-V 规范与测试项目。合并记录只说明相应分支的状态。

- 讨论来自 PyTorch 开发者社区、LLVM Discourse、RuyiSDK、进迭时空论坛与 Linux RISC-V 邮件列表。社区实验和补丁提案的结论限于作者列明的条件。

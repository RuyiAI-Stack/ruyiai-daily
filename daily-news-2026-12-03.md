# Codex 技术情报每日动态（2026-12-03）

调研窗口：北京时间（2026-12-02 05:39:53，2026-12-03 06:00:34]。

覆盖方向：PyTorch、LLVM/MLIR、Triton & TileLang、RISC-V、AI 模型与产业。

信息口径：以官方公告、原始技术讨论、正式发行和主干变更为依据；实验结果保留平台、配置与适用限制，预览、提案和计划与已交付能力分别表述。

## 今日要闻

- [Google 推出 Gemini 4 Live 与 Live Translate，推进低延迟实时语音和主动视频接口。](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/)
- [树外 mklinux v7.0-mk6 加入 RISC-V 和异构核心资源池；RISC-V 尚无预构建包。](https://lore-kernel.gnuweeb.org/lkml/aw_Abw7wC_0aQcNM@pop-os.localdomain/raw)
- [TorchCodec 1.0 确认媒体 API 稳定，并开放细粒度解复用、解码和转换流水线。](https://pytorch.org/blog/torchcodec-1-0-the-media-layer-of-pytorch/)
- [Ai2 开放 MolmoWeb 2 权重、数据与强化学习训练路径，覆盖长链网页任务。](https://huggingface.co/blog/allenai/molmoweb2)
- [OpenAI 将持续性助手 dots 扩展到全球 Plus，并扩大欧洲地区与企业套餐可用性。](https://openai.com/index/bringing-dots-to-more-people-in-chatgpt)
- [LLVM 23.1.7 正式维护版发布，提供对应平台构建与签名资产。](https://github.com/llvm/llvm-project/releases/tag/llvmorg-23.1.7)

## 今日索引

- **PyTorch**：TorchCodec 1.0；ExecuTorch 的 BF16、LayerNorm 与块复制；TensorRT autocast；NIXL 加速器入口。
- **LLVM/MLIR**：COMMON 对齐与协程帧设计；LLVM 23.1.7；IREE Hexagon 和动态形状；ONNX Concat 降低。
- **Triton & TileLang**：Triton-RISC-V wheel 与 CPU autotune；AMD 阶段调度；Intel FP4；跨 CTA 同步与前端语义。
- **RISC-V**：Multikernel；Debian 系统集成；ESP32-P4 PSRAM 与向量状态；玄铁权限规范；机器人部署与 ISA 验证。
- **AI 业界**：Gemini 实时语音、MolmoWeb 2、CodonFM 5B、多语言语音评测、文本水印和企业代理服务。

## 一、PyTorch 生态核心动态

### 1.1 模型 & 技术｜[TorchCodec 1.0: The Media Layer of PyTorch（TorchCodec 1.0：PyTorch 的媒体层）](https://pytorch.org/blog/torchcodec-1-0-the-media-layer-of-pytorch/)

北京时间：2026-12-03 03:17:45｜来源类型：官方博客｜事件状态：已公开

- **事实**：TorchCodec 发布 1.0，将视频、音频和图像编解码统一到 PyTorch 媒体层，并确认 API 稳定。低层接口把解复用、解码和颜色转换拆开，可分别安排线程或进程，直接读取 YUV、处理直播流或自行提供压缩包；Linux wheel 自带 CUDA 支持。
- **重要性**：多模态训练和推理可在模型前处理阶段控制并行、拷贝与颜色转换；相关链路已被 datasets、transformers、LeRobot、vLLM 和 SGLang 使用。
- **风险与限制**：文中自动调优的 1.4–1.9× 相对简单基线、最高 1.36× 相对同样调优的 VideoDecoder，均为指定实验；CUDA 视频解码依赖 NVIDIA NVDEC，不能推断所有硬件都有同等收益。

### 1.2 模型 & 技术｜[Delegate bf16 GELU to XNNPACK（将 bf16 GELU 委派给 XNNPACK）](https://github.com/pytorch/executorch/pull/25946)

北京时间：2026-12-03 05:21:18｜来源类型：官方 PR｜事件状态：已合并

- **事实**：ExecuTorch 在 enable_bf16=True 时允许 XNNPACK 接管精确与 tanh 近似的 bf16 GELU，委派内部先转 FP32、计算后转回 BF16。作者在 AMD EPYC Genoa、16 CPU 线程的 SmolVLA 回放中报告，36 次 GELU 进入委派后，动作块中位延迟从 4835 降至 2582 毫秒。
- **重要性**：减少 VLA 部署中落回便携算子的执行成本，是 CPU 推理链路的具体变化。
- **风险与限制**：1.87× 来自指定 BF16 集成构建和同一回放帧；最大动作误差 0.01652 低于该回放容差 0.075，并非所有模型或平台的精度保证。

### 1.3 模型 & 技术｜[Parallelize scalar and SIMD CPU LayerNorm across rows（按行并行化标量和 SIMD CPU LayerNorm）](https://github.com/pytorch/executorch/pull/25945)

北京时间：2026-12-03 05:41:30｜来源类型：官方 PR｜事件状态：已合并

- **事实**：优化 CPU native_layer_norm 现在按独立行并行，FP16、BF16 与窄行走标量路径，较宽 FP32/FP64 行沿用 SIMD。单行或不超过 32768 元素时串行。作者在 Genoa 的配对内核测量中，FP32 1024×768、16 线程由 894.5 降至 110.2 微秒。
- **重要性**：为视觉编码器等含大量 LayerNorm 的 CPU 部署提供线程级并行，同时保留每行原有归约和仿射计算次序。
- **风险与限制**：8.12× 是指定内核形状相对已并行化标量路径的前一版结果；文中 SmolVLA 整体 7.9% 改善属于较早标量改动的测量，不能当作新增 SIMD 改动的端到端收益。

### 1.4 模型 & 技术｜[Copy contiguous blocks in the portable repeat and expand_copy kernels（在便携 repeat 和 expand_copy 内核中复制连续块）](https://github.com/pytorch/executorch/pull/25981)

北京时间：2026-12-03 05:42:44｜来源类型：官方 PR｜事件状态：已合并

- **事实**：repeat 与 expand_copy 的共享 CPU helper 从逐内层行遍历改为复制连续块；重复复制倍增已填充区域，等形 expand 使用一次 memcpy。作者在 Genoa、16 CPU 线程的 FineART-VLA 回放中报告，整策略动作块中位时间从 5.937 降至 5.747 秒，50 个动作逐位一致。
- **重要性**：针对注意力 K/V 头复制和等形拷贝，减少 VLA 便携算子路径的内存操作开销。
- **风险与限制**：数据来自相同导出程序、帧与起始噪声的 x86-64 回放；不同缓存规模与内存布局会影响收益，不能外推为 RISC-V 实测。

### 1.5 模型 & 技术｜[fix(autocast): keep copies that in-place writes need; add an opt-in setting for model casts（fix(autocast)：保留原地写入所需的副本；为模型类型转换添加可选设置）](https://github.com/pytorch/TensorRT/pull/5058)

北京时间：2026-12-03 03:10:33｜来源类型：官方 PR｜事件状态：已合并

- **事实**：Torch-TensorRT 在 autocast 前给原本改变 dtype 的 to、type_as 和 to.other 保留 copy=True，避免类型被重新归类后意外共享张量，使后续原地写入污染原值。新增默认关闭的 autocast_model_casts="reclassify"，可移除部分 FP32 往返转换。
- **重要性**：修正混合精度编译中的别名语义，避免图优化改变模型数值，并给模型自带类型转换提供显式策略。
- **风险与限制**：作者只在 A100、PyTorch 2.16 nightly 和 TensorRT 11.4 验证；部分视图、no_grad 和 FP32 输入场景仍有已知限制。新选项主要简化图，原文不承诺引擎更快。

### 1.6 模型 & 技术｜[\[transport\] NIXL: accept the current accelerator's tensors, not only CUDA (#204313)（\[transport\] NIXL：接受当前加速器的张量，而非仅 CUDA（#204313））](https://github.com/pytorch/pytorch/commit/ced9f4fe140d0e3dbf312d175527ebc9e2b95696)

北京时间：2026-12-03 03:01:00｜来源类型：官方主干 commit｜事件状态：已进入主干

- **事实**：PyTorch 主干的 NIXL transport 改为接受 CPU 或当前 torch.accelerator 的张量，非 CPU 内存以 VRAM 注册，设备选择不再硬编码为 CUDA。作者报告 Intel GPU Max（Aurora）的 transport 测试通过，包括 XPU 内存注册。
- **重要性**：把分布式数据传输入口与统一加速器接口连接，为 XPU 等后端减少框架侧限制。
- **风险与限制**：可用性仍取决于 NIXL 构建能否注册对应内存；Intel 经 libfabric 传输的配套工作尚未上游化，不能写成所有 XPU 网络传输已就绪。

## 二、LLVM/MLIR 最新进展

### 2.1 深度洞见｜[Default Alignment Behavior for COMMON Block Members in Flang（Flang 中 COMMON 块成员的默认对齐行为）](https://discourse.llvm.org/t/default-alignment-behavior-for-common-block-members-in-flang/92753/13)

北京时间：2026-12-03 04:56:59｜来源类型：官方论坛｜事件状态：讨论新进展

- **事实**：提案原本讨论在自然对齐与无填充布局间提供兼容选项。12 月 2 日 DanielCChen 明确改为与 gfortran 保持一致，并关闭原无填充默认方案；新 PR #248228 针对零大小 COMMON 成员，在记录位置前按类型对齐，修正原先 1/8 与 gfortran 8/8 的偏移差异。
- **重要性**：明确了 Fortran 跨编译器数据布局的兼容方向，涉及混合工具链和存储关联程序的正确性。
- **风险与限制**：这是讨论新进展与新修复提案，尚不等于正式版已经改用新布局；后续无填充选项仍是另一项工作。

### 2.2 深度洞见｜[\[RFC\] Re-use Space for SSA Values in the Coroutine Frame（\[RFC\] 复用协程帧中 SSA 值的空间）](https://discourse.llvm.org/t/rfc-re-use-space-for-ssa-values-in-the-coroutine-frame/92992/4)

北京时间：2026-12-03 02:37:23｜来源类型：官方论坛｜事件状态：讨论新进展

- **事实**：RFC 通过基本块级存活期分析，让不同时存活的 SSA 值复用协程帧槽位，并向 performOptimizedStructLayout 传入重叠判断。作者新回复认为降级为 alloca 会增加 IR 改写且现有优化不足，转而建议把 alloca 存活信息也交给同一布局函数；无存活信息时可保持现有结果。
- **重要性**：把协程状态大小优化与通用结构布局连接起来，设计接口也可能影响 AMDGPU LDS 布局调用方。
- **风险与限制**：尚属设计讨论，没有正式合并或通用性能保证；新增回复是方案方向，不能写成 alloca 与 SSA 已统一优化。

### 2.3 工具 & 产品｜[LLVM 23.1.7（LLVM 23.1.7）](https://github.com/llvm/llvm-project/releases/tag/llvmorg-23.1.7)

北京时间：2026-12-02 10:35:09｜来源类型：正式 Release｜事件状态：已发布

- **事实**：LLVM 发布正式维护版 23.1.7，Release 提供 Linux x86-64 和 Arm64 等构建产物与签名文件，可按平台取得对应归档。
- **重要性**：为基于 LLVM/MLIR 的工具链提供明确的维护版基线，便于安排版本兼容和构建复现。
- **风险与限制**：各平台产物应以该 Release 实际列出的资产为准；版本发布本身不能证明特定模型性能、后端能力或所有平台都已完成回归。

### 2.4 模型 & 技术｜[\[Hexagon\] Experimental Qualcomm Hexagon DSP HAL driver (part 1: list and open devices)（\[Hexagon\] 实验性 Qualcomm Hexagon DSP HAL 驱动（第 1 部分：列举和打开设备））](https://github.com/iree-org/iree/pull/25188)

北京时间：2026-12-02 23:29:06｜来源类型：官方 PR｜事件状态：已合并

- **事实**：IREE 合入实验性 Hexagon HAL 首部分，通过 Android arm64 主机与 FastRPC 列举并打开支持 unsigned protection domain 的 DSP 设备，加入 NDK、Hexagon SDK 和 DSP skeleton 的构建接口。
- **重要性**：为模型编译运行时接入 Snapdragon Hexagon DSP 建立初始设备与构建链路。
- **风险与限制**：默认构建不启用；内存分配、可执行对象、命令缓冲与队列尚未实现并返回 UNIMPLEMENTED，不能称为模型已可在 DSP 上运行。

### 2.5 模型 & 技术｜[\[GlobalOptimization\] Expand dynamic tensor shapes through scf.for（\[GlobalOptimization\] 通过 scf.for 扩展动态张量形状）](https://github.com/iree-org/iree/pull/25366)

北京时间：2026-12-02 17:18:08｜来源类型：官方 PR｜事件状态：已合并

- **事实**：IREE 的 ExpandTensorShapes 增加 scf.for 支持，将动态维度作为额外 iter_args、yield 和结果穿过循环，处理原先在 Flow 形状清理阶段出现的 tensor.dim 错误。PR 指出 torch-mlir 的 ONNX NonMaxSuppression 导入会触及该路径。
- **重要性**：补齐模型导入到 IREE 编译之间的动态形状传播，直接关联 torch-mlir、SCF 与部署编译链。
- **风险与限制**：这是指定循环形状传播缺口的修复，没有证明所有动态形状或 NonMaxSuppression 模型都已完全支持，也未给出性能收益。

### 2.6 模型 & 技术｜[Implement ONNX Concat operation lowering to Linalg（实现 ONNX Concat 操作到 Linalg 的降低）](https://github.com/onnx/onnx-mlir/pull/3750)

北京时间：2026-12-02 15:04:22｜来源类型：官方 PR｜事件状态：已合并

- **事实**：ONNX-MLIR 为 ONNXToLinalg 路径加入 Concat 降低，通过 tensor.concat 表达拼接，并将相应模式注册到转换 pass。
- **重要性**：扩展 ONNX 模型进入 Linalg 与后续编译优化的算子覆盖，对模型导入链路有直接价值。
- **风险与限制**：主 PR 明确空张量情况仍受既有 verifier 限制，并指向另一个修复；本条不把关联未单独核验的边界修复算作已经解决。

## 三、Triton & TileLang 技术动态

### 3.1 工具 & 产品｜[triton-riscv 2026-12-01-d16267f（triton-riscv 2026-12-01-d16267f）](https://github.com/RuyiAI-Stack/triton-riscv/releases/tag/release/20261201-d16267f)

北京时间：2026-12-02 08:08:53｜来源类型：正式 Release｜事件状态：已发布

- **事实**：项目发布 triton-3.9.0+git5d79c0bf.riscvd16267f 的 cp312-abi3 wheel，覆盖 x86_64 与 manylinux_2_39_riscv64；正式 Release 已可取得两份资产。RISE python-wheels 的新版本配方 PR #5019 已提出对该发行的固定引用。
- **重要性**：将 RuyiAI 的 Triton CPU/RISC-V 后端落实为带 fork 修订号的可分发产物，便于区分上游基线与后端版本。
- **风险与限制**：RISE 新版本配方在冻结时尚未合并；RISE 项目页仍列出旧版 3.9.0+gitbbe38e57，不能把项目 Release 与 RISE 索引更新混为一谈，也不能据此确认用户提供的合作原信日期。

### 3.2 模型 & 技术｜[\[AMD\] Add warp_pipeline_stage(schedule_hint="mfma-valu") and delay=N for gfx950（\[AMD\] 为 gfx950 添加 warp_pipeline_stage(schedule_hint="mfma-valu") 和 delay=N）](https://github.com/triton-lang/triton/pull/12587)

北京时间：2026-12-03 02:32:22｜来源类型：官方 PR｜事件状态：已合并

- **事实**：AMD Gluon warp pipeline 增加 mfma-valu 调度提示，将合格阶段的 MFMA 与独立 VALU/超越函数工作交错；delay=N 可调节双 wave 的阶段相位。作者在 MI355X、BF16 注意力教程、批次32/8头/序列8192/头维128的指定设置下报告，fmha_v4 从1207增至1286 TFLOPS，约6.6%。
- **重要性**：把矩阵指令与向量计算的重叠暴露为阶段级控制，为专用注意力内核提供可调度接口。
- **风险与限制**：mfma-valu 仅适用于 gfx950 且要求寄存器内直线阶段，不满足条件会告警并忽略。数据来自单 GPU 并关闭 machine-sink 等特定设置，不代表默认模型加速。

### 3.3 模型 & 技术｜[\[Intel\] Emulate block-scaled DPAS for mxfp4 x mxfp4 dot_scaled with bf16 DPAS（\[Intel\] 使用 bf16 DPAS 为 mxfp4 × mxfp4 dot_scaled 仿真块缩放 DPAS）](https://github.com/intel/intel-xpu-backend-for-triton/pull/9002)

北京时间：2026-12-02 13:09:48｜来源类型：官方 PR｜事件状态：已合并

- **事实**：在缺少块缩放 DPAS 的适用 Intel 目标上，MXFP4×MXFP4 现在保留打包操作数，在 DPAS 降低时逐 lane 解码为 BF16，减少共享内存布局转换。作者在 Arc B580、4096³ GEMM 配置集合上报告默认数学模式几何平均1.63×，最佳配置相对最佳配置1.13×。
- **重要性**：为已有硬件提供更高效的低位宽矩阵计算路径，并避免 fast math 重关联导致缩放溢出和 NaN。
- **风险与限制**：仅覆盖规定的 rank、尺寸、K打包、scale 与输出类型；PVC/LNL 可走同一路径但未测量，混合 FP4 与其他格式的组合不在此次范围内。

### 3.4 模型 & 技术｜[\[Backend\] Fix default autotuning for the Triton CPU backend（\[Backend\] 修复 Triton CPU 后端的默认自动调优）](https://github.com/RuyiAI-Stack/triton-riscv/pull/148)

北京时间：2026-12-02 19:26:00｜来源类型：官方 PR｜事件状态：已合并

- **事实**：CPUDriver 的默认 autotune 原先调用需要设备事件接口的 do_bench，多个配置尚未计时就会 AttributeError。新计时器改用 perf_counter_ns 测量同步 CPU 启动，先执行一次以排除 JIT 和加载，保留所请求的分位数顺序。作者在 x86 CPU、SG2044 和 V100 复现并验证12项回归。
- **重要性**：恢复 CPU/RISC-V 后端的多配置自动调优，是内核参数选择到实际部署之间的基础链路修复。
- **风险与限制**：平台名称沿用原文，不能据此补写未列出的设备配置；原文未给出算子性能提升，计时器恢复可用也不保证自动找到全局最优配置。

### 3.5 模型 & 技术｜[\[NVIDIA\] Synchronize Triton-generated cross-CTA shared stores（\[NVIDIA\] 同步 Triton 生成的跨 CTA 共享存储）](https://github.com/triton-lang/triton/pull/12845)

北京时间：2026-12-02 10:56:10｜来源类型：官方 PR｜事件状态：已合并

- **事实**：NVIDIA TTGIR 流水线末尾新增 pass，对跨 CTA 的 local_store 或带初始化 local_alloc，在写入前添加 cluster rendezvous，写入后添加 cluster-scope async-proxy fence 与第二次 rendezvous。
- **重要性**：使生成的跨 CTA 共享内存写入具备明确的消费者可见性和同步边界，关系到 cluster 内核正确性。
- **风险与限制**：pass 对计算能力低于90或单 CTA 情况直接返回；Gluon 使用显式 cluster 同步，不应推断所有低层写入都由该 pass 自动修复。

### 3.6 模型 & 技术｜[\[Frontend\] Fix FP8 casts, abs, reduce/scan lowering, and ternary promotion（\[Frontend\] 修复 FP8 类型转换、abs、reduce/scan 降低和三元类型提升）](https://github.com/triton-lang/triton/pull/11705)

北京时间：2026-12-02 20:04:49｜来源类型：官方 PR｜事件状态：已合并

- **事实**：Triton 修正 NVIDIA float8e4b15 转 float64 错误返回 FP16 中间值的问题，保留 FNUZ 格式 abs 的 NaN；归约与 scan 的组合器参数和结果按 LLVM 累加器类型降低，fma/clamp 的类型提升检查所有操作数对。
- **重要性**：统一低精度前端到 LLVM 的类型与数值语义，避免操作数顺序改变类型提升结果。
- **风险与限制**：这是明确格式和算子的语义修复，不代表所有 FP8 运算或混合格式已通过全面硬件验证，也没有速度结论。

### 3.7 模型 & 技术｜[\[Membar\] Find exact cut and optimise the algorithm（\[Membar\] 找到精确切割并优化算法）](https://github.com/triton-lang/triton/pull/13042)

北京时间：2026-12-02 20:08:09｜来源类型：官方 PR｜事件状态：已合并

- **事实**：Membar 放置先尝试证明已有贪心解最优，证明不了时使用精确搜索探索其他放置，并剪掉不能改善当前解的分支。作者称内部测试内核中搜索耗时均未超过1毫秒。
- **重要性**：在屏障放置中引入可证明最优或精确求解的路径，改变编译器同步分析的核心算法。
- **风险与限制**：最坏情况仍可能是指数时间；内部内核的1毫秒不是任意输入的上界，也不是执行期端到端性能测量。

## 四、RISC-V 核心新闻

### 4.1 模型 & 技术｜[XTheadCmo: Correct U-mode permissions for th.dcache.cva（XTheadCmo：纠正 th.dcache.cva 的 U 模式权限）](https://github.com/XUANTIE-RV/xuantie-extension-spec/pull/82)

北京时间：2026-12-02 14:17:57｜来源类型：官方 PR｜事件状态：规范修订已合入

- **事实**：玄铁扩展规范移除 th.dcache.cva 在 U 模式无条件触发非法指令异常的描述，明确 C920 在 th.sxstatus.UCME=1 时允许 U 模式执行，并补充地址翻译或权限检查可能触发异常。
- **重要性**：修正规范与软件使用约束，涉及用户态缓存维护路径、编译器内建函数和验证模型的语义依据。
- **风险与限制**：这是对既有 C920 行为的规范纠正，没有新增硬件指令或放开所有用户态访问；UCME 与地址权限条件仍然适用。

### 4.2 深度洞见｜[\[PATCH RFC v4\] riscv: Synchronize instructions written to ESP32-P4 PSRAM（\[PATCH RFC v4\] riscv：同步写入 ESP32-P4 PSRAM 的指令）](https://lore-kernel.gnuweeb.org/linux-riscv/20261202205804.435026-1-vitorhg20080@gmail.com/)

北京时间：2026-12-03 04:58:04｜来源类型：公开邮件｜事件状态：RFC v4，待评审

- **事实**：RFC 通过写回 L1D/L2、失效 L1I 并执行 fence.i，处理 ESP32-P4 PSRAM 的数据已更新而取指仍旧的问题，覆盖可执行映射、加载和运行时补丁。v4 新增 ptrace 与 /proc/pid/mem 对 NOMMU 可执行映射的同步，并保持同步失败时的写入字节数语义。
- **重要性**：补齐调试器远程改写代码与实际执行之间的缓存一致性；作者在 Waveshare 板上复现 v3 仍执行旧指令、v4 执行替换指令。
- **风险与限制**：仍是 RFC 补丁，不能称 Linux 正式版已经修复。测试限于所述 ESP32-P4 板卡和配置，内核文本同步失败按致命错误处理。

### 4.3 深度洞见｜[Re: riscv: vector: vcsr (vxrm/vxsat) across syscalls（Re: riscv：跨系统调用的 vector：vcsr（vxrm/vxsat））](https://lore-kernel.gnuweeb.org/linux-riscv/MW4PR22MB30487108026288F424216C2DE54C2@MW4PR22MB3048.namprd22.prod.outlook.com/)

北京时间：2026-12-03 01:38:14｜来源类型：公开邮件｜事件状态：讨论新进展

- **事实**：讨论关注系统调用边界的向量舍入与饱和状态。Andrzej Mialkowski 新回复报告在 RVA23 QEMU 上运行回归，并指出 T-Head 访问 VXRM/VXSAT 需要先启用 FS，而入口代码会清除 SR_FS；建议临时设 SR_FS_DIRTY，清零两个 CSR 后恢复状态。
- **重要性**：指出标准向量与玄铁向量路径在状态访问条件上的差异，直接影响 RISC-V 内核与用户态向量程序的兼容。
- **风险与限制**：作者没有 T-Head 硬件，相关路径仍是修正建议，QEMU 回归不能作为玄铁真机验证。

### 4.4 工具 & 产品｜[使用 RuyiSDK IDE 在 CyberCAM 部署芯动挑战](https://ruyisdk.cn/t/topic/2955/1)

北京时间：2026-12-02 17:20:48｜来源类型：官方论坛｜事件状态：部署指南已公开

- **事实**：社区公开使用 RuyiSDK IDE 在 CyberCAM 上运行“芯动挑战”的路径：从包管理入口提取 cyber-energy-demo，连接开发板并加载 main.py。作者说明演示曾在 RISC-V 中国峰会展示，本次向社区开放使用。
- **重要性**：把 IDE、Ruyi 软件包和板端应用运行串成可复现的部署入口。
- **风险与限制**：这是既有硬件上的新公开集成路径，并非 CyberCAM 新能力发布；IDE 0.1.0 已于11月27日发布，不能将教程日期作为 IDE 首发日期。

### 4.5 工具 & 产品｜[Debian 13 v1.0 release notes and system integration guides（Debian 13 v1.0 发行说明和系统集成指南）](https://github.com/spacemit-com/docs-debian/pull/5)

北京时间：2026-12-02 15:51:05｜来源类型：官方 PR｜事件状态：技术指南已合入

- **事实**：进迭 Debian 文档主线合入中英文 v1.0 发行说明及系统集成指南，覆盖 K1 MUSE Pi Pro、K3 Pico-ITX、K3 CoM260 IFX，解释 GRUB、stubble 内核启动文件和独立 initramfs 的衔接，并提供根文件系统制作及定制板卡系统包流程。
- **重要性**：首次进入该文档主线的完整制作与恢复路径，把现成镜像扩展到可预装应用、保留启动链路的部署方案。
- **风险与限制**：不把文档合入说成芯片或 Debian 新能力发布；提案首次公开于12月1日，本期状态变化是主线合入。K1 可能需暖复位，K3 Pico-ITX 反复休眠唤醒曾观察到内核停顿。

### 4.6 工具 & 产品｜[\[ANNOUNCE\] mklinux v7.0-mk6: multikernel Linux, now on RISC-V（\[ANNOUNCE\] mklinux v7.0-mk6：多内核 Linux，现已支持 RISC-V）](https://lore-kernel.gnuweeb.org/lkml/aw_Abw7wC_0aQcNM@pop-os.localdomain/raw)

北京时间：2026-12-02 14:53:35｜来源类型：公开邮件｜事件状态：树外版本已发布

- **事实**：mklinux v7.0-mk6 与 kerf 0.6.0 发布，使同机多个 Linux 内核可在不使用 hypervisor 的情况下分配 CPU、内存和 PCI 设备并行运行。新版本加入 RISC-V，通过 SBI HSM 管理 hart、SBI IPI 通知及 IMSIC 接收 MSI；资源池也可容纳主内核未枚举的异构核心，例如 SpacemiT K3。
- **重要性**：为 RISC-V 静态资源隔离、内核接管与减少升级停机提供新的系统软件路径，同时扩展 AMD IOMMU 设备转交。
- **风险与限制**：仍是 Linux 树外分支；RISC-V 只能分配 PCI 设备，尚无预构建包。控制 ABI 改为内核文件描述符和 ioctl，kerf 0.5.0 不兼容；预构建 x86/Arm 包无 BTF 和 Secure Boot 签名，不能直接承诺任意现有系统免重启升级。

### 4.7 模型 & 技术｜[feat(g1): accelerate SONIC planning and tracker inference on K3（feat(g1)：在 K3 上加速 SONIC 规划和跟踪器推理）](https://github.com/spacemit-robotics/humanoid_unitree_g1/pull/36)

北京时间：2026-12-02 17:43:14｜来源类型：官方 PR｜事件状态：已合并

- **事实**：G1 软件栈切换到支持显式算子的 SpaceMIT EP SONIC 规划器，在 K3 使用4个 A100 核；默认配置按输入模式路由 FP32 encoder，保留原 FP32 decoder。README 与 YAML 同步更新模型文件路径、线程和亲和性。
- **重要性**：把模型执行提供程序、核心分配与机器人规划配置连成实际部署变更，关联 ONNX Runtime 到 RISC-V 机器人推理。
- **风险与限制**：验证为 G1 包构建、4项配置测试和 K3 推理的闭环 MuJoCo 仿真，不能写成真机运动验证；依赖 humanoid_common #45，本文不宣称其所有配套已完整交付。

### 4.8 模型 & 技术｜[Access htimedelta only where the config says it exists（仅在配置表明 htimedelta 存在时访问它）](https://github.com/riscv/riscv-arch-test/pull/3358)

北京时间：2026-12-03 04:29:05｜来源类型：官方 PR｜事件状态：已合并

- **事实**：架构测试改用 TIME_CSR_IMPLEMENTED 条件决定是否初始化和测试 htimedelta；对未明确实现 time CSR 的 H 扩展配置，跳过存在性未规定的访问及覆盖项，避免所有低于 M 模式启动的测试在 Rocket 上先行陷阱。
- **重要性**：纠正 Hypervisor 架构验证的配置假设，使无 Zicntr 或 time 由固件仿真的配置不会因测试前置条件而误报失败。
- **风险与限制**：这是测试基础设施对可选 CSR 语义的实质修正，不是新 CPU 获得认证；具有 time CSR 的配置保持原测试范围。

### 4.9 模型 & 技术｜[Check mask destination overlap for vector compares and vmadc/vmsbc（检查向量比较和 vmadc/vmsbc 的掩码目标重叠）](https://github.com/riscv/sail-riscv/pull/2153)

北京时间：2026-12-02 10:15:43｜来源类型：官方 PR｜事件状态：已合并

- **事实**：Sail RISC-V 在向量比较及 vmadc/vmsbc 路径增加源寄存器组与掩码目标的重叠合法性检查，不合法组合返回 Illegal_Instruction，并更新变更记录。
- **重要性**：让参考模型更准确地执行向量寄存器组约束，为后端差分验证和 ISA 测试提供一致语义。
- **风险与限制**：修复范围是参考模型的特定指令重叠检查，不能推导真实处理器行为已经改变或所有 RVV 边界问题已经解决。

## 五、AI 业界重磅

### 5.1 模型 & 技术｜[Introducing Gemini 4 Live and Gemini 4 Live Translate（推出 Gemini 4 Live 和 Gemini 4 Live Translate）](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/)

北京时间：2026-12-03 01:00:00｜来源类型：官方博客｜事件状态：已公开

- **事实**：Google 宣布 Gemini 4 Live 与 Live Translate：前者首音频等待时间降至0.39秒，较3.8 Live缩短逾3倍，并可调节 thinking；后者覆盖70多种语言，初始翻译等待从超过3秒降到不足2秒。AI Studio 与 Live API 正在推出，开发者可用2000多种预设声音。
- **重要性**：实时语音模型把延迟、推理和流式视频交互一起推进，影响语音代理和多模态部署接口。
- **风险与限制**：数字来自厂商指定基准；主动视频在 Live API 中仍为 preview，自定义声音复刻限 Tier 3 项目并需同意验证，各产品上线进度不同。

### 5.2 模型 & 技术｜[Introducing MolmoWeb 2: Advancing open visual web agents with reinforcement learning（推出 MolmoWeb 2：通过强化学习推进开放视觉网页智能体）](https://huggingface.co/blog/allenai/molmoweb2)

北京时间：2026-12-02 23:59:23｜来源类型：官方博客｜事件状态：已公开

- **事实**：Ai2 发布三个规模、从4B到27B的 MolmoWeb 2 视觉网页智能体，并开放模型权重、训练数据、数据生成与训练评测代码。模型在两阶段 SFT 后用真实网站上的异步 RL 训练；作者报告27B的 Online-Mind2Web 成功率从64.8%升至75.3%，Odysseys 完整成功率从37.8%升至46.0%。
- **重要性**：提供从示范轨迹到在线强化学习的开放训练路径，便于研究长链网页任务与拒绝行为的共同训练。
- **风险与限制**：指标依赖所述网站、任务和评判器；拒绝测试达到95.5%不等于真实网页操作全面安全，也不能直接与不同运行条件下的模型排名等同。

### 5.3 模型 & 技术｜[Boost Protein Expression and Predict Variant Effects with CodonFM 5B（使用 CodonFM 5B 提升蛋白表达并预测变异影响）](https://developer.nvidia.com/blog/boost-protein-expression-and-predict-variant-effects-with-codonfm-5b/)

北京时间：2026-12-03 02:00:00｜来源类型：官方博客｜事件状态：已公开

- **事实**：NVIDIA 扩展 CodonFM，推出 CodonFM-5B 与 CodonFM-5B-CDWT 两个50亿参数模型，以密码子为单位建模，保留氨基酸序列模型无法区分的同义变异。发布提供开放权重与代码，并展示变异影响预测和 RNA 设计路径。
- **重要性**：把序列模型的表达单位细化到密码子，增加同义变异与表达效率相关的计算研究工具。
- **风险与限制**：GFP近4倍与荧光素酶约2倍表达来自 A549 细胞实验，不能外推为临床疗效；报告中的 RNA 设计基准规模仍有限。

### 5.4 模型 & 技术｜[Keyrings and TextOrca: a diversity-preserving, distortion-free watermark and a stronger detector, served under speculative decoding（Keyrings 和 TextOrca：在推测解码下提供的保持多样性、无失真水印与更强检测器）](https://mistral.ai/news/keyrings-textorca-watermark/)

北京时间：2026-12-02 18:46:44｜来源类型：官方博客｜事件状态：已公开

- **事实**：Mistral 提出采样期水印 Keyrings 和检测器 TextOrca：每个请求选择隐藏 keyring，在保持单步 token 分布的同时恢复重复提示的输出多样性，并支持推测解码。作者在256-token ML4输出、目标误报率0.1%的指定比较中报告91–95%的检测率，相关保证用 Lean 4 与 Mathlib 检查。
- **重要性**：把生成分布、检测假阳性与推理服务成本放到同一框架，为文本来源标记提供可验证的技术路径。
- **风险与限制**：基准未发现显著质量差异不等于证明没有退化；relay引擎相对原生vLLM仍有吞吐差距，水印不是任意改写文本的通用识别器。

### 5.5 深度洞见｜[EVA-Bench Goes Multilingual: What English Scores Don't Tell You（EVA-Bench 走向多语言：英语分数没有告诉你的事）](https://huggingface.co/blog/ServiceNow-AI/eva-bench-goes-multilingual)

北京时间：2026-12-02 23:06:47｜来源类型：官方博客｜事件状态：已公开

- **事实**：ServiceNow-AI 发布 EVA-Multilingual，将213个企业语音场景扩展到含英语在内的9种语言，并增加本地化数据和语言感知评判指导。六套语音代理系统在非英语8种语言上的准确性 pass@1 平均比英语低17个百分点，体验 pass@1低11个百分点。
- **重要性**：表明英文评测排序不能直接代表多语言部署，并具体暴露同音标识符、语法性别和跨语言工具参数等问题。
- **风险与限制**：评测含模拟用户和 LLM judge，英语每场景3次试验、其他语言1次；不覆盖中文，不能据此推断中文表现或全体语音系统。

### 5.6 融资 & 商业｜[OpenAI and Salesforce expand partnership to bring Salesforce workflows to ChatGPT and dots（OpenAI 和 Salesforce 扩大合作，将 Salesforce 工作流引入 ChatGPT 和 dots）](https://openai.com/index/expanding-our-salesforce-partnership)

北京时间：2026-12-02 09:05:00｜来源类型：官方博客｜事件状态：已公开

- **事实**：双方扩大合作：增强版 Salesforce plugin 以 beta 形式在 ChatGPT 提供，新增 Marketing Cloud、Revenue Cloud 与 Sales Cloud 工作流；Salesforce 将向其开发者和知识工作者提供 ChatGPT Enterprise 与 Codex，并计划把 GPT-Live 接入更多语音场景。
- **重要性**：把企业业务数据、持续代理和既有审批链连接起来，使销售、报价与营销任务能沿用 Salesforce 的账户权限和业务规则。
- **风险与限制**：插件仍为 beta，Slack 的部分语音能力和 GovSlack 模型接入属于计划；写入权限由管理员控制，拟议记录更新需要用户审阅批准。

### 5.7 工具 & 产品｜[Bringing dots to more people in ChatGPT（将 dots 带给更多 ChatGPT 用户）](https://openai.com/index/bringing-dots-to-more-people-in-chatgpt)

北京时间：2026-12-02 08:00:00｜来源类型：官方博客｜事件状态：已公开

- **事实**：OpenAI 将 dots 扩展到全球 ChatGPT Plus，并扩大到欧洲经济区、英国与瑞士；公告称 Plus、Pro、Business Standard、Business Premium 全球可用，Enterprise 默认启用。dots 面向持续性任务，可结合已连接应用和网站持续推进工作。
- **重要性**：持续运行的个人代理进入更广的订阅层级，部署关注点从单轮回答延伸到记忆、连接工具与后台执行。
- **风险与限制**：功能可用性仍受套餐、工作区和连接权限影响；示例任务不是全部用户的执行结果，持续工作也仍需要明确的用户控制。

### 5.8 工具 & 产品｜[GLM-5.4 is now available on Mistral Cloud, on day zero.（GLM-5.4 现已在 Mistral Cloud 上线，首日即提供。）](https://mistral.ai/news/glm-5-4/)

北京时间：2026-12-02 13:19:19｜来源类型：官方博客｜事件状态：已公开

- **事实**：Mistral Cloud 宣布提供 Z.ai GLM-5.4，可通过同一云 API 使用 thinking、函数调用、结构化输出、缓存与图像输入，并提供 EU 区域端点和按需、承诺用量或专用容量选项。公告列出的上下文窗口最高100万 token。
- **重要性**：扩展企业在欧洲托管基础设施上的开放权重模型选择，连接视觉编码与多步代理的服务部署。
- **风险与限制**：这是 Mistral Cloud 的可用性公告，不把它当作 GLM-5.4 在全球首次发布；实际吞吐和容量需按部署选项确认，文中未给出统一工作负载性能测量。

## 六、总结与趋势观察

- **部署边界正成为编译链的显式接口**：[IREE Hexagon 设备入口](https://github.com/iree-org/iree/pull/25188)明确保留未实现边界，[G1 的 K3 推理配置](https://github.com/spacemit-robotics/humanoid_unitree_g1/pull/36)则把执行提供程序、模型文件和核心亲和性一起固定；二者体现从代码生成走向可部署运行环境的不同阶段。

- **低精度支持同时需要性能与语义约束**：[Intel 的 MXFP4 DPAS 仿真](https://github.com/intel/intel-xpu-backend-for-triton/pull/9002)给出具体硬件与形状下的收益，[Triton FP8 前端修复](https://github.com/triton-lang/triton/pull/11705)处理 NaN、类型转换与累加器降低；加速路径的数值边界仍需单独验证。

- **语音能力和多语言可靠性需分别衡量**：[Gemini 实时模型](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/)降低对话与翻译延迟，[EVA-Multilingual](https://huggingface.co/blog/ServiceNow-AI/eva-bench-goes-multilingual)显示英文排序与非英语任务准确性存在落差；低延迟和跨语言任务完成率是不同指标。

## 附录：信源说明

本期主要来源为 PyTorch、OpenAI、Google、NVIDIA、Mistral 与 Ai2/ServiceNow-AI 的官方文章，LLVM 和 RuyiSDK 技术论坛、Linux 原始邮件，以及 LLVM、IREE、ONNX-MLIR、Triton、ExecuTorch、玄铁与 RISC-V 项目的发行记录、提案和变更差异。公开邮件的同源归档用于保留具体作者、消息标题和原始发送时间。

性能、准确率与实验结果沿用来源列明的硬件、模型、工作负载及评测条件；作者或厂商自报结果不等同跨平台独立验证。树外内核、实验性后端、beta 服务、未合并配方和模拟器验证均按各自状态表述。

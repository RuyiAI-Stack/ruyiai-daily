# Codex 技术情报每日动态（2026-12-04）

调研窗口：北京时间（2026-12-03 05:42:44，2026-12-04 06:00:24]。

覆盖方向：PyTorch 生态、LLVM/MLIR、Triton & TileLang、RISC-V 软件与硬件生态、AI 模型与基础设施。

信息口径：依据原始公告、技术文章、正式及预发布版本、社区消息和项目变更；区分已发布、预览、提案与仿真，性能数字保留原测试条件。

## 今日要闻

- [Ai2 发布 Molmo 3 的 4B/8B 权重、训练数据与代码，将空间几何、点选和分割整合到开放视觉语言模型。](https://huggingface.co/blog/allenai/molmo3)
- [Google 发布 MedGemma 2，提供 26B MoE 与 E4B 两种规格，扩展面向机构数据和工具的医疗工作流能力。](https://blog.google/innovation-and-ai/technology/health/medgemma-2/)
- [Gemini API 预览会话中途指令与函数工具更新，让长程 agent 调整规则时保留已有前缀缓存。](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-api-mid-conversation-updates/)
- [Clang Area Team 因尚无清晰共识拒绝本轮 Windows MSVC --sysroot= RFC，同时保留后续提案空间。](https://discourse.llvm.org/t/rfc-support-sysroot-for-arch-windows-msvc-targets/91650/52)

## 今日索引

- **PyTorch**：端侧应用成果、批量传输、CUDA Graph 小块清零、后端归约语义与原生连续批处理。
- **LLVM/MLIR**：COBOL 前端、Windows sysroot 结论、Affine 向量化生命周期、数组语义、Buddy 矩阵降低和 IREE 插件。
- **Triton & TileLang**：CUDA Tile/SIMT 预览、K3 GEMM 专化设计、GPU 内存顺序检查与主机派发优化。
- **RISC-V**：K3 供电 CVE、Ruyi/NEMU 版本、CVA6/参考模型验证、Matrix 仿真与 G1 FP16 部署。
- **AI 业界**：Molmo 3、MedGemma 2、VisionPsy2、机器人导航、对齐测量、集群模拟与推理库候选版本。

## 一、PyTorch 生态核心动态

### 1.1 工具 & 产品｜[From Models to Moments: What Developers Built During ExecuTorch Hackathon（从模型到时刻：开发者在 ExecuTorch 黑客松期间构建了什么）](https://pytorch.org/blog/from-models-to-moments-what-developers-built-during-executorch-hackathon/)

北京时间：2026-12-04 03:00:02｜来源类型：官方博客｜事件状态：已公开

**事实**：PyTorch 发布 10 月 17—18 日黑客松的技术成果介绍：MotionVitals AI 用 ExecuTorch/QNN 在 Hexagon NPU 执行姿态模型；Second-Ear 在 Galaxy S25 本地处理通话，团队报告决策延迟约 215—423 毫秒；另有离线语音与手势家居控制项目。

**重要性**：这些具体应用展示了同一部署框架跨计算设备、手机与 IoT 的落地路径，可为端侧模型导出、算子覆盖和隐私边界提供案例。

**风险与限制**：这是本次公开的成果文章，活动本身发生在 10 月；准确率与延迟来自参赛团队，不能当作独立临床验证、生产可用性或其他硬件的实测。

### 1.2 模型 & 技术｜[\[Transport\] Add batched reads and writes to the transport API (#205093)（\[Transport\] 向传输 API 添加批量读写（#205093））](https://github.com/pytorch/pytorch/commit/c801aee77b2b1e0ad8073c9026eabe738da436b2)

北京时间：2026-12-04 05:00:07｜来源类型：官方主干 commit｜事件状态：已进入主干

**事实**：Transport 新增 read_batch/write_batch 及异步接口，一个批次可覆盖多个对端，以一个 Work 表示完成；中途派发失败时先等待已启动传输结束，再报告错误，timeout 覆盖整个批次。

**重要性**：为分布式训练和推理的数据交换提供批量入口，并明确失败后缓冲区何时可以安全复用。

**风险与限制**：批次不具原子性；所有传输完成也不等于远端应用已消费数据，形状与 dtype 约定仍由应用负责。

### 1.3 模型 & 技术｜[\[CUDA\] Graphs: add rewrite_small_memsets, an opt-in capture-end hook (Python only) (#199392)（\[CUDA\] Graphs：添加 rewrite_small_memsets，一个可选启用的捕获结束钩子（仅 Python）（#199392））](https://github.com/pytorch/pytorch/commit/4dee3fadea97c0a1f5771d6a90c9af6a0c38738f)

北京时间：2026-12-04 02:39:51｜来源类型：官方主干 commit｜事件状态：已进入主干

**事实**：CUDA Graphs 增加默认不注册的 rewrite_small_memsets 钩子，把不超过默认 8192 字节的合格 memset 节点改为 fill 内核，并保留依赖。作者在 RTX PRO 6000 Blackwell 的 32 组 mul/zero 图上，4 KiB 配置回放由 131 降至 53 微秒。

**重要性**：针对短内核间的小块清零减少图回放开销，提供按实际测量启用的优化接口。

**风险与限制**：仅 Python，要求 cuda-bindings 和驱动满足 CUDA 13.2+；收益依赖调度与图结构，普通 eager zero_ 不变。无 memset 的大图捕获也有额外遍历成本。

### 1.4 模型 & 技术｜[\[inductor\] Let a backend opt into logical-index arg reductions (#207500)（\[inductor\] 允许后端选择启用逻辑索引 arg 归约（#207500））](https://github.com/pytorch/pytorch/commit/3d719dd53a53de5b811ef7b3609641d5f27700df)

北京时间：2026-12-04 01:13:41｜来源类型：官方主干 commit｜事件状态：已进入主干

**事实**：Inductor 增加 BackendFeature.LOGICAL_INDEX_ARGREDUCE，让后端声明多维 argmin/argmax 和池化偏移按“数值、行主序索引”对归约，避免循环重排改变所返回的索引；已有按名称选择的后端行为保留。

**重要性**：把索引语义能力暴露给树外后端，直接关系到模型导入后端与调度器协作的正确性。

**风险与限制**：后端必须真正实现成对归约才能启用；该接口出现不代表 Helion 或任意 RISC-V 后端已获得对应能力。

### 1.5 模型 & 技术｜[\[executorch\]\[native\] Add a batching executor for native-backend packages（\[executorch\]\[native\] 为原生后端包添加批处理执行器）](https://github.com/pytorch/executorch/commit/7886584ee6754a2611708e8b7bc64ba6b8d52764)

北京时间：2026-12-03 12:59:47｜来源类型：官方主干 commit｜事件状态：已进入主干

**事实**：ExecuTorch 新增 NativeExecutor，让原生引擎的 .ptn 包接入 extension/llm/batching 的调度、前缀缓存和会话管理；同一前向可携带多个会话的 token，并选择需要的 logits。

**重要性**：把原来逐请求执行的原生后端连接到连续批处理服务链路，为 CPU 等原生引擎提供公共执行接口。

**风险与限制**：要求按 offgraph_cache 与 selected logits 约定导出的包，不接受 prepared embeddings；作者只报告 M4 Max 上 11 项功能测试通过，未提供通用端到端吞吐结论。

### 1.6 工具 & 产品｜[feat(runtime): add global engine profiling controls（feat(runtime)：添加全局引擎性能分析控制）](https://github.com/pytorch/TensorRT/pull/4766)

北京时间：2026-12-03 14:19:29｜来源类型：官方 PR｜事件状态：已合并

**事实**：Torch-TensorRT 增加进程级性能分析开关、输出格式与路径控制；引擎在执行前同步全局配置代次，支持 Perfetto/TREX，并在锁内处理可能重建执行上下文的状态变更。

**重要性**：让多引擎推理的观测配置可以统一控制，同时明确运行时状态变化与执行上下文的同步边界。

**风险与限制**：这是性能分析控制能力，并非推理加速；切换分析状态可能触发同步和上下文变化，不能把带分析的时延直接当作正常服务时延。

## 二、LLVM/MLIR 最新进展

### 2.1 深度洞见｜[\[RFC\] Support --sysroot= for ${arch}-windows-msvc targets（\[RFC\] 为 ${arch}-windows-msvc 目标支持 --sysroot=）](https://discourse.llvm.org/t/rfc-support-sysroot-for-arch-windows-msvc-targets/91650/52)

北京时间：2026-12-04 03:21:33｜来源类型：官方论坛｜事件状态：讨论新进展

**事实**：RFC 希望为 Windows MSVC 目标提供 --sysroot= 下的 SDK/工具链寻址约定。12 月 3 日 AaronBallman 转述 Clang Area Team 结论：尚无清晰社区共识，因此拒绝本轮 RFC；这也不等于社区形成了反对共识，未来仍可提交新提案。

**重要性**：明确了跨平台可重定位工具链的当前设计状态，避免把长期讨论误读为 Clang 已接受接口。

**风险与限制**：这是讨论结论，不是现有 --sysroot= 功能被删除，也不表示替代方案均不可行。

### 2.2 深度洞见｜[Looking for Affine dialect reviewers/maintainers（寻找 Affine 方言的审阅者/维护者）](https://discourse.llvm.org/t/looking-for-affine-dialect-reviewers-maintainers/92990/16)

北京时间：2026-12-04 03:13:16｜来源类型：官方论坛｜事件状态：讨论新进展

**事实**：原主题讨论 Affine 审阅能力不足与长期维护负担。12 月 3 日 dcaballe 具体提议弃用 Affine Super Vectorizer：其活跃开发多年停滞、功能有限，且发言者不知有依赖它的生产用例；若无重大异议，愿另发 RFC。

**重要性**：把笼统的维护压力收敛为具体组件的生命周期议题，值得使用 Affine/向量化流水线的编译团队跟踪。

**风险与限制**：尚未发布正式弃用 RFC 或删除决定，不能写成整个 Affine 方言已退出，也不能把发言者未知用例解释成没有用户。

### 2.3 深度洞见｜[\[RFC\] Communicating Array Extents to LLVM Using llvm.assume.chained（\[RFC\] 使用 llvm.assume.chained 向 LLVM 传递数组范围）](https://discourse.llvm.org/t/rfc-communicating-array-extents-to-llvm-using-llvm-assume-chained/92820/17)

北京时间：2026-12-04 02:07:52｜来源类型：官方论坛｜事件状态：讨论新进展

**事实**：提案通过返回原指针的 llvm.assume.chained，把数组维度、步长等信息带入去线性化与依赖分析。新回复要求先明确 operand bundle 的分配对象范围、下标有符号性、违反保证是否产生 UB，以及优化时何时丢弃；并建议评估现有 IR 框架能覆盖多少收益。

**重要性**：这影响 Fortran/Flang 到 LLVM 的数组语义保留，也是任何向优化器传递边界事实的前端需要解决的契约。

**风险与限制**：尚属 IR 设计争论；不能把前端已知条件直接当作 LLVM 语义，也不能声称新 intrinsic 已被接受。

### 2.4 工具 & 产品｜[\[RELEASE\] COBOL frontend for LLVM（\[RELEASE\] LLVM 的 COBOL 前端）](https://discourse.llvm.org/t/release-cobol-frontend-for-llvm/93055/1)

北京时间：2026-12-03 07:11:10｜来源类型：官方论坛｜事件状态：0.0.1 发布声明

**事实**：作者宣布 coblang 0.0.1：COBOL 前端通过 MLIR 20/23 进入 LLVM 20/23，并提供用 Rust 编写、兼容 libcob/libgcobol ABI 的运行时。原帖列出 56 份 manifest、2527 项一致性测试。

**重要性**：为传统语言接入 MLIR 提供新的前端与运行时组合，可观察其语言语义、ABI 与多版本 MLIR 维护方式。

**风险与限制**：这是项目作者的早期发布声明；测试覆盖和性能为作者自报，不能推导完整 COBOL 兼容或生产迁移已经验证。

### 2.5 模型 & 技术｜[\[midend\]\[XSAIAME\] Lower Linalg matmul to XSAIAME with complete-tile tensor tiling（\[midend\]\[XSAIAME\] 使用完整分块张量分块将 Linalg matmul 降低到 XSAIAME）](https://github.com/buddy-compiler/buddy-mlir/pull/1093)

北京时间：2026-12-03 16:00:19｜来源类型：官方 PR｜事件状态：已合并

**事实**：Buddy 合入两个 pass：先在张量语义下把 linalg.matmul 切为完整 XSAIAME 分块，只给尾块零填充；再把合格静态 buffer matmul 降为 load/mma/store。M、N 为 128，K 随元素位宽确定；B 可按行主序读取而无需预重排。

**重要性**：补齐 Linalg 到 XSAI 矩阵指令的中端链路，对 Buddy 的 RISC-V 模型编译具有直接价值。

**风险与限制**：仅接收限定类型、索引映射、内存空间和步长；C 不能与 A/B 别名，不合格运算保留原路径。Qwen3 端到端 prefill 是另一个尚未合并提案，不能一并宣布上线。

### 2.6 模型 & 技术｜[\[TorchOnnxToTorch\] Reject LSTM peepholes and RNN clip（\[TorchOnnxToTorch\] 拒绝 LSTM peephole 和 RNN clip）](https://github.com/llvm/torch-mlir/pull/4941)

北京时间：2026-12-03 10:59:35｜来源类型：官方 PR｜事件状态：已合并

**事实**：Torch-MLIR 对此前会被静默忽略的 LSTM peephole 输入 P 和 RNN clip 属性改为匹配失败；差异同时统一循环网络的 clip 属性诊断，避免导入后继续计算错误结果。

**重要性**：将不支持的 ONNX 循环网络语义显式暴露给模型导入链路，对 ATen/FX—Torch-MLIR 编译团队有直接正确性价值。

**风险与限制**：本次是拒绝不支持的输入，并未实现 peephole 或 clip 计算；用户可能遇到原来能编译、现在明确失败的模型。

### 2.7 模型 & 技术｜[\[Core\] Plugin registry（\[Core\] 插件注册表）](https://github.com/iree-org/iree/pull/25344)

北京时间：2026-12-03 16:23:10｜来源类型：官方 PR｜事件状态：已合并

**事实**：IREE 新增共享 hookspec/hookimpl 标记及基于 entry point 的插件发现；包可向编译或运行驱动注册工厂，重名映射会被拒绝，重依赖留到工厂实际调用时再导入。

**重要性**：允许框架导入器与树外后端配置随独立包扩展驱动，降低部署链路与 IREE 主仓库的耦合。

**风险与限制**：这是插件基础设施，不等于所有驱动或树外后端都已完成接入；新增 pluggy 依赖，插件命名冲突需要显式处理。

### 2.8 模型 & 技术｜[\[2/7\]\[PISA\] Add PISA IR intrinsics, address-space utilities, calling convention（\[2/7\]\[PISA\] 添加 PISA IR 内建函数、地址空间工具、调用约定）](https://github.com/llvm/llvm-project/pull/214096)

北京时间：2026-12-04 05:33:13｜来源类型：官方 PR｜事件状态：已合并

**事实**：LLVM 的 PISA 系列合入第 2/7 部分，增加 IR intrinsic 定义、地址空间辅助设施与调用约定的基础表示，并配套测试。

**重要性**：为后续后端接入提供 IR 层接口，属于编译器架构扩展的明确阶段。

**风险与限制**：这是系列中的一部分，不能据此声称完整 PISA 编译、运行时或硬件支持已经完成；性能和部署情况尚不能由这一阶段确定。

## 三、Triton & TileLang 技术动态

### 3.1 模型 & 技术｜[Combine Tile Code and SIMT Library Calls in One Kernel with NVIDIA CUDA Tile（使用 NVIDIA CUDA Tile 在一个内核中结合 Tile 代码与 SIMT 库调用）](https://developer.nvidia.com/blog/combine-tile-code-and-simt-library-calls-in-one-kernel-with-nvidia-cuda-tile/)

北京时间：2026-12-04 02:00:00｜来源类型：官方博客｜事件状态：已公开

**事实**：CUDA 13.5 介绍 Tile/SIMT 互操作预览：编译器查询库的 .tilelib，按形状、类型、目标 GPU 选择 SIMT 实现，安排线程布局、共享内存和屏障，再链接为单个 tile 内核；示例涉及 MathDx Tile、NVSHMEM 和 Warp。

**重要性**：让 tile 编程复用已有 SIMT 库，减少拆成多个内核后经全局内存交换中间结果的需求，是 Triton/TileLang 相邻编程模型的重要接口变化。

**风险与限制**：API 仍处预览，库与 CUDA 版本必须匹配；CUDA 13.5 只支持 tilelib 提供的函数，调用用户自有 __device__ 函数仍是后续计划。

### 3.2 深度洞见｜[\[Feature\]: Where should guarded K3 FP16 GEMM specialization live?（\[Feature\]：带保护条件的 K3 FP16 GEMM 专化应该放在哪里？）](https://github.com/RuyiAI-Stack/triton-riscv/issues/151)

北京时间：2026-12-03 23:38:02｜来源类型：项目设计议题｜事件状态：设计提案

**事实**：新议题比较两条路线：在编译降低时调整 K3 操作数打包，或在能证明整算子等价的入口选择带保护条件的整 GEMM 实现。单形状 M=512、N=256、K=2048 的八核 K3 实验中，32 列 B 打包相对 64 列的两组中位时间由 2.208/2.180 降到 1.640/1.567 毫秒。

**重要性**：把整算子调用与 tile 级 linalg.matmul 的语义区别明确化，直接关系到 RuyiAI 后端、Buddy 布局选择与算子库职责。

**风险与限制**：这是设计提案，数据来自专用整 GEMM 内核且每次含重打包，不是当前主干编译器加速。把整算子实现替换到每个部分 matmul 会重复工作并改变语义；尚无模型级或其他形状收益。

### 3.3 模型 & 技术｜[\[GSan\] Track a separate async proxy vector clock（\[GSan\] 跟踪独立的异步代理向量时钟）](https://github.com/triton-lang/triton/pull/12754)

北京时间：2026-12-04 00:41:39｜来源类型：官方 PR｜事件状态：已合并

**事实**：GSan 分离通用与 async proxy 向量时钟，只有对应全局代理 fence 才发布到异步时钟；release/acquire 仅传播通用时钟。Gluon 新增 fence_async_global，并用独立代理访问历史检测缺失或位置错误的 fence。

**重要性**：修正 TMA 访问与跨 CTA 交接中的漏报条件，扩展竞态检查对 GPU 内存模型的表达。

**风险与限制**：仍把异步操作同步化处理，缺失 async wait 的检测是另一项工作；作者说明 12 月 3 日 rebase 后未重跑原生/GPU 测试，先前通过数据不能冒充该 head 的重测。

### 3.4 模型 & 技术｜[\[Membar\] Track shared and global completion separately（\[Membar\] 分别跟踪共享内存和全局内存的完成）](https://github.com/triton-lang/triton/pull/13048)

北京时间：2026-12-03 23:34:25｜来源类型：官方 PR｜事件状态：已合并

**事实**：Membar 按地址空间跟踪完成状态，让只涉及全局 tensor map 的 acquire 不必因为共享计数器初始化而单独占用一道屏障；会覆盖待完成 copy 源的全局写仍要求两类完成。

**重要性**：在保留内存顺序的前提下减少冗余同步，给流水内核的屏障放置提供更精确条件。

**风险与限制**：适用性取决于访问空间与冲突关系，不能一概删除 barrier。关联 TMEM 改动仅在同一 descriptor、warp 和发布要求下，允许 store wait 覆盖较早 load。

关联原始变更：[\[Membar\] Let a TMEM store wait cover earlier pipelined accesses](https://github.com/triton-lang/triton/pull/13045)。

### 3.5 模型 & 技术｜[\[backend\] Reduce improment（\[backend\] 归约改进）](https://github.com/RuyiAI-Stack/triton-riscv/pull/142)

北京时间：2026-12-03 13:30:52｜来源类型：官方 PR｜事件状态：已合并

**事实**：Triton-RISC-V 在 allow_fp_reassoc 启用、目标为 x86_64/AMD64/riscv64 且不走 IME 流水线时，开启连续行求和重关联，并加入可配置 row_sum_vector_width，默认 16。

**重要性**：为 CPU/RISC-V 归约降低增加明确的向量化选择，与团队本地推理内核优化直接相关。

**风险与限制**：浮点重关联需要显式允许，可能改变舍入次序；作者称两类平台超过 PyTorch，但未给出可完整复现的量化数据，因此不报道通用倍数或模型收益。

### 3.6 模型 & 技术｜[\[JIT\] Speed up eager kernel lookup and phase-2 key extraction（\[JIT\] 加快 eager 内核查找和第二阶段键提取）](https://github.com/tile-ai/tilelang/pull/4636)

北京时间：2026-12-03 12:54:18｜来源类型：官方 PR｜事件状态：已合并

**事实**：TileLang 把不变 buffer 元数据提前保存，并在热缓存命中路径使用按签名顺序的参数槽，避免逐次 TVM FFI 查询和字典物化。作者定位 GB200/Grace 上每次 eager 调用约 12—19 微秒的 Python/FFI 开销。

**重要性**：针对大量短内核启动时的主机派发瓶颈优化，价值在于减少调度开销而非改变 GPU 内核数学。

**风险与限制**：正文数字是原瓶颈的特定环境测量，不能直接视为所有调用节省相同时间；缓存键不能持有运行时 Tensor，防止设备内存被意外保留。

### 3.7 模型 & 技术｜[\[Intel\] Use the per-target GRF register size and gate HoistLayoutConversions on the points a hoist newly spans（\[Intel\] 使用各目标的 GRF 寄存器大小，并按提升后新跨越的位置约束 HoistLayoutConversions）](https://github.com/intel/intel-xpu-backend-for-triton/pull/8820)

北京时间：2026-12-04 00:41:34｜来源类型：官方 PR｜事件状态：已合并

**事实**：Intel Triton 后端从设备子组信息获得 32/64 字节 GRF 大小，修正寄存器压力预算；HLC 按布局转换提升后新增跨越点的峰值判断是否超预算，替换多个旧启发式门槛。

**重要性**：修正 PVC、Xe2 及后续目标上把 64 字节寄存器按 32 字节计算的模型偏差，影响布局转换与活跃区间优化。

**风险与限制**：预算随目标、warp 数和 GRF 模式变化，部分阈值增加而部分减少；这是成本模型与决策规则变更，不提供跨平台性能保证。

## 四、RISC-V 核心新闻

### 4.1 模型 & 技术｜[riscv: dts: spacemit: k3-com260: keep dldo4 enabled（riscv：dts：spacemit：k3-com260：保持 dldo4 启用）](https://www.cve.org/CVERecord?id=CVE-2026-142919)

北京时间：2026-12-03 11:25:58｜来源类型：Linux CNA 漏洞公告｜事件状态：CVE 已公开；记录列明修复

**事实**：Linux CNA 公开 CVE-2026-142919：K3 CoM260 的 dldo4 只有 regulator-boot-on、缺少消费者描述，可能在清理未使用 regulator 时断电；在带 RTL8852BE 的指定开发板启用 pcie4_rc 可触发 CPU hard-lock。记录列出受影响分支及修复提交。

**重要性**：这是 K3 PCIe/无线模块部署中可复现的板级供电与内核交互问题，关系到设备稳定性和发行版修复核对。

**风险与限制**：本次事件为 CVE 公开，而非当天首次编写补丁；记录列出 7.3.6 与 7.4-rc1 等修复界线，发行版回移状态仍需核对。不能推断所有 K3 板卡、内核或外设组合都受影响。

### 4.2 工具 & 产品｜[0.55.0](https://github.com/ruyisdk/ruyi/releases/tag/0.55.0)

北京时间：2026-12-03 18:28:33｜来源类型：官方 Release｜事件状态：已发布

**事实**：Ruyi 发布 0.55.0 正式 Release，提供单文件二进制及镜像入口，并推荐通过 PyPI 安装；单文件二进制必须准确重命名为 ruyi。

**重要性**：为 RISC-V 工具链与软件环境管理提供正式部署基线，团队可据此固定版本。

**风险与限制**：beta.20261120 到正式版的 compare 只列版本号提升，Release 未单列新的硬件或工具链支持。

### 4.3 工具 & 产品｜[Release v2026.12.r2（发布 v2026.12.r2）](https://github.com/OpenXiangShan/NEMU/releases/tag/v2026.12.r2)

北京时间：2026-12-03 11:19:26｜来源类型：官方 Release｜事件状态：已发布

**事实**：NEMU 发布 12 月第 2 版预编译参考模型，资产覆盖 xs、xs-dual、xs-kmhv2、xs-kmhv2-dual 的 ref/ref-debug；变更记录列出完整中断 cause 位宽支持与 AIA vstopi 零值检查。

**重要性**：把中断语义修正纳入可供差分验证使用的共享对象，便于香山相关验证环境固定参考基线。

**风险与限制**：构建平台与兼容范围以 Release 为准；这不是实际芯片通过认证，也不能证明任意配置均有对应资产。

### 4.4 模型 & 技术｜[Add CVA6 cv64a6_imafdc_sv39 config and CI（添加 CVA6 cv64a6_imafdc_sv39 配置和 CI）](https://github.com/riscv/riscv-arch-test/pull/3041)

北京时间：2026-12-03 09:26:07｜来源类型：官方 PR｜事件状态：已合并

**事实**：架构测试新增 cv64a6_imafdc_sv39_hpdcache 配置，固定 CVA6 81245a47，并复用共享运行脚本。作者报告 676 项中 659 项通过，17 项已知问题通过具备 issue 链接的排除项处理。

**重要性**：扩展到具备 Sv39、M/S/U 模式的 CVA6 配置，使团队可以用统一架构测试观察该配置的指令与特权行为。

**风险与限制**：报告明确存在 17 项失败，不能表述为全面通过认证；InterruptsSm 只缩小特定优先级测试的排除范围，其他测试仍运行。

### 4.5 模型 & 技术｜[Ensure that reads of `mstatus`, `mie`, `mideleg` and `medeleg` take into account changes to `misa`.（确保读取 `mstatus`、`mie`、`mideleg` 和 `medeleg` 时考虑 `misa` 的变化。）](https://github.com/riscv/sail-riscv/pull/2121)

北京时间：2026-12-04 04:09:21｜来源类型：官方 PR｜事件状态：已合并

**事实**：Sail 在写入 misa 后重新约束 mstatus、mie、mideleg、medeleg 的合法值，覆盖清除 misa.S/H 等扩展状态时的 CSR 行为。

**重要性**：修正 ISA 参考模型的特权状态联动，避免验证时把已关闭扩展的状态作为可观察行为继续使用。

**风险与限制**：这是参考模型修正，不是硬件勘误结论，也不代表所有 RTL 实现已经同步验证。

### 4.6 模型 & 技术｜[configs: Add the opt-in RISC-V Matrix build and CPU configuration（configs：添加可选启用的 RISC-V Matrix 构建和 CPU 配置）](https://github.com/OpenXiangShan/GEM5/pull/1367)

北京时间：2026-12-03 10:59:34｜来源类型：官方 PR｜事件状态：已合并

**事实**：香山 GEM5 新增可选 Matrix 构建与 KMHV2 全系统配置，MatrixXiangshanCore 包含配置/释放、CSR、计算、访存队列，并通过私有 1 KiB 两路缓存接共享 L2，配套构建与 NEMU difftest 指南。

**重要性**：把矩阵扩展从指令与模型推进到可运行的全系统仿真配置，可支持软件栈集成与访存行为研究。

**风险与限制**：标准 RISC-V 构建仍禁用 Matrix，预设限单核单硬件线程；这是仿真而非流片或真实芯片性能。启用前后基线一致仅针对作者列出的 CoreMark/RVV 用例。

### 4.7 模型 & 技术｜[Fix LR/SC and consecutive AMOs, and the AXI and OBI agents（修复 LR/SC 和连续 AMO，以及 AXI 和 OBI agent）](https://github.com/openhwfoundation/cva6/pull/3796)

北京时间：2026-12-03 23:50:21｜来源类型：官方 PR｜事件状态：已合并

**事实**：CVA6 把 LR 恢复到 AMO 路径，避免无法建立 reservation、SC 始终失败；同时修复连续 AMO 缓冲及 HPDcache 握手，并调整 AXI/OBI 验证 agent 的原子响应行为。

**重要性**：修复会使 lrsc 测试无法结束的严重原子操作正确性问题，影响依赖同步原语的软件与验证结论。

**风险与限制**：修改同时涉及 RTL 与测试平台，必须使用匹配版本；不能把测试平台修复等同于所有芯片实现已无原子性缺陷。

### 4.8 模型 & 技术｜[\[RISC-V\]\[MC\]\[RVY\] Add support for RVY loads/stores（\[RISC-V\]\[MC\]\[RVY\] 添加对 RVY 加载/存储的支持）](https://github.com/llvm/llvm-project/pull/177073)

北京时间：2026-12-04 04:59:15｜来源类型：官方 PR｜事件状态：已合并

**事实**：LLVM MC 增加 RVY capability-wide ly/sy 等加载存储，并让现有 I/Zc* 指令按硬件模式使用 YLEN 或 XLEN 基址；同一汇编助记符可承载 capability 与兼容模式。

**重要性**：将实验性 RISC-V capability 指令的指针授权语义落实到汇编器表示，为安全软件栈与后续扩展降低重复定义。

**风险与限制**：范围是 MC/汇编支持，不能推导完整代码生成、操作系统或硬件可用；关联规范适配仍为实验 RVY 0.9.11。

关联原始变更：[\[RISC-V\]\[MC\]\[RVY\] Update to v0.9.11 specification and add Zcy](https://github.com/llvm/llvm-project/pull/248355)。

### 4.9 模型 & 技术｜[feat(g1): use the FP16 SONIC decoder on K3（feat(g1)：在 K3 上使用 FP16 SONIC 解码器）](https://github.com/spacemit-robotics/humanoid_unitree_g1/pull/37)

北京时间：2026-12-03 16:23:09｜来源类型：官方 PR｜事件状态：已合并

**事实**：G1 的 g1.yaml 默认切换到 model_decoder_fp16.onnx，保留 FP32 routed encoder、planner 和 RGBD 配置。关联 model_zoo_rl 改动在 RISC-V ONNX Runtime 会话初始化失败时尝试注册 SpaceMIT CPU 自定义算子库并重试。

**重要性**：打通 K3 机器人控制策略中 FP16 解码器的模型资产与算子运行时依赖，是具体的部署链路变化。

**风险与限制**：需要提供 libonnxruntime_spacemit_cpu_ops.so 的 ORT 包与单独分发的匹配权重；作者只报告 SDK 构建和四次 K3 闭环仿真，不能声称实机运动或端到端加速已经验证。

关联原始变更：[feat(rl): load optional SpaceMIT CPU operators for ONNX models](https://github.com/spacemit-com/model_zoo_rl/pull/19)。

## 五、AI 业界重磅

### 5.1 重磅｜[Molmo 3: Bringing 3D understanding and grounding to an open vision-language model（Molmo 3：为开放视觉语言模型带来 3D 理解与定位）](https://huggingface.co/blog/allenai/molmo3)

北京时间：2026-12-03 23:55:32｜来源类型：官方博客｜事件状态：已公开

**事实**：Ai2 发布 Molmo 3 的 4B/8B 权重、训练数据与代码，把深度、表面方向、多视图对应、点选及分割整合进视觉语言模型，并提供支持点选/分割头的 vLLM 实现与 11 个新数据集、11 个评测基准。

**重要性**：开放范围覆盖模型、数据与训练代码，使空间理解与机器人视觉研究能够检查和改造同一条技术链路。

**风险与限制**：结果来自发布方评测；部分分割任务仍落后专用 SAM 3，长视频能力有小幅下降。机器人结果主要为仿真/基准，不等于实机通用自主能力。

### 5.2 重磅｜[Introducing MedGemma 2: our most advanced open model for healthcare（推出 MedGemma 2：我们最先进的医疗开放模型）](https://blog.google/innovation-and-ai/technology/health/medgemma-2/)

北京时间：2026-12-04 01:00:00｜来源类型：官方博客｜事件状态：已公开

**事实**：Google 发布基于 Gemma 4 的 MedGemma 2，包括总参数 26B、激活 4B 的 MoE 版本和面向设备的 E4B；新增围绕 FHIR 病历查询、临床评分计算与机构指南引用的工具使用能力，支持本地部署。

**重要性**：把医疗模型从单次问答扩展到能适配机构数据与工具的工作流基础，突出数据留在本地和开发者可定制。

**风险与限制**：官方要求临床人员监督、面向实际场景的适配与验证；模型发布不等于医疗设备获批，也不能替代临床判断。

### 5.3 模型 & 技术｜[VisionPsy2: Pushing the Sub-1B Frontier for On-Device VLMs（VisionPsy2：推进端侧 VLM 的亚 1B 前沿）](https://huggingface.co/blog/qvac/visionpsy2-blog)

北京时间：2026-12-03 13:01:31｜来源类型：官方博客｜事件状态：已公开

**事实**：Tether AI Research 发布基于 Qwen3.5-0.8B 的 VisionPsy2-850M 与 490M，提供 safetensors/GGUF；490M 结合深度、MLP 宽度和词表裁剪，再蒸馏恢复。官方在 Galaxy S26+ 报告两版回答约 4 秒与 2.9 秒、内存约 1.2/0.8 GB。

**重要性**：给端侧多图、多轮视觉理解提供不同内存预算下的开放权重选择，也公开了压缩与后训练路线。

**风险与限制**：速度与评测均来自发布方特定设备和流程，不能泛化为所有手机；发布页同时说明研究/教育用途与模型局限，实际部署需核对模型卡。

### 5.4 模型 & 技术｜[Enable Reasoning-Based Robotic Navigation with NVIDIA Alpamayo（使用 NVIDIA Alpamayo 实现基于推理的机器人导航）](https://developer.nvidia.com/blog/enable-reasoning-based-robotic-navigation-with-nvidia-alpamayo/)

北京时间：2026-12-03 23:00:00｜来源类型：官方博客｜事件状态：已公开

**事实**：NVIDIA 介绍新的 Alpamayo 2 Edge for robotics：2B VLA 根据相机与自然语言预测导航路点，支持最多四路相机；同时提供面向人形机器人导航的 SFT 配方和组合驾驶专家的 MoE 训练配方。

**重要性**：把原面向车辆的导航模型扩展到更多机器人形态，并将相机视角、运动约束和任务示范纳入适配流程。

**风险与限制**：路点还需独立全身控制器执行，文中闭环评测主要在仿真中；不能据此声称任意机器人无需适配即可自主运动。

### 5.5 深度洞见｜[How we measure alignment（我们如何衡量对齐）](https://openai.com/index/how-we-measure-alignment)

北京时间：2026-12-03 20:00:00｜来源类型：官方博客｜事件状态：已公开

**事实**：OpenAI 公开其对齐测量的三类方法：静态已知风险评测、训练与部署中的行为观测、用 AI agent 对抗审计；强调组合证据，并讨论评测识别、监控漏检和合成环境的外部有效性。

**重要性**：为评估长任务智能体提供超出单一分数的测量框架，明确安全指标与真实部署行为之间需要持续校准。

**风险与限制**：这不是“模型已完全对齐”的证明；发现一次对抗失败不能估计生产发生率，监控和防护本身也会改变可观察行为。

### 5.6 深度洞见｜[How to Validate an AI Factory Software Stack Ahead of Hardware Delivery（如何在硬件交付前验证 AI 工厂软件栈）](https://developer.nvidia.com/blog/how-to-validate-an-ai-factory-software-stack-ahead-of-hardware-delivery/)

北京时间：2026-12-04 01:56:44｜来源类型：官方博客｜事件状态：已公开

**事实**：NVIDIA 公布 Mokka 配合 DSX Air 的软件栈验证路径：CPU 节点模拟 NVML、sysfs、设备节点与内核模块状态，让未修改的 GPU Operator、DRA、DCGM 等组件测试拓扑、资源分配和故障处理。

**重要性**：把 Kubernetes GPU 集群的控制面与运维验证前移到硬件到货之前，可用于 CI 与交付演练。

**风险与限制**：这是一篇集成技术指南；Mokka 模拟基础设施接口，不执行 CUDA 内核或真实数据搬运，不能用它证明 GPU 性能或硬件故障率。

### 5.7 工具 & 产品｜[Introducing mid-conversation instructions in the Gemini API（推出 Gemini API 中的对话中途指令）](https://blog.google/innovation-and-ai/technology/developers-tools/gemini-api-mid-conversation-updates/)

北京时间：2026-12-04 02:00:00｜来源类型：官方博客｜事件状态：已公开

**事实**：Gemini API 的 Interactions API 公开预览支持 system_input，在不改写顶层指令和已有前缀的情况下追加会话规则、添加或移除函数工具，保留前面轮次的缓存；覆盖 v1beta 上的 Gemini 4 模型。

**重要性**：为长程 agent 动态调整权限与工具提供结构化接口，减少因修改会话开头而重新处理整段历史的成本。

**风险与限制**：当前只支持函数工具更新，不支持 MCP server tools；仍是预览，输入 token 按正常费率计费，Gemini Enterprise Agent Platform 支持属于后续计划。

### 5.8 工具 & 产品｜[Release v0.7.7rc1（发布 v0.7.7rc1）](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.7rc1)

北京时间：2026-12-03 14:00:41｜来源类型：官方 Release｜事件状态：预发布

**事实**：FlashInfer 发布 0.7.7rc1，Release 汇总 Hopper FP16/BF16 prefill 静默数值错误修正、NCCL EP 0.3 控制、SM12x gathered-row BF16×NVFP4 GEMV，以及 NVFP4 稀疏 prefill 等变化。

**重要性**：将低精度、通信和正确性变更汇入可固定的候选版本，为推理基础设施升级提供明确测试对象。

**风险与限制**：这是 rc1 预发布；不同算子受 GPU 架构与后端条件限制，Release 汇总不等于所有组合已完成生产验证，升级仍需验证本地工作负载。

## 六、总结与趋势观察

1. **编译扩展接口正在变得更显式。** [Inductor 的后端归约能力声明](https://github.com/pytorch/pytorch/commit/3d719dd53a53de5b811ef7b3609641d5f27700df)与 [IREE 插件注册表](https://github.com/iree-org/iree/pull/25344)分别把索引语义和扩展发现变为接口契约；[K3 GEMM 议题](https://github.com/RuyiAI-Stack/triton-riscv/issues/151)进一步说明整算子选择与 tile 降低不能混用。

2. **RISC-V 矩阵链路同时推进编译、仿真与应用集成。** [Buddy 的完整分块降低](https://github.com/buddy-compiler/buddy-mlir/pull/1093)和 [GEM5 Matrix 配置](https://github.com/OpenXiangShan/GEM5/pull/1367)提供编译与全系统研究入口；[G1 FP16 解码器接入](https://github.com/spacemit-robotics/humanoid_unitree_g1/pull/37)展示模型资产、自定义算子库和控制配置之间的部署依赖。它们分别代表不同环节，不能合并推导为同一硬件平台已完成端到端验证。

3. **开放模型向空间能力与设备预算分化。** [Molmo 3](https://huggingface.co/blog/allenai/molmo3)开放空间理解数据与模型，[VisionPsy2](https://huggingface.co/blog/qvac/visionpsy2-blog)围绕亚 1B 内存预算压缩视觉模型；[MedGemma 2](https://blog.google/innovation-and-ai/technology/health/medgemma-2/)则同时覆盖本地服务器与设备规格。可部署范围仍受任务、硬件与验证要求约束。

## 附录：信源说明

主要来源为 PyTorch、OpenAI、Google、NVIDIA、Ai2 与 Tether AI Research 的原始技术文章，LLVM/PyTorch 项目社区的具体消息，Linux CNA 的公开漏洞记录。项目版本与实现记录来自 Buddy、Torch-MLIR、IREE、LLVM、Triton、TileLang、RuyiAI、RISC-V Sail/ACT、NEMU、CVA6 和进迭官方仓库。

版本候选、实验性扩展和社区提案按其公开状态呈现；厂商或作者测试只适用于原文列出的软硬件与工作负载，仿真结果不等于实机认证，模型开放也不等于生产适用性。

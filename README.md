# pytorch-at75 — PyTorch 2.8 CUDA 在 sm_75（TU104）上的构建树

目标：把上游 Hackintosh-cuda 已验证的「PyTorch 2.8 + 自研 CUDA 用户态」链路
（原实验在 RTX 3080 / sm_86）移植到本机 RTX 2070 Super Max-Q（sm_75）。
上游文档：`~/nvidia-macos/driver-repo/cuda/experiments/PYTORCH-{TOOLCHAIN,C10,ATEN}.md`。

## 目录

| 路径 | 内容 |
|---|---|
| `src/` | PyTorch v2.8.0（gitee 镜像浅克隆，commit `ba56102`），已打 darwin-cuda + `support/pytorch-darwin-cuda-codegen.patch`。后者引入单架构构建开关 `TORCH_NVK_CUDA_SINGLE_ARCH`（旧名 `TORCH_NVK_CUDA_SM86_ONLY`，上游 sm_86 原型期历史命名；语义是**单架构开关**：跳过 CUTLASS 的 SM89/90/100/120 额外架构变体，只构建 `TORCH_CUDA_ARCH_LIST` 指定的一档——本树按 7.5 构建，与目标卡架构号无关） |
| `src/third_party/*` | 子模块源码（fmt/pybind11/cpuinfo/cutlass/NVTX/pocketfft/cudnn_frontend/onnx/eigen/protobuf + nlohmann 单头），cutlass 已打 libcxx 补丁 |
| `support/` | `nvk-cuda-toolkit.cmake`（架构改成 `${NVK_CUDA_ARCH}`，默认 75）、`nvk-clang-cuda-rules.cmake`、`nvrtc-include/`、`cudnn-include/`（**官方 cuDNN 9.29.0.40 全套 18 头**，取自 conda-forge `libcudnn-dev`；裁剪版整套备份在同级 `cudnn-include.nvk-subset.bak`） |
| `15-cudnn-headers.sh` | 把 `support/cudnn-include/*.h` 逐个软链进 `build/toolkit/include`。官方 cuDNN 头是分层的，`cudnn.h` 用引号相对路径 include 同级子头，编译器按软链**所在**目录搜索，所以子头必须在 toolkit 里各有一份软链 |
| `sdk/bin/` | 26 个 dylib 指向 `driver-repo/targets/sm_75/lib` + 5 个工具（compile-cu-object / llc-shim / ptxjit / make_nvfatbin / verify_host_entries.py，**必须实体拷贝**，compile-cu-object 拒绝软链） |
| `vendor/libnvJitLink.so.12` | 从 `/Library/SkyOneCode/NVK-CUDA/nvJitLink-12.9.86/` 复制（原目录 root-only） |
| `cmake-nvk/` | cmake 4.5.1 副本，已打 `cmake-4.5.1-darwin-cuda.patch` |
| `build/toolkit/` | stage 出来的工具链头目录（133 个头，CUDA_VERSION 12090） |
| `build/probe/` | 工具链探针（已验证：sm_75 配置/编译/真机 PASS 513 元素） |
| `16-extra-headers.sh` | 补 toolkit 缺、但上游无条件 include 的头（目前是 `cuda_profiler_api.h`，取自 `driver-repo/cuda/include`）。幂等 |
| `40-package-python.sh` | 把 CMake 产物组装成可 `import torch` 的 `pyroot/`：补 `torch_global_deps`/`torch_shm_manager` 两个非依赖目标 → 手工编 `_C` 扩展（`stub.c` + `libtorch_python`）→ 拷 Python 包、`torchgen` 与 **`functorch`**（顶层包，`torch.compile` 的 aot_autograd 无条件 import，setup.py 才会写进 wheel）→ 建 `sdk/bin/libcuda.so.1`、`libnvrtc.so.12` 软链 → 冒烟。幂等 |

## 重启后恢复

1. `cd ~/nvidia-macos/pytorch-at75 && . ./env.sh`
2. 配置：`./20-configure.sh`（生成 `build/torch`）
3. 头软链：`./15-cudnn-headers.sh` 与 `./16-extra-headers.sh`（均幂等，重建 toolkit 后必须跑）
4. 构建：`./30-build.sh`（封装 `cmake --build build/torch --target torch_python`，默认 6 路；空载可直接 `JOBS=12 ./30-build.sh`，实测 swap 恒为 0）
5. 组装 Python 树：`./40-package-python.sh`（产出 `pyroot/`）
6. 运行：
   ```
   DYLD_LIBRARY_PATH=$PWD/sdk/bin:$PWD/pyroot/torch/lib PYTHONPATH=$PWD/pyroot python3 -c "import torch;print(torch.cuda.get_device_name(0))"
   ```
   运行期 Python 依赖：`sympy filelock jinja2 networkx fsspec`（缺一个都会在 import 中途报错）

## 已踩过的坑

- GitHub 直连不可用；gitee 镜像支持 `git fetch --depth 1 <sha>`（cutlass 30 秒），tarball 代理 gh-proxy 只有 ~50KB/s。
- protobuf 镜像缺 commit，用 gh-proxy 抓 tarball；nlohmann 无镜像，抓 single_include/json.hpp。
- `compile-cu-object` 校验器检查 `! -L`，软链会被判为缺失。
- nvJitLink 官方库 95MB，原路径 root-only，已复制到 `vendor/`。
- **tarball 导入的源码不会带子模块内容**。构建到哪一步才缺哪一块，表现为 `fatal error: 'X.h' file not found`。本树踩到的：`third_party/kineto`（`USE_KINETO=OFF` 也挡不住 `torch/csrc/autograd/profiler_kineto.cpp` 被编进 torch_cpu，它无条件 include `<ActivityType.h>`）、`third_party/flatbuffers`（`torch/csrc/jit/mobile/flatbuffer_loader.cpp`）、`third_party/cutlass`（`ScaledGroupMM.cu` / `MixedDtypesLinear.cu`，build.ninja 里 348 处 include）、`third_party/cpp-httplib`（`c10d/control_plane/WorkerServer.hpp`，DISTRIBUTED=OFF 才不编）。都按 `.gitmodules` 里的 sha 用 gh-proxy 抓。
- **gh-proxy 会静默截断大 tarball**：cutlass 首次只得 9.7MB（实际 31.5MB），`gzip -t` 才报 unexpected end of file，解压却"看起来"有头文件。判据是 `gzip -t`，别信 tar 的报错级别。
- **链接 `libc10_cuda` 需要 CUDA IPC 内存句柄**。驱动层本来就声明「不支持跨进程映射」，但 libcudart 只导出了 IPC **event** 两个函数，memory 三个是空的 → `undef: _cudaIpcGetMemHandle`。已在 `driver-repo/cuda/{runtime_api.c,cuda_subset.c,include/cuda_runtime_api.h}` 补齐（一律 `CUDA_ERROR_NOT_SUPPORTED`，与既有设计一致），并回灌 `targets/sm_75/lib`。
- **cudnn_frontend 需要完整 cuDNN 9 backend 类型表**，自造裁剪头（`cudnn_backend.h` 仅 7 行占位）过不了 `Conv_v8.cpp` / `MHA.cpp`。手写枚举不可接受（值必须与 `libcudnn_nvk` 实现逐一对齐），改从 conda-forge `libcudnn-dev-9.29.0.40` 取官方头；该版本的 `CUDNN_BACKEND_*`、`CUDNN_ATTR_TENSOR_DATA_TYPE=901`、`CUDNN_TENSOR_NCHW=0` 与本库一致。注意官方 `cudnn.h` 是聚合头，必须整套换，只换 `cudnn_graph.h` 会与扁平版 `cudnn.h` 的枚举重复定义。

- **链接超大型 dylib 时 Xcode 的 ld 会崩**（`libtorch_cuda.dylib`，429MB / 9340 个导出）：`Segmentation fault: 11`，栈在 `mach_o::ChainedFixupsWriter::buildLinkeditFixups` 的 `mapReduce` 里（EXC_BAD_ACCESS，空载 4 秒可稳定复现，不是内存不足）。绕法 `-Wl,-no_fixup_chains`，让输出退回经典 `LC_DYLD_INFO_ONLY`（x86_64 上系统仍支持）。已写进 `20-configure.sh` 的 `CMAKE_SHARED/MODULE_LINKER_FLAGS`；只想改单个目标时直接给 `build.ninja` 那条 build 语句的 `LINK_FLAGS` 追加即可，无需 reconfigure。
- **MPS 与 CUDA 的单一加速器断言**：macOS 上 `USE_MPS` 默认 ON，二进制里必然同时有 CUDA 与 MPS 后端，而 `at::accelerator::getAccelerator()` 用 `TORCH_CHECK` 禁止两者共存 → 首次 autograd backward 就抛 `Cannot have both MPS and cuda.`。补丁 `support/pytorch-darwin-mps-vs-cuda.patch` 让 CUDA 优先、MPS 只在没有 CUDA 时才参与该判断。
- **`torch_python` 目标不等于能 import**：`libtorch_global_deps.dylib`（`__init__.py` 无条件 dlopen）与 `bin/torch_shm_manager`（`_manager_path()`）都不在依赖链上，`_C.cpython-*.so` 更是 setup.py 才产出。用 `40-package-python.sh` 一次补齐。
- **`import torch` 后 `_cuda_init` 报 `dlopen(libcuda.so.1)` 失败**：ATen 的 `LazyNVRTC.cpp` 写死了 Linux 库名，建一个 `sdk/bin/libcuda.so.1 → libcuda_nvk.dylib` 软链即可。
- **PyTorch 把经典 cuBLAS 句柄直接 cast 成 cublasLt 句柄**（`at::cuda::getCurrentCUDABlasLtHandle`，非 ROCm 路径；cuBLAS 文档允许），而 `libcublasLt_nvk` 的注册表只认自己 `cublasLtCreate` 出来的句柄 → `cublasLtMatmulAlgoGetHeuristic` 返回 `CUBLAS_STATUS_NOT_INITIALIZED`，所有带 bias 的 `F.linear` 全挂。修法：`libcublasLt` 在句柄不在注册表时向经典库查上下文（新增导出 `nvk_cublas_context_of_handle`）并"收养"该句柄。
- **`cublasGemm*Ex` 的 computeType 是 `cudaDataType`**，不是 `cublasComputeType_t`（后者只属 cuBLASLt 描述符 API）。自造头改对之后，`cublas_api.c` 里三个 Ex 实现也要跟着改，并在边界把 `cudaDataType` 映射到内部的 `CUBLAS_COMPUTE_*`。
- **`torch.linalg.*` 全线失败的真凶不是 cuSOLVER**。症状是所有求解器（svd/cholesky/lu/qr/eig/inv）都在第一次调用时 `VK_TIMEOUT` 并把上下文隔离，而 ctypes 直调 `libcusolver_nvk` 与 SDK 自带 oracle 测试全 PASS——看上去像句柄/流绑定。实测流程（`NVK_SOLVER_TRACE` 打点对比 PyTorch 与 ctypes 的实参、`NVK_SOLVER_SKIP_LAUNCH` 让内核根本不启动）证明：**把求解器内核整个跳过，PyTorch 的 `linalg.cholesky` 仍然失败**，所以句柄、流、workspace、`jobu/jobvt` 全都是清白的。真正的触发点是求解器之后的 `at::_linalg_check_errors`：它第一步就 `infos.any()`，而 int32/bool 的归约内核在本后端跑不完（见下条已知缺口），挂住的提交把整个 CUDA 上下文隔离，于是下一次 CUDA 调用报 "unknown error"，把责任推给了最近的 cuSOLVER 调用。修法见 `support/pytorch-darwin-linalg-info-readback.patch`：错误码本来就只有 4 字节/批，改成 `.to(kCPU)` 回读再判零（PyTorch 自己的批量分支就是这么写的），SVD 等数学仍然全程在 GPU 上。
- **`torch.mps.is_available()` 在 CUDA 可用时必须为假**。C++ 侧已经用 `support/pytorch-darwin-mps-vs-cuda.patch` 让 `at::accelerator` 认 CUDA，但 Python 侧 `torch.mps.device_count()` 仍返回 1，于是任何"枚举加速器"的代码都会看到两个：`torch._inductor.utils.get_gpu_type()` 直接 `assert len(avail_gpus) <= 1` 失败，看起来像 inductor 坏了。已同步改 `src/torch/mps/__init__.py`（CUDA 可用时 `device_count()` 返回 0，与 C++ 选择一致）。
- **`functorch` 是顶层包**，不在 `src/torch/` 下，手装 `pyroot/` 时容易漏。漏了的表现是 `torch.compile` 一用就 `No module named 'functorch'`（dynamo/aot_autograd 无条件 import）。

## 验收水位（2026-12-13，系统 renderer 91c73a5a…）

- 硬指标 3/3：`zeros(1,int32).any()`、`int().sum()`、`(x!=0).sum()` 全正常
- 跨 dtype 抽查 11/11（i32→i64/f32/f64、cumsum、广播、bool、any）
- `linalg-case.py` **22/22**（gesvd 多形状/job、batched、autograd、svdvals、cholesky、qr、lu、inv、solve、eigh、eigvalsh、slogdet、pinv）
- `probe-final.py` 6/7（第 7 项 mem released 是脚本自身仍持有张量，`del`+`empty_cache()` 后实测归 0，非驱动问题）
- 仓库 NVRTC 测试套件 `make OUT=build-sm75 KERNEL_SM=75 test-nvrtc-compile-run` RC=0（含 --flow-callback）

## 已修复的缺口（原「已知缺口」，根因与当时推测不同）

- **整数归约挂死（已根治，2026-12-13）**：当时推测为「窄输入→宽累加的 PTX→SPIR-V 翻译缺陷」——**误判**。真根因在 renderer：`nvk_CmdCuLaunchKernelNVX` 只给 sm_86/sm_100+ 填 CB0 通用地址窗口，sm_75 留 0；触发条件是「局部对象地址逃逸到未内联 callee 且被解引用」（ATen `unroll_base::store/load` 正中），与数据宽度无关。修复 = `cuda/renderer/nvk-module-globals.patch` 放开到 sm_75..sm_89（`c[0x0][0x18]`=0xfe<<24、`c[0x0][0x20]`=0xff<<24）。最小复现与二分证据链：`~/nvidia-macos/artifacts/red/src/k11.cu`、`k12.cu`。
- **jiterator INTERNAL_ERROR（已修通，2026-12-13）**：三层叠加——`nvrtc_compile` worker 未装进 targets/sm_75/lib/、vendor NVRTC 缓存整机缺失、官方 12.9.86 对 sm_XX（SASS 路径）的 program log 结尾吐双 NUL 被 wire 协议拒绝。修复 = worker 入 targets + `cache-nvrtc.py` 填缓存 + `nvrtc_vendor.c collect_log` 清洗内嵌 NUL。`prod`/`det`/`slogdet` 全通。
- **`torch.linalg.pinv`（已修）**：tinyblas gemm 的 VK_TIMEOUT 同样是 CB0 窗口问题，renderer 装入系统后连带治愈，22/22 里含 pinv。
- **driver-repo cubin 重编的 nvJitLink 缓存已就位**：`~/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/`（SHA 02d3acb5…，`cache-nvjitlink.sh --verify` 过），`make` 内核重编路径恢复可用。
- **SDPA fp16 训练反向挂死（sm_75，已根治，2026-12-17）**：当时推测为「backward kernel 用超量 local frame / 同步原语导致挂死」——**误判**。真根因在构建产物：`build/torch` 里 47 个 mem_eff_attention kernel 对象 + 4 个 cutlass 对象（`ScaledGroupMM` / `MixedDtypesLinear` / `GroupMM` / `RowwiseScaledMM`）是 12-14 旧版 `compile-cu-object` 编出的陈旧对象，内嵌 cubin 的 sm75 段带大量 `vprintf` / `__assertfail` 重定位（旧 k32 对象 rela 344 条、rel 176 条其中 vprintf 160 条），加载/执行 sm75 的 cutlassB fp16 backward kernel 时 NVK cubin linker 拒绝或挂死。此前「fp16 反向 k64 挂、前向与 fp32 正常」只是新旧对象混装的假象（k64 恰好刚被重编过，sm75 段只剩编译器 helper 的少量重定位）。修复 = 删除全部陈旧 `.cu.o` 重编（51 个对象）并重链接 `libtorch_cuda.dylib`（新版 `compile-cu-object` 带 `__CUDACC_VER_*__` 宏）。同时修掉一个独立问题：`attn_mask` 单独 requires_grad（q/k/v 都不需要梯度）时 `should_compute_logsumexp` 返回 false，前向不写 LSE，反向 `check_supported` 报 `LSE is not correctly aligned (strideH)`——`sdp_utils.cpp::can_use_mem_efficient_attention` 对该 corner 回退 math（补丁 `support/pytorch-sm75-sdpa-lse-mask-corner.patch`；原 `pytorch-sm75-sdpa-fp16-training-fallback.patch` 的 math 回退与 `attention_backward.cu` 拦截已撤销）。
  验证：13 个形状 fp16/fp32 默认 SDPA 训练前反向 vs math 参考（fwd max diff ≤0.001、dq/dk/dv ≤0.002、全 finite），causal 5 形状 + bias 需梯度 3 形状全过（≤0.0039）；`90-共享/artifacts/probes/sdpa_fp16_training_grad_test.py` 全部 OK（默认 fp16 训练走 `fmha_cutlassF/B_f16_aligned_64x64_rf/k32_sm75`，显式 efficient f16 grad 0.01 s 完成）。
  发行包：2026-12-17 重打 `dist/Hackintosh-cuda-pytorch-v2.8.0-sm75.zip`（145,401,669 B，SHA256 `39f1141d62a7304a4fcd75d325c414210f173192bed7aad49e1fec97a0e5acb1`，`libtorch_cuda` `aeac22c0…`，VERSION 记 driver-repo `98bb0850`），并已安装覆盖 `/Library/SkyOneCode/pytorch-sm75`、已替换发行资产。

## SDPA sm_75 fp16 head_dim=64 快速路径（2026-12-16）

- 位置：ATen `aten/src/ATen/native/transformers/cuda/attention.cu` 的 `_efficient_attention_forward`，存档补丁 `support/pytorch-sm75-sdpa-fmha-f16-d64.patch`（对 `src/` 以 `-p1` 应用；同一补丁含 `torch/backends/cuda/__init__.py` 的 `has_nvk_sm75_fmha = True`，App 侧据此判断栈层已带快速路径）。
- 实现：`nvk_fmha_f16_d64_kernel` 使用 sm_75 `mma.sync.aligned.m16n8k8` tensor core + 在线 softmax，支持任意 stride 的 q/k/v（仅要求最后一维连续），输出 `[B, M, H, 64]` 供外层 `transpose(1,2)`。
- 触发条件：CUDA + fp16 q/k/v、`K=Kv=64`、`NoCustomMask`（非 causal）、无 bias/dropout/seqstart/window、`compute_logsumexp=false`、推理态（`no_grad` 或输入均无需梯度），且设备为 sm_75；其余全部原路回退。
- **踩坑要点**：`compile-cu-object` 会给未声明 bounds 的 entry 自动加 `.maxntid 1024,1,1`，迫使本 kernel 压到 64 寄存器并溢出；源码声明 `__launch_bounds__(128, 1)` 后恢复约 1.4 ms（形状 B=60,H=8,M=N=801,d=64，相对原 mem-efficient 约 2.2 ms 约 1.55x，MATH 约 12.4 ms；2026-12-16 本机复测）。
- 单算子验收：同形状默认 SDPA 约 1.4 ms，输出与 `nvk_fast_ops.fmha_f16_d64` 逐位一致，相对 MATH max diff 2.44e-4；Nq/Nk 不等长、65/64/1、非 64 对齐、bias/causal/fp32/bf16 回退与反向路径均通过冒烟；非连续 stride 输入、自定义 scale、CUDA Graph 捕获重放（maxdiff 0）均通过。
- MSST 引擎模型侧不再绕过 SDPA 调 `nvk_fast_ops.attention_f16_d64`，改回 `Attend`/`F.scaled_dot_product_attention`，由本栈层直接接管。
- 发行包：2026-12-16 首打 `dist/Hackintosh-cuda-pytorch-v2.8.0-sm75.zip`（SHA256 `525e914ecaa92689a3f784c2948fafc164055e9e7d9a7ef90b1391d84a293a99`，145,506,765 B；`libtorch_cuda` `8243820e…`）；2026-12-17 因反向挂死修复重打（见「已修复的缺口」末条），并已安装覆盖 `/Library/SkyOneCode/pytorch-sm75`。

## 仍存限制

- **`torch.compile`**：Dynamo 捕获 + `backend="eager"` / `"aot_eager"` 的前向与反向已验证通过（loss 与未编译逐位一致）。`backend="inductor"` 不可用——报 `TritonMissing`：macOS 没有 triton 轮子，且 inductor 的 GPU 代码生成只产出 SASS（`ptxas`），Vulkan 后端无法执行。
- `torch.linalg.svd` 的 `driver='gesvd'` 现在支持 m ≤ 256、n ≤ 64（`gesvd_abi.h` 里宿主侧上限，本次由 32/16 放宽，64×32 实测残差 1.3e-05）；更大尺寸请用默认的 `gesvdj`，那条路没有形状上限。

## 仓库结构（git 跟踪范围）

跟踪：`README.md`、`env.sh`、编号构建脚本（15/16/20/30/40）、`fetch-deps*.sh`、`support/`（cmake 规则、7 个 patch、graph_cache.py、nvrtc/nvml/cudnn 头；sm_75 SDPA 推理快速路径见 `pytorch-sm75-sdpa-fmha-f16-d64.patch`，attn_mask 单独需梯度的 LSE corner 回退见 `pytorch-sm75-sdpa-lse-mask-corner.patch`）、`tests/`（验收脚本权威副本）。
忽略（本机重建）：`src/`（torch 浅克隆，见 fetch-deps）、`build/`（CMake 现场与日志）、`pyroot/`（721MB 产物）、`sdk/`、`vendor/`、`cmake-nvk/`（cmake 4.5.1 副本，patch 在 support/ 有存档）。

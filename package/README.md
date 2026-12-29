# cuda-torch 发行包模板

把本仓库构建产物固化成发行 zip：只带 torch 树与运行脚本，**自带 CUDA 用户态已剥离**——
CUDA 13 库、sm_75 cubin、ptxjit / nvrtc_compile worker 统一由 `Hackintosh-cuda-userland-*-sm75`
包安装到 `/Library/SkyOneCode/cuda-sm75`，本包 env.sh 指向该目录。

## 包布局

```
cuda-torch-v<版本>-x86_64/
  install.sh          sudo 安装：先把 pytorch/ 下的 torch、torchgen、functorch 和 8 个纯 Python
                      运行期依赖展平复制到官方 Python 3.13 site-packages
                      （/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13/
                      site-packages，root:wheel）；再把 env.sh/smoke.py/tools/uninstall.sh/
                      VERSION 装到 site-packages/cuda_torch_runtime/。
                      先检查 /Library/SkyOneCode/cuda-sm75/lib/libcuda_nvk.dylib 存在，缺则 STOP
  uninstall.sh       只删从 site-packages 安装的 torch 条目和本包 helper 目录，不碰共享
                      CUDA 用户态，也不碰 2.8 的 /Library/SkyOneCode/pytorch-sm75
  env.sh              只设 DYLD_LIBRARY_PATH → $NVK_CUDA_USERLAND/lib，以及共享 NVK-CUDA
                      缓存里的 nvJitLink/NVRTC 路径
                      （默认 /Library/SkyOneCode/cuda-sm75/lib；必须用 DYLD_LIBRARY_PATH
                      而非仅 FALLBACK：torch dylib 里的构建机绝对 LC_RPATH 会先命中别的
                      driver 树，导致双实例）。torch 已在官方 site-packages，不再设 PYTHONPATH
  smoke.py            GPU 冒烟（CB0 窗口硬指标 + NVRTC jiterator 硬指标）
  SHA256SUMS          完整性钉死（install.sh 第一件事就是校验）
  VERSION             包自身版本档案（torch 版本 / Python / 目标 sm_75；不记录也不探查 userland 版本）
  pytorch/            zip 内的暂存目录：torch + torchgen + functorch + 8 个纯 Python 运行期依赖；
                      install.sh 会把这里的内容展平安装到官方 site-packages
  tools/              cache-nvrtc.py / cache-nvjitlink.sh（官方 vendor 缓存填充）
```

安装后的位置：

- **torch 包**：官方 Python 3.13 site-packages，例如
  `/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13/site-packages/torch`
  （另有 `torchgen/`、`functorch/` 及 `sympy/` 等运行期依赖）；不再使用 `/Library/SkyOneCode/pytorch-sm75`。
- **helper 脚本**：官方 Python 3.13 site-packages 下的 `cuda_torch_runtime/`（含 `env.sh`、`smoke.py`、`tools/`、`uninstall.sh`、`VERSION`、`installed-site-packages.txt`）。
- **CUDA 用户态**：仍由 `/Library/SkyOneCode/cuda-sm75` 提供。

不再包含：`lib/`、`kernels/`、`ptxjit`、`nvrtc_compile`（都在 Hackintosh-cuda-userland 的安装目录里）。

## 前置条件（README 口径）

- Intel x86_64 macOS + LAPQC71 驱动（kext + renderer，需含 sm_75 CB0 窗口修复）
- `Hackintosh-cuda-userland-v*-sm75` 已安装（`/Library/SkyOneCode/cuda-sm75/lib/libcuda_nvk.dylib` 存在）
- 需 Python 3.13（torch 是 cp313 轮，不捆 Python）；缺失时 install.sh 自动下载并静默安装 python.org 官方 3.13.16 macOS 安装包（installer 命令行静默安装，无需确认）
- 首次安装联网：install.sh 装时下载官方 NVRTC 12.9.86 vendor 缓存（~106MB，写入共享缓存
  `/Library/SkyOneCode/NVK-CUDA/nvrtc-12.9.86/`，仅一次；jiterator 运行时要真编译）。
  安装脚本会自动补齐 python.org Python 缺失的默认 CA 证书链接，并在无 `SUDO_USER`
  （SkyCC 以 root 直接执行）时自动定位桌面用户执行冒烟测试。

## 与 CUDA 用户态解耦（2026-12-19 定版）

pytorch 包与 `Hackintosh-cuda-userland` 的发布节奏完全解耦：userland 版本怎么变都行，
不要求同步重打 pytorch，也**不探查 userland 版本**：
- `stage-pytorch.sh` 不再读 `driver-repo` / `targets/sm_75`，`VERSION` 里没有 commit /
  `libcuda_nvk` SHA / 期望配对行
- `install.sh` / `env.sh` 只检查 `/Library/SkyOneCode/cuda-sm75/lib/libcuda_nvk.dylib` 存在
- 只有 torch 自身（二进制、Python 树、tools/模板）变化时才需要重打本包

`kernels/`（95 个 sm_75 cubin）同样随 userland 包走：库按
`<库所在目录>/../share/nvk-cuda/kernels/<子目录>/<名>.sm_75.cubin` 查找（安装布局下即
`/Library/SkyOneCode/cuda-sm75/lib/../share/nvk-cuda/kernels`），缺了不报错、静默降级。

## 禁止改写 torch dylib 的 LC_RPATH（2026-12-14 实测）

`pytorch/torch/lib/*.dylib` 的 fatbin 段里带着 mem-efficient attention 的 cubin。
用 `install_name_tool` 改 LC_RPATH 再 `codesign -f -s -` 重签会破坏这批镜像数据，
症状是 f16 attention 内核提交后永不完成（`VK_TIMEOUT` → 上下文隔离），而其它算子
正常。最小复现与对照：

```
F.scaled_dot_product_attention, f16, B=2 H=8 L=800 D=64
  改写 LC_RPATH + 重签后的 dylib : 挂死，30s 后 CUDA error: NVK backend reported an unknown error
  未改 LC_RPATH（可 ad-hoc 签名）: 正常完成，结果 finite
```

因此 `stage-pytorch.sh` **不做 rpath 重定位**，构建机的绝对 LC_RPATH 原样保留；
与构建树的隔离改由 `env.sh` 的 `DYLD_LIBRARY_PATH` 保证（优先级高于 LC_RPATH）。
改动 env.sh 这一行会直接导致 "cuInit has not initialized the NVK backend"（双实例），
装配脚本里有断言守着。

## CUDA 包与 PyTorch 包签名（2026-12-24）

CUDA 用户态和 PyTorch 的 Mach-O 都在各自打包流程里做 ad-hoc 签名（`codesign -f -s -`），
并写入 `SHA256SUMS`；`install.sh` 安装前逐个 `codesign --verify --strict`。PyTorch 只签名、
不改 LC_RPATH，已验证 SDPA f16 默认 efficient 路径正常（0.37 ms），不会被 fatbin 破坏。
两者都是普通用户态包，不加入 `NMTrustList`。

## 装配（构建机上）

```
bash package/stage-pytorch.sh <版本>
```

产出 `dist/cuda-torch-v<版本>-x86_64/`（含 SHA256SUMS）与同名 zip（附 .sha256）。
sources：`pyroot/`（torch 树）、`python3` 当前环境解析的纯 Python 依赖。
装配脚本会断言 zip 里没有 lib/、kernels/ 或 CUDA worker。

## 发布口径（2026-12-15 四包结构）

四包各发独立 release：驱动 / CUDA 用户态（`Hackintosh-cuda-userland-v<版本>-sm75`）/
llama / cuda-torch。cuda-torch 包不自带 CUDA 用户态，安装顺序：驱动 → CUDA 用户态 → llama / cuda-torch。
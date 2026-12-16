# Hackintosh-cuda-pytorch 发行包模板

把本仓库构建产物固化成发行 zip：只带 torch 树与运行脚本，**自带 CUDA 用户态已剥离**——
CUDA 13 库、sm_75 cubin、ptxjit / nvrtc_compile worker 统一由 `Hackintosh-cuda-userland-*-sm75`
包安装到 `/Library/SkyOneCode/cuda-sm75`，本包 env.sh 指向该目录。

## 包布局

```
Hackintosh-cuda-pytorch-v<版本>-sm75/
  install.sh          sudo 安装到 /Library/SkyOneCode/pytorch-sm75（root:wheel）；先检查
                      /Library/SkyOneCode/cuda-sm75/lib/libcuda_nvk.dylib 存在，缺则 STOP
  uninstall.sh        只删自己这棵树，不碰共享 CUDA 用户态
  env.sh              自定位：PYTHONPATH → pytorch/；DYLD_LIBRARY_PATH → $NVK_CUDA_USERLAND/lib
                      （默认 /Library/SkyOneCode/cuda-sm75/lib；必须用 DYLD_LIBRARY_PATH
                      而非仅 FALLBACK：torch dylib 里的构建机绝对 LC_RPATH 会先命中别的
                      driver 树，导致双实例）
  smoke.py            GPU 冒烟（CB0 窗口硬指标 + NVRTC jiterator 硬指标）
  SHA256SUMS          完整性钉死（install.sh 第一件事就是校验）
  VERSION             版本配对档案（torch 版本 / CUDA 轮次 commit / 期望的 userland libcuda_nvk SHA）
  pytorch/            torch + torchgen + functorch + 8 个纯 Python 运行期依赖
  tools/              cache-nvrtc.py / cache-nvjitlink.sh（官方 vendor 缓存填充）
```

不再包含：`lib/`、`kernels/`、`ptxjit`、`nvrtc_compile`（都在 Hackintosh-cuda-userland 的安装目录里）。

## 前置条件（README 口径）

- Intel x86_64 macOS + LAPQC71 驱动（kext + renderer，需含 sm_75 CB0 窗口修复）
- `Hackintosh-cuda-userland-v*-sm75` 已安装（`/Library/SkyOneCode/cuda-sm75/lib/libcuda_nvk.dylib` 存在）
- 需 Python 3.13（torch 是 cp313 轮，不捆 Python）；缺失时 install.sh 自动下载并静默安装 python.org 官方 3.13.16 macOS 安装包（installer 命令行静默安装，无需确认）
- 首次安装联网：install.sh 装时下载官方 NVRTC 12.9.86 vendor 缓存（~106MB，
  每个 OS 用户一次；jiterator 运行时要真编译）

## 版本配对铁律

torch 与 CUDA 库 ABI 耦合紧：torch 必须链接到构建它那一轮 `driver-repo/targets/sm_75/lib`
的同一批库。现在这批库由 `Hackintosh-cuda-userland` 提供，所以：
- `Hackintosh-cuda-userland` 必须从与 torch 构建同轮的 `targets/sm_75` 装配
- 本包 `VERSION` 记录该轮 `libcuda_nvk` 的期望 SHA256（`stage-pytorch.sh` 从 targets 读），
  发版前与 userland 包内 `lib/libcuda_nvk.dylib` 的实际 SHA 对照

`kernels/`（95 个 sm_75 cubin）同样随 userland 包走：库按
`<库所在目录>/../share/nvk-cuda/kernels/<子目录>/<名>.sm_75.cubin` 查找（安装布局下即
`/Library/SkyOneCode/cuda-sm75/lib/../share/nvk-cuda/kernels`），缺了不报错、静默降级。

## 禁止改写 torch dylib（2026-12-14 实测）

`pytorch/torch/lib/*.dylib` 的 fatbin 段里带着 mem-efficient attention 的 cubin。
用 `install_name_tool` 改 LC_RPATH 再 `codesign -f -s -` 重签会破坏这批镜像数据，
症状是 f16 attention 内核提交后永不完成（`VK_TIMEOUT` → 上下文隔离），而其它算子
正常。最小复现与对照：

```
F.scaled_dot_product_attention, f16, B=2 H=8 L=800 D=64
  改写+重签后的 dylib : 挂死，30s 后 CUDA error: NVK backend reported an unknown error
  未改动的 dylib     : 9 ms 完成，结果 finite
```

因此 `stage-pytorch.sh` **不做 rpath 重定位**，构建机的绝对 LC_RPATH 原样保留；
与构建树的隔离改由 `env.sh` 的 `DYLD_LIBRARY_PATH` 保证（优先级高于 LC_RPATH）。
改动 env.sh 这一行会直接导致 "cuInit has not initialized the NVK backend"（双实例），
装配脚本里有断言守着。

## 装配（构建机上）

```
bash package/stage-pytorch.sh <版本> [targets-lib-dir]
```

产出 `dist/Hackintosh-cuda-pytorch-v<版本>-sm75/`（含 SHA256SUMS）与同名 zip（附 .sha256）。
sources：`pyroot/`（torch 树）、`python3` 当前环境解析的纯 Python 依赖、
`driver-repo/targets/sm_75/lib`（只读，用于 VERSION 里期望的 libcuda_nvk SHA）。
装配脚本会断言 zip 里没有 lib/、kernels/ 或 CUDA worker。

## 发布口径（2026-12-15 四包结构）

四包各发独立 release：驱动 / CUDA 用户态（`Hackintosh-cuda-userland-v<版本>-sm75`）/
llama / pytorch。pytorch 包不自带 CUDA 用户态，安装顺序：驱动 → CUDA 用户态 → llama / pytorch。

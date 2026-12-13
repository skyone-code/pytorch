# Hackintosh-pytorch 发行包模板

把本仓库构建产物固化成自给自足的发行 zip：自带的同轮 CUDA 13 库、独立安装树、
独立卸载。模式与 Hackintosh-cuda zip 完全一致。

## 包布局

```
Hackintosh-pytorch-v<版本>-sm75/
  install.sh          sudo 安装到 /Library/SkyOneCode/pytorch-sm75（root:wheel）
  uninstall.sh        只删自己这棵树
  env.sh              自定位：PYTHONPATH → pytorch/，DYLD_FALLBACK_LIBRARY_PATH → lib/
  smoke.py            GPU 冒烟（CB0 窗口硬指标 + NVRTC jiterator 硬指标）
  SHA256SUMS          完整性钉死（install.sh 第一件事就是校验）
  VERSION             版本配对档案（torch 版本 / CUDA 轮次 commit / 关键库 SHA）
  pytorch/            torch + torchgen + functorch + 8 个纯 Python 运行期依赖
  lib/                同轮 13 库实体拷贝 + libcuda.so.1 / libnvrtc.so.12 别名
                      + ptxjit（libcuda 旁） + nvrtc_compile（libnvrtc 旁）worker
  tools/              cache-nvrtc.py / cache-nvjitlink.sh（官方 vendor 缓存填充）
```

## 前置条件（README 口径）

- Intel x86_64 macOS + LAPQC71 驱动（kext + renderer，需含 sm_75 CB0 窗口修复）
- 用户自备 CPython 3.13（torch 是 cp313 轮）——不捆 Python
- 首次安装联网：install.sh 装时下载官方 NVRTC 12.9.86 vendor 缓存（~106MB，
  每个 OS 用户一次，llama 包没有这一步，torch 必须有——jiterator 运行时要真编译）

## 版本配对铁律

torch 与 CUDA 库 ABI 耦合紧：包里的 13 库必须与构建 torch 那一轮
`driver-repo/targets/sm_75/lib` 出自**同一轮构建**。`stage-pytorch.sh` 会把该轮
driver-repo commit 与 `libcuda_nvk.dylib` 的 SHA256 写进 `VERSION`，发布前对照。

## 装配（构建机上）

```
bash package/stage-pytorch.sh <版本> [targets-lib-dir]
```

产出 `dist/Hackintosh-pytorch-v<版本>-sm75/`（含 SHA256SUMS）与同名 zip（附 .sha256）。
sources：`pyroot/`（torch 树）、`python3` 当前环境解析的纯 Python 依赖、
`driver-repo/targets/sm_75/lib`（同轮 13 库 + 两个 worker）。

## 发布口径

**当前不进驱动 release 页**（双资产口径维持：主驱动包 + Hackintosh-cuda）。
模板就绪后是否列为第三资产是独立决策；在做出之前，本仓库自己发 release 页。

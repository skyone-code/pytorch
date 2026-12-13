#!/usr/bin/env bash
# 把 build/torch 的 CMake 产物组装成可 import 的 Python 树（pyroot/）。
#
# 为什么需要这一步：30-build.sh 只构建到 torch_python（libtorch_python.dylib）。
# 真正 `import torch` 还缺三样，它们都不是 torch_python 的依赖，CMake 不会自动编：
#   1. lib/libtorch_global_deps.dylib  —— torch/__init__.py 的 _load_global_deps()
#      在非 Windows 上无条件 dlopen 它（RTLD_GLOBAL 预加载）
#   2. bin/torch_shm_manager           —— 共享内存张量管理器，_manager_path() 必需
#   3. torch/_C.cpython-<ver>.so       —— setup.py 里的 torch._C 扩展：只编
#      torch/csrc/stub.c 并链接 libtorch_python，本脚本按同样的方式手工产出，
#      以免 setup.py 在 src/ 下另建一套 build 目录重新配置整个工程
# 另外：
#   * torchgen/ 是 torch.utils._python_dispatch 的 import 依赖，必须一起进树
#   * sdk/bin/libcuda.so.1 软链指向 libcuda_nvk.dylib：ATen 的 LazyNVRTC 里写死了
#     Linux 的 "libcuda.so.1" 名字（aten/src/ATen/cuda/detail/LazyNVRTC.cpp）
#
# 幂等：可反复执行。
set -euo pipefail
PT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$PT/env.sh"
BT="$PT/build/torch"
ROOT="$PT/pyroot"
PYINC="$(python3 -c 'import sysconfig;print(sysconfig.get_paths()["include"])')"
PYTAG="$(python3 -c 'import sys;print(f"cpython-{sys.version_info[0]}{sys.version_info[1]}")')"
HOST_CLANG=/usr/bin/clang   # 宿主 Apple clang：llvm19 的 clang 没有默认 sysroot

step() { printf '\n== %s ==\n' "$1"; }

step "补齐 CMake 目标（不在 torch_python 依赖链上）"
cmake --build "$BT" --target torch_global_deps torch_shm_manager -j "${JOBS:-6}" >/dev/null

step "编 torch/_C 扩展（stub.c → libtorch_python）"
"$HOST_CLANG" -c "$PT/src/torch/csrc/stub.c" -o /tmp/nvk_stub_C.o \
  -I"$PYINC" -isysroot "$MACOS_SYSROOT" -fPIC -O2
"$HOST_CLANG" -bundle -undefined dynamic_lookup -isysroot "$MACOS_SYSROOT" \
  -o "/tmp/_C.$PYTAG-darwin.so" /tmp/nvk_stub_C.o \
  -L"$BT/lib" -ltorch_python -Wl,-rpath,@loader_path/lib

step "组装 pyroot/"
mkdir -p "$ROOT/torch" "$ROOT/torch/lib" "$ROOT/torch/bin"
rsync -a --exclude 'csrc' --exclude 'include' --exclude '__pycache__' \
  "$PT/src/torch/" "$ROOT/torch/"
[ -d "$PT/src/torchgen" ] && rsync -a --exclude '__pycache__' "$PT/src/torchgen/" "$ROOT/torchgen/" || true
# functorch 是顶层包（不是 torch 的子包），torch.compile 的 aot_autograd / dynamo
# 会无条件 import 它；setup.py 会把它写进 wheel，我们的手装流程必须自己拷。
rsync -a --exclude 'csrc' --exclude '__pycache__' \
  --exclude 'CMakeLists.txt' --exclude 'benchmarks' --exclude 'docs' \
  --exclude 'examples' --exclude 'notebooks' --exclude 'op_analysis' \
  --exclude '*.md' \
  "$PT/src/functorch/" "$ROOT/functorch/"
cp "/tmp/_C.$PYTAG-darwin.so" "$ROOT/torch/"
cp "$BT"/lib/*.dylib "$ROOT/torch/lib/"
cp "$BT/bin/torch_shm_manager" "$ROOT/torch/bin/"

step "驱动库 Linux 名软链（LazyNVRTC 用）"
ln -sfn libcuda_nvk.dylib "$PT/sdk/bin/libcuda.so.1"
# LazyNVRTC 同样按 Linux 名字找 NVRTC（jiterator / slogdet 等走这条路）
ln -sfn libnvrtc_nvk.dylib "$PT/sdk/bin/libnvrtc.so.12"

step "冒烟：import + 单算子"
DYLD_LIBRARY_PATH="$PT/sdk/bin:$ROOT/torch/lib" PYTHONPATH="$ROOT" python3 - <<'PY'
import torch
a = torch.randn(64, 64, device='cuda')
assert torch.allclose((a @ a).cpu(), a.cpu() @ a.cpu(), atol=1e-4, rtol=1e-4)
print('import ok |', torch.__version__, '|', torch.cuda.get_device_name(0))
PY

printf '\n完成：PYTHONPATH=%s DYLD_LIBRARY_PATH=%s:%s/torch/lib\n' "$ROOT" "$PT/sdk/bin" "$ROOT"

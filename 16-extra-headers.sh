#!/usr/bin/env bash
# 补齐 toolkit/include 里缺、但上游源码无条件 include 的头（幂等）。
#
# 现状：toolkit/include 是「cuda-userland/deps/nvidia/*/include 的软链集合」，
# 而这份裁剪过的 deps 里没有 cuda_profiler_api.h。PyTorch 的
# torch/csrc/cuda/shared/cudart.cpp 会无条件 #include 它（USE_ROCM 之外），
# 于是编到 torch_python 阶段才报 fatal error。
#
# 该头由我们自己的 cuda 仓库提供（driver-repo/cuda/include/cuda_profiler_api.h），
# 只声明 cudaProfilerStart / cudaProfilerStop —— 与 libcudart_nvk 实际导出的两个
# 符号一致；cudaProfilerInitialize 与 cudaOutputMode_t 在 CUDA_VERSION>=12000 时
# 被 PyTorch 条件编译掉，不需要。
set -eu
PT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INC="$PT/build/toolkit/include"
SRC="$HOME/nvidia-macos/driver-repo/cuda/include"

link() {  # link <源绝对路径> <目标名>
  local src="$1" name="$2" dst="$INC/$2"
  [ -f "$src" ] || { echo "缺少源文件: $src" >&2; exit 1; }
  if [ -L "$dst" ] && [ "$(readlink "$dst")" = "$src" ]; then
    return 0                     # 已是正确软链
  fi
  ln -sfn "$src" "$dst"
  echo "linked $name -> $src"
}

link "$SRC/cuda_profiler_api.h" cuda_profiler_api.h

echo "OK: toolkit/include 补充头就位"

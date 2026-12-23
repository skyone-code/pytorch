#!/bin/sh
# 在 sm_75 (TU104 / RTX 2070 Super) 上构建 PyTorch 2.8 CUDA 的环境。
# 与 cuda-userland/env.sh 同源，只是把 SDK 指向本目录组装的全库版本。
set -eu

PT=/Users/skyone/nvidia-macos/pytorch-sm75
AI=/Users/skyone/nvidia-macos/cuda-userland
LLVM19=/Users/skyone/WorkBuddy/2026-11-24-13-27-12/toolchain/llvm19
DEPS=$AI/deps/nvidia
SDK=$PT/sdk/bin

export CLANG="$LLVM19/bin/clang"
export CXX_HOST="$(xcrun --find clang++)"
export LLC="$SDK/llc-shim"
export MACOS_SYSROOT="$(xcrun --show-sdk-path)"
export CUDA_RUNTIME_INCLUDE="$DEPS/cuda_runtime/include"
export CUDA_CRT_INCLUDE="$DEPS/cuda_nvcc/include"
export CCCL_INCLUDE="$DEPS/cuda_cccl/include"
export CURAND_INCLUDE="$DEPS/curand/include"
export CUDA_LIBDEVICE="$DEPS/cuda_nvcc/nvvm/libdevice/libdevice.10.bc"
export PTXJIT="$SDK/ptxjit"
export NVJITLINK="$PT/vendor/libnvJitLink.so.12"
export MAKE_NVFATBIN="$SDK/make_nvfatbin"
export NVFATBIN="$DEPS/nvfatbin/lib/libnvfatbin.so.12"
export ENTRY_CHECKER="$SDK/verify_host_entries.py"
export NVK_CUDA_COMPILE_OBJECT="$SDK/compile-cu-object"
export NVK_CUDA_HOST_CXX="$CXX_HOST"
# Apple Clang 的 C++17 依赖 SFINAE 名字修饰与 Clang 17 一致
export NVK_CUDA_HOST_ABI_COMPAT_VERSION=17

export CUDA_SDK="$PT/sdk"
export PATH="$LLVM19/bin:$PT/cmake-nvk/bin:$PATH"

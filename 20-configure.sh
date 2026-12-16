#!/usr/bin/env bash
# 配置 PyTorch v2.8.0 的 Darwin CUDA 构建（sm_75 / TU104）。
# 与上游 pytorch-toolchain 记录的命令同构，区别：
#   * TORCH_NVKCuda_CMAKE_DIR 指向 support/，其中 toolkit cmake 的架构是 75-real
#   * TORCH_CUDA_ARCH_LIST=7.5，并开 TORCH_NVK_CUDA_SINGLE_ARCH（单架构构建，
#     关掉 RowwiseScaledMM/GroupMM 的 89/90/100/120 附加编译）
#   * 关掉本机没有的第三方依赖（distributed / kineto / mkldnn / xnnpack …）
#
# 两个 Mac 特定的坑：
#   * 不设 CMAKE_OSX_ARCHITECTURES。它一旦等于 x86_64/arm64，PyTorch 就把构建判成
#     交叉编译（CMakeLists.txt:796 的 CROSS_COMPILING_MACOSX），随即去编一个
#     x86_64;arm64 通用 protoc —— 本机编不出来。宿主本身就是 x86_64，留空即原生。
#   * CMAKE_POLICY_VERSION_MINIMUM=3.5：CMake 4.x 拒绝 cmake_minimum_required 低于
#     3.5 的子项目（protobuf 的 cmake/ 目录是 3.1.3，源码树里已就地提到 3.5）。
#
# 链接器坑（第三个 Mac 特定）：
#   * -Wl,-no_fixup_chains。Xcode 21 的 ld 在给 libtorch_cuda.dylib（449MB、9340 个
#     导出）写 chained fixups 时，于 mach_o::ChainedFixupsWriter::buildLinkeditFixups
#     的 mapReduce 里越界读崩（EXC_BAD_ACCESS，可空载稳定复现，非内存不足）。改回
#     经典 LC_DYLD_INFO_ONLY 格式即通过，x86_64 上系统仍完整支持该格式。
#   * 只想改单个目标时，直接给 build.ninja 那一条 build 语句的 LINK_FLAGS 追加同
#     一开关即可（不必 reconfigure、不必重编任何 .o）。
set -eu
PT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$PT/env.sh"

rm -rf "$PT/build/torch"
cmake -S "$PT/src" -B "$PT/build/torch" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_SYSROOT="$MACOS_SYSROOT" \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DNVK_DARWIN_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$CLANG" \
  -DCMAKE_USER_MAKE_RULES_OVERRIDE_CUDA="$PT/support/nvk-clang-cuda-rules.cmake" \
  -DTORCH_NVKCuda_ROOT="$PT/sdk" \
  -DTORCH_NVKCuda_CMAKE_DIR="$PT/support" \
  -DTORCH_NVKCuda_TOOLKIT_ROOT="$PT/build/toolkit" \
  -DTORCH_CUDA_ARCH_LIST=7.5 \
  -DTORCH_NVK_CUDA_SINGLE_ARCH=ON \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-no_fixup_chains" \
  -DCMAKE_MODULE_LINKER_FLAGS="-Wl,-no_fixup_chains" \
  -DUSE_CUDA=ON \
  -DUSE_CUDNN=ON \
  -DUSE_NVRTC=ON \
  -DUSE_CUFILE=OFF \
  -DUSE_CUPTI=OFF \
  -DUSE_KINETO=OFF \
  -DUSE_ITT=OFF \
  -DUSE_DISTRIBUTED=OFF \
  -DUSE_NCCL=OFF \
  -DUSE_TENSORPIPE=OFF \
  -DUSE_MKLDNN=OFF \
  -DUSE_MKL=OFF \
  -DUSE_NNPACK=OFF \
  -DUSE_PYTORCH_QNNPACK=OFF \
  -DUSE_QNNPACK=OFF \
  -DUSE_FBGEMM=OFF \
  -DUSE_XNNPACK=OFF \
  -DUSE_SLEEF=OFF \
  -DUSE_OPENMP=OFF \
  -DUSE_MIMALLOC=OFF \
  -DUSE_FFMPEG=OFF \
  -DUSE_OPENCV=OFF \
  -DUSE_LEVELDB=OFF \
  -DUSE_LMDB=OFF \
  -DUSE_VULKAN=OFF \
  -DUSE_FLASH_ATTENTION=OFF \
  -DUSE_MEM_EFF_ATTENTION=OFF \
  -DBUILD_TESTING=OFF \
  -DBUILD_BINARY=OFF \
  -DBUILD_PYTHON=ON \
  -DPYTHON_EXECUTABLE="$(command -v python3)" \
  "$@" 2>&1 | tee "$PT/build/configure.log" | tail -40

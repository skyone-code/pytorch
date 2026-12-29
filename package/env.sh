#!/bin/sh
# cuda-torch runtime environment — self-locating; source this file.
# Sets PYTHONPATH to the bundled torch tree and pins the dynamic loader to the
# shared CUDA userland (/Library/SkyOneCode/cuda-sm75/lib) from the separate
# Hackintosh-cuda-userland package. This package no longer bundles CUDA libs,
# cubins or workers.
_PT_HOME="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd -P)" || exit 1
export PYTHONPATH="$_PT_HOME/pytorch${PYTHONPATH:+:$PYTHONPATH}"
# DYLD_LIBRARY_PATH, not only FALLBACK. The torch dylibs keep absolute LC_RPATH
# entries from the build machine, so a fallback-only search lets them resolve
# libcuda/libcublas from that build tree (via sdk/bin) while LazyNVRTC dlopens
# another copy: two driver instances, and the second cuInit answers "has not
# initialized the NVK backend". DYLD_LIBRARY_PATH takes precedence over
# LC_RPATH and pins every lookup to the userland install.
# NVK_CUDA_USERLAND overrides the userland root (testing a staged tree only).
CUDA_USERLAND="${NVK_CUDA_USERLAND:-/Library/SkyOneCode/cuda-sm75}"
if [ ! -f "$CUDA_USERLAND/lib/libcuda_nvk.dylib" ]; then
  echo "cuda-torch: CUDA userland not found at $CUDA_USERLAND;" \
       "install Hackintosh-cuda-userland-v*-sm75 first" >&2
fi
export DYLD_LIBRARY_PATH="$CUDA_USERLAND/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export DYLD_FALLBACK_LIBRARY_PATH="$CUDA_USERLAND/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
export NVK_CUDA_NVJITLINK="${NVK_CUDA_NVJITLINK:-/Library/SkyOneCode/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12}"
export NVK_CUDA_LIBNVRTC="${NVK_CUDA_LIBNVRTC:-/Library/SkyOneCode/NVK-CUDA/nvrtc-12.9.86/libnvrtc.so.12}"
export NVK_CUDA_NVRTC_BUILTINS="${NVK_CUDA_NVRTC_BUILTINS:-/Library/SkyOneCode/NVK-CUDA/nvrtc-12.9.86/libnvrtc-builtins.so.12.9}"
unset _PT_HOME CUDA_USERLAND

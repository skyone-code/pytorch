#!/bin/sh
# cuda-torch runtime environment — pins the dynamic loader to the shared CUDA
# userland (/Library/SkyOneCode/cuda-sm75/lib) from the separate
# Hackintosh-cuda-userland package.  Torch itself, torchgen, functorch and the
# pure-Python runtime deps are installed into the official CPython 3.13
# site-packages tree by install.sh, so this file no longer sets PYTHONPATH.
# This package does not bundle CUDA libs, cubins or workers.
# DYLD_LIBRARY_PATH, not only FALLBACK. The torch dylibs keep absolute LC_RPATH
# entries from the build machine, so a fallback-only search lets them resolve
# libcuda/libcublas from that build tree (via sdk/bin) while LazyNVRTC dlopens
# another copy: two driver instances, and the second cuInit answers "has not
# initialized the NVK backend". DYLD_LIBRARY_PATH takes precedence over
# LC_RPATH and pins every lookup to the userland install.
# NVK_CUDA_USERLAND overrides the userland root (testing a staged tree only).
# torch/lib is also pinned: it carries the bundled libomp.dylib required by
# Inductor-generated CPU extensions (@rpath/libomp.dylib).
if [ -n "${BASH_SOURCE:-}" ]; then
  _cuda_torch_env="${BASH_SOURCE[0]}"
else
  _cuda_torch_env="$0"
fi
_site_packages=$(CDPATH= cd -- "$(dirname -- "$_cuda_torch_env")/.." && pwd)
_torch_lib="$_site_packages/torch/lib"
unset _cuda_torch_env _site_packages
CUDA_USERLAND="${NVK_CUDA_USERLAND:-/Library/SkyOneCode/cuda-sm75}"
if [ ! -f "$CUDA_USERLAND/lib/libcuda_nvk.dylib" ]; then
  echo "cuda-torch: CUDA userland not found at $CUDA_USERLAND;" \
       "install Hackintosh-cuda-userland-v*-sm75 first" >&2
fi
export DYLD_LIBRARY_PATH="$_torch_lib:$CUDA_USERLAND/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
export DYLD_FALLBACK_LIBRARY_PATH="$_torch_lib:$CUDA_USERLAND/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
export NVK_CUDA_NVJITLINK="${NVK_CUDA_NVJITLINK:-/Library/SkyOneCode/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12}"
export NVK_CUDA_LIBNVRTC="${NVK_CUDA_LIBNVRTC:-/Library/SkyOneCode/NVK-CUDA/nvrtc-12.9.86/libnvrtc.so.12}"
export NVK_CUDA_NVRTC_BUILTINS="${NVK_CUDA_NVRTC_BUILTINS:-/Library/SkyOneCode/NVK-CUDA/nvrtc-12.9.86/libnvrtc-builtins.so.12.9}"
export NVK_CUDA_SHARED_OPTIN="${NVK_CUDA_SHARED_OPTIN:-65536}"
unset CUDA_USERLAND _torch_lib
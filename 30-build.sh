#!/usr/bin/env bash
# 全量构建 PyTorch v2.8.0（Darwin CUDA，sm_75）。先跑 20-configure.sh。
# 本机 16GB 内存 12 线程，实测 -j12 稳定：swap 恒为 0、单 clang 峰值仅约 300MB
# （-j6 时反而更大）。默认给 6 只是保守值，机器空载时可直接 JOBS=12。
set -euo pipefail
PT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
. "$PT/env.sh"

JOBS="${JOBS:-6}"
cmake --build "$PT/build/torch" --target torch_python -j "$JOBS" \
  2>&1 | tee "$PT/build/build.log"

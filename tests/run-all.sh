#!/bin/bash
# 全量验收（在仓库根执行）：source ./env.sh 后逐项跑
set -e
cd "$(dirname "$0")/.."
. ./env.sh
export PYTHONPATH="$PWD/pyroot"
export DYLD_FALLBACK_LIBRARY_PATH="$PWD/sdk/bin"
echo "== 硬指标 =="; python3 tests/three.py
echo "== 跨 dtype =="; python3 tests/casts.py
echo "== jiterator =="; python3 tests/jit-tests.py
echo "== probe-final =="; python3 tests/probe-final.py
echo "== linalg（逐用例独立进程，防上下文隔离连带）=="
for c in svd_gesvd_64x64_reduced svd_gesvd_128x256_full svd_gesvdj_64x64_reduced \
         svd_gesvdj_256x128_full svd_batched svd_autograd svdvals cholesky \
         cholesky_singular qr lu inv solve eigh eigvalsh slogdet pinv; do
  printf '%s: ' "$c"
  python3 tests/linalg-case.py "$c" 2>&1 | grep -v "^nvrm\|^nvk" | tail -1
done

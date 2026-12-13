#!/usr/bin/env bash
# 走 gitee 镜像按 SHA 抓取 PyTorch 的 third_party 源码。
# GitHub 直连被墙、tarball 代理只有 ~50KB/s，gitee 支持 fetch --depth 1 <sha>，
# cutlass 这种大仓库 30 秒即可拿到。
set -uo pipefail

TP="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/src/third_party"
mkdir -p "$TP"

# path|gitee repo|sha
DEPS="
fmt|mirrors/fmt|40626af88bd7df9a5fb80be7b25ac85b122d6c21
pybind11|mirrors/pybind11|a2e59f0e7065404b44dfe92a28aca47ba1378dc4
cpuinfo|mirrors_pytorch/cpuinfo|5e3d2445e6a84d9599bee2bf78edbb4d80865e1d
cutlass|mirrors_nvidia/cutlass|ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e
NVTX|mirrors_nvidia/NVTX|2942f167cc30c5e3a44a2aecd5b0d9c07ff61a07
protobuf|mirrors/protobuf|d1eca4e4b421cd2997495c4b4e65cea6be4e9b8a
pocketfft|mirrors_mreineck/pocketfft|0fa0ef591e38c2758e3184c6c23e497b9f732ffa
cudnn_frontend|mirrors_nvidia/cudnn-frontend|666996fe3960f27170d1527e5579ba24c8d3380a
onnx|mirrors/onnx|e709452ef2bbc1d113faf678c24e6d3467696e83
sleef|mirrors_shibatch/sleef|3f6b7b4d2d0c4ab1cbb6d0ce6a2b1bf83497f5bb
"

fetch_git() {
  local path="$1" repo="$2" sha="$3"
  local dest="$TP/$path"
  if [ -e "$dest/include/nlohmann/json.hpp" ] || [ -n "$(ls -A "$dest" 2>/dev/null | grep -v '^\.git$')" ]; then
    echo "skip $path"
    return 0
  fi
  echo "fetch $path <- gitee:$repo@$sha"
  rm -rf "$dest"; mkdir -p "$dest"
  (
    cd "$dest" || exit 1
    git init -q
    git remote add origin "https://gitee.com/$repo"
    git fetch -q --depth 1 origin "$sha" || exit 1
    git checkout -q -f FETCH_HEAD || exit 1
  ) || { echo "FAILED $path"; return 1; }
  echo "ok $path ($(du -sh "$dest" | cut -f1))"
}

failed=0
while IFS='|' read -r path repo sha; do
  [ -z "$path" ] && continue
  fetch_git "$path" "$repo" "$sha" || failed=1
done <<< "$DEPS"

echo "---- gitee deps failed=$failed ----"
exit $failed

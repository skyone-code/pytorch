#!/usr/bin/env bash
# 拉取 PyTorch v2.8.0 构建所需的 third_party 源码。
# GitHub 直连不可用，统一走 gh-proxy.com 的 tarball 代理；
# eigen 在 PyTorch 2.8 里不是 submodule，按 eigen_pin.txt 拉 3.4.0。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TP="$ROOT/src/third_party"
PROXY="https://gh-proxy.com"
mkdir -p "$TP"

# path|owner/repo|ref
DEPS="
fmt|fmtlib/fmt|40626af88bd7df9a5fb80be7b25ac85b122d6c21
nlohmann|nlohmann/json|55f93686c01528224f448c19128836e7df245f72
pybind11|pybind/pybind11|a2e59f0e7065404b44dfe92a28aca47ba1378dc4
cpuinfo|pytorch/cpuinfo|5e3d2445e6a84d9599bee2bf78edbb4d80865e1d
cutlass|NVIDIA/cutlass|ad7b2f5e84fcfa124cb02b91d5bd26d238c0459e
NVTX|NVIDIA/NVTX|2942f167cc30c5e3a44a2aecd5b0d9c07ff61a07
protobuf|protocolbuffers/protobuf|d1eca4e4b421cd2997495c4b4e65cea6be4e9b8a
pocketfft|mreineck/pocketfft|0fa0ef591e38c2758e3184c6c23e497b9f732ffa
cudnn_frontend|NVIDIA/cudnn-frontend|666996fe3960f27170d1527e5579ba24c8d3380a
onnx|onnx/onnx|e709452ef2bbc1d113faf678c24e6d3467696e83
sleef|shibatch/sleef|3f6b7b4d2d0c4ab1cbb6d0ce6a2b1bf83497f5bb
"

fetch_one() {
  local path="$1" repo="$2" ref="$3"
  local dest="$TP/$path"
  if [ -d "$dest" ] && [ -n "$(ls -A "$dest" 2>/dev/null)" ]; then
    echo "skip $path (already present)"
    return 0
  fi
  local tgz="/tmp/pt-dep-$path.tgz"
  local url="$PROXY/https://github.com/$repo/archive/$ref.tar.gz"
  echo "fetch $path <- $repo@$ref"
  if ! curl -sSL --retry 3 --retry-delay 3 -m 900 -o "$tgz" "$url"; then
    echo "FAILED download $path"; return 1
  fi
  rm -rf "$dest"; mkdir -p "$dest"
  if ! tar xzf "$tgz" -C "$dest" --strip-components=1; then
    echo "FAILED extract $path"; return 1
  fi
  rm -f "$tgz"
  echo "ok $path ($(du -sh "$dest" | cut -f1))"
}

failed=0
while IFS='|' read -r path repo ref; do
  [ -z "$path" ] && continue
  fetch_one "$path" "$repo" "$ref" || failed=1
done <<< "$DEPS"

# eigen：不是 submodule，按 pin 拉 3.4.0 标签
if [ -z "$(ls -A "$TP/eigen" 2>/dev/null)" ]; then
  echo "fetch eigen <- 3.4.0"
  if curl -sSL --retry 3 --retry-delay 3 -m 900 -o /tmp/pt-dep-eigen.tgz \
      "https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz"; then
    rm -rf "$TP/eigen"; mkdir -p "$TP/eigen"
    tar xzf /tmp/pt-dep-eigen.tgz -C "$TP/eigen" --strip-components=1 && rm -f /tmp/pt-dep-eigen.tgz
    echo "ok eigen ($(du -sh "$TP/eigen" | cut -f1))"
  else
    echo "FAILED eigen"; failed=1
  fi
fi

echo "---- result: failed=$failed ----"
exit $failed

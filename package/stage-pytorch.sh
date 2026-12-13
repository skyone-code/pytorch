#!/bin/bash
# Stage a Hackintosh-pytorch release tree from local build artifacts and cut
# the distributable zip. Run this on the build machine after a torch build
# round whose CUDA libs came from the SAME driver-repo targets/sm_75 round
# (ABI pairing is a hard rule: torch links against the round's lib set).
#
# Usage:  bash package/stage-pytorch.sh <version> [targets-lib-dir]
#         <version>  e.g. 2.8.0-rc1 (used in dir/zip name and VERSION)
#         targets    default: ../driver-repo/targets/sm_75/lib (relative to repo root)
#
# Output: dist/Hackintosh-pytorch-v<version>-sm75/  (staged tree + SHA256SUMS)
#         dist/Hackintosh-pytorch-v<version>-sm75.zip
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd -P)
version=${1:?usage: stage-pytorch.sh <version> [targets-lib-dir]}
targets=${2:-$(cd "$repo_root/../driver-repo/targets/sm_75/lib" 2>/dev/null && pwd -P)}
stage="$repo_root/dist/Hackintosh-pytorch-v$version-sm75"

step() { printf '\n== %s\n' "$*"; }
die()  { printf 'STOP: %s\n' "$*" >&2; exit 1; }

[ -d "$targets" ] || die "targets lib dir not found: $targets (pass it explicitly)"
[ -d "$repo_root/pyroot/torch" ] || die "pyroot/torch missing; run the build first (see README)"

step "torch version from pyroot"
torch_ver=$(python3 - "$repo_root/pyroot" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import torch.version
print(torch.version.__version__)
PY
)
echo "torch $torch_ver / targets: $targets"

step "stage tree at $stage"
rm -rf "$stage"
mkdir -p "$stage/lib" "$stage/pytorch" "$stage/tools"

# template + runtime scripts
for f in env.sh install.sh uninstall.sh smoke.py; do
  cp "$repo_root/package/$f" "$stage/$f"
done
cp "$repo_root/package/tools/"* "$stage/tools/"
chmod 755 "$stage/install.sh" "$stage/uninstall.sh" "$stage/env.sh" "$stage/tools/"*

# torch tree + pure-python runtime deps (resolved from the build python)
for t in torch torchgen functorch; do
  ditto "$repo_root/pyroot/$t" "$stage/pytorch/$t"
done
python3 - "$stage/pytorch" <<'PY'
import importlib.util, os, shutil, sys
dest = sys.argv[1]
mods = ["sympy", "mpmath", "filelock", "jinja2", "markupsafe",
        "networkx", "fsspec", "typing_extensions"]
for m in mods:
    spec = importlib.util.find_spec(m)
    if spec is None or not spec.origin:
        sys.exit(f"dependency not importable on the build python: {m}")
    origin = os.path.realpath(spec.origin)
    name = os.path.basename(origin)
    if name == "__init__.py":           # package directory
        src = os.path.dirname(origin)
        dst = os.path.join(dest, os.path.basename(src))
        if os.path.exists(dst): continue
        shutil.copytree(src, dst, symlinks=False,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    else:                               # single-module file
        shutil.copy2(origin, os.path.join(dest, name))
print("collected:", ", ".join(mods))
PY
find "$stage/pytorch" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

step "relocate torch dylibs (drop build-machine rpaths, point at bundled lib)"
# torch dylibs carry absolute LC_RPATH entries from the build machine
# (build/torch/lib and the dev sdk/bin). Inside the package they must resolve
# against the bundled lib/ instead — otherwise torch's linked cudart/cublas
# stay behind on the build machine while LazyNVRTC dlopens libcuda from the
# package, and the process ends up with two driver trees mixed.
# Modifying the dylibs invalidates their signatures: re-sign ad-hoc.
lib_rel="@loader_path/../../lib"
for dylib in "$stage"/pytorch/torch/lib/*.dylib; do
  removed=0
  while IFS= read -r rp; do
    [ -z "$rp" ] && continue
    case "$rp" in
      /*)
        install_name_tool -delete_rpath "$rp" "$dylib" 2>/dev/null && removed=1 || true ;;
    esac
  done <<EOF
$(otool -l "$dylib" | awk '/LC_RPATH/{f=1;next} f&&$1=="path"{print $2;f=0}')
EOF
  if [ "$removed" = 1 ]; then
    install_name_tool -add_rpath "$lib_rel" "$dylib"
    codesign -f -s - "$dylib"
    echo "relocated $(basename "$dylib")"
  fi
done

# same-round CUDA lib set (13-lib pairs) + runtime workers
# - copy preserving symlinks: plain names (libcuda.dylib ...) are symlinks to
#   the *_nvk real files in targets. Dereferencing them (cp -L) would put TWO
#   independent copies of the shim in the package; torch's LazyNVRTC dlopens
#   libcuda by both the macOS and the Linux name, the process would then hold
#   two driver instances and the un-initialized one answers CUDA calls
#   (cuInit "has not initialized the NVK backend").
# - ptxjit: PTX-JIT helper found next to libcuda_nvk by ptx_loader.c
# - nvrtc_compile: transport worker found next to libnvrtc_nvk by the shim
cp -R "$targets/"*.dylib "$stage/lib/"
for f in ptxjit nvrtc_compile; do
  [ -e "$targets/$f" ] || die "missing $f in targets lib dir (must ship with the libs)"
  cp "$targets/$f" "$stage/lib/$f"
  chmod 755 "$stage/lib/$f"
done
ln -sf libcuda_nvk.dylib "$stage/lib/libcuda.so.1"
ln -sf libnvrtc_nvk.dylib "$stage/lib/libnvrtc.so.12"

step "VERSION provenance"
drv_commit=$(git -C "$repo_root/../driver-repo" rev-parse --short HEAD 2>/dev/null || echo unknown)
cat > "$stage/VERSION" <<EOF
version: $version
torch: $torch_ver
python: cp313 (user-provided)
targets: sm_75
driver-repo commit of CUDA lib round: $drv_commit
libcuda_nvk: $(shasum -a 256 "$stage/lib/libcuda_nvk.dylib" | cut -d' ' -f1)
libvulkan renderer pairing: see driver release notes (>= sm_75 CB0 window fix)
EOF
cat "$stage/VERSION"

step "SHA256SUMS"
( cd "$stage" && find . -type f ! -name SHA256SUMS -print0 | sort -z \
    | xargs -0 shasum -a 256 > SHA256SUMS )
( cd "$stage" && shasum -a 256 -c SHA256SUMS --quiet ) && echo "SHA256SUMS verified"

step "cut zip"
mkdir -p "$repo_root/dist"
zip_path="$repo_root/dist/Hackintosh-pytorch-v$version-sm75.zip"
rm -f "$zip_path"
ditto -c -k --sequesterRsrc --keepParent "$stage" "$zip_path"
echo "zip: $zip_path ($(du -h "$zip_path" | cut -f1))"
shasum -a 256 "$zip_path" | tee "$zip_path.sha256"

cat <<NOTE

Staging complete. Before publishing remember:
- this zip bundles a CUDA lib round; it must be released against a driver
  version whose renderer matches that round (see VERSION, pairing note)
- release-page placement is intentionally NOT a third driver asset yet
NOTE

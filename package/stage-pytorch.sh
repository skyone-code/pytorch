#!/bin/bash
# Stage a Hackintosh-cuda-pytorch release tree and cut the distributable zip.
# Run this on the build machine after a torch build round.
#
# PyTorch is decoupled from the CUDA userland release cadence: this script
# never inspects the userland (no driver-repo targets lookup, no commit or
# libcuda_nvk SHA in VERSION, no version pairing).  The package only requires
# that some Hackintosh-cuda-userland is installed at runtime; install.sh and
# env.sh check the install path for libcuda_nvk.dylib and nothing else.
#
# Usage:  bash package/stage-pytorch.sh <version>
#         <version>  e.g. 2.8.0 (used in dir/zip name and VERSION)
#
# Output: dist/Hackintosh-cuda-pytorch-v<version>-sm75/  (staged tree + SHA256SUMS)
#         dist/Hackintosh-cuda-pytorch-v<version>-sm75.zip
#
# The zip carries ONLY the torch tree + pure-python deps + tools + env/install/
# smoke/uninstall scripts. No lib/, no kernels/, no workers: those live in the
# CUDA userland install tree (/Library/SkyOneCode/cuda-sm75) and are linked at
# runtime through env.sh.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd -P)
version=${1:?usage: stage-pytorch.sh <version>}
stage="$repo_root/dist/Hackintosh-cuda-pytorch-v$version-sm75"

step() { printf '\n== %s\n' "$*"; }
die()  { printf 'STOP: %s\n' "$*" >&2; exit 1; }

[ -d "$repo_root/pyroot/torch" ] || die "pyroot/torch missing; run the build first (see README)"

step "torch version from pyroot"
torch_ver=$(python3 - "$repo_root/pyroot" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import torch.version
print(torch.version.__version__)
PY
)
echo "torch $torch_ver"

step "stage tree at $stage"
rm -rf "$stage"
mkdir -p "$stage/pytorch" "$stage/tools"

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

step "torch dylibs: byte-identical on purpose (no install_name_tool, no re-sign)"
# Do NOT rewrite the torch dylibs. They carry the mem-efficient attention cubins
# inside their fatbin section; rewriting the Mach-O (delete/add LC_RPATH and
# re-sign ad-hoc) invalidates that image data, and the f16 fmha kernel then
# never signals completion until the GPU dead-line kills the context:
#   SDPA f16, B=2 H=8 L=800 D=64  ->  hangs (VK_TIMEOUT) after relocate
#                                  ->  9 ms with the untouched dylib
# Isolation from the build tree instead comes from env.sh, which exports
# DYLD_LIBRARY_PATH=<CUDA userland>/lib; that outranks the absolute LC_RPATH
# entries the build leaves behind, so every CUDA lookup resolves in the
# installed userland tree.
grep -q 'DYLD_LIBRARY_PATH="\$CUDA_USERLAND/lib' "$stage/env.sh" \
  || die "env.sh lost the CUDA_USERLAND DYLD_LIBRARY_PATH pin; torch would resolve a second driver tree"
grep -q 'CUDA_USERLAND="\${NVK_CUDA_USERLAND:-/Library/SkyOneCode/cuda-sm75}"' "$stage/env.sh" \
  || die "env.sh lost the default CUDA userland install path"
grep -q 'libcuda_nvk.dylib' "$stage/install.sh" \
  || die "install.sh lost the CUDA userland presence check"

# Guard: this zip must not carry CUDA libraries, cubins or workers any more.
for f in lib kernels; do
  [ ! -e "$stage/$f" ] || die "staged tree unexpectedly contains $f/"
done
if find "$stage" -name 'libcuda_nvk.dylib' -o -name '*.sm_75.cubin' -o -name 'ptxjit' -o -name 'nvrtc_compile' | grep -q .; then
  die "staged tree contains CUDA userland files; they belong in Hackintosh-cuda-userland"
fi

step "VERSION"
cat > "$stage/VERSION" <<EOF
version: $version
torch: $torch_ver
python: cp313 (user-provided)
targets: sm_75
cuda userland: external, /Library/SkyOneCode/cuda-sm75 (Hackintosh-cuda-userland);
               not bundled and not version-paired (any installed userland works)
kernels: provided by the CUDA userland package (not bundled)
EOF
cat "$stage/VERSION"

step "SHA256SUMS"
( cd "$stage" && find . -type f ! -name SHA256SUMS -print0 | sort -z \
    | xargs -0 shasum -a 256 > SHA256SUMS )
( cd "$stage" && shasum -a 256 -c SHA256SUMS --quiet ) && echo "SHA256SUMS verified"

step "cut zip"
mkdir -p "$repo_root/dist"
zip_path="$repo_root/dist/Hackintosh-cuda-pytorch-v$version-sm75.zip"
rm -f "$zip_path"
ditto -c -k --sequesterRsrc --keepParent "$stage" "$zip_path"
echo "zip: $zip_path ($(du -h "$zip_path" | cut -f1))"
shasum -a 256 "$zip_path" | tee "$zip_path.sha256"

cat <<NOTE

Staging complete. Before publishing remember:
- this zip no longer bundles CUDA libs/cubins; users must have a
  Hackintosh-cuda-userland package installed at /Library/SkyOneCode/cuda-sm75
  (install.sh checks the path and stops when missing)
- no userland version pairing: repack pytorch only when torch itself changes
NOTE

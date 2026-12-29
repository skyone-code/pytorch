#!/bin/bash
# cuda-torch uninstaller: removes the torch/torchgen/functorch/runtime-dep entries
# installed into the official Python 3.13 site-packages tree, plus the helper
# directory site-packages/cuda_torch_runtime/.
# The shared CUDA userland (/Library/SkyOneCode/cuda-sm75) is untouched and the
# 2.8 install tree (/Library/SkyOneCode/pytorch-sm75) is never touched.
set -euo pipefail

[ "$(id -u)" = 0 ] || { echo "STOP: run with sudo" >&2; exit 1; }

PY3=
for c in /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 \
         /usr/local/bin/python3.13 \
         /opt/homebrew/bin/python3.13 \
         "$(command -v python3.13 2>/dev/null || true)"; do
  [ -x "$c" ] || continue
  PY3=$c
  break
done
if [ -n "$PY3" ]; then
  site_dest=$("$PY3" -c 'import site; print(site.getsitepackages()[0])')
else
  site_dest="/Library/Frameworks/Python.framework/Versions/3.13/lib/python3.13/site-packages"
fi
support_dir="$site_dest/cuda_torch_runtime"

removed=0
manifest="$support_dir/installed-site-packages.txt"
if [ -f "$manifest" ]; then
  while IFS= read -r p; do
    [ -n "$p" ] || continue
    case "$p" in
      "$site_dest"/?*)
        case "$p" in
          *".."*)
            echo "STOP: refusing suspicious manifest path: $p" >&2
            exit 1
            ;;
        esac
        ;;
      *)
        echo "STOP: refusing manifest path outside site-packages: $p" >&2
        exit 1
        ;;
    esac
    if [ -e "$p" ] || [ -L "$p" ]; then
      rm -rf "$p"
      echo "removed $p"
      removed=1
    fi
  done < "$manifest"
fi

if [ -d "$support_dir" ]; then
  rm -rf "$support_dir"
  echo "removed $support_dir"
  removed=1
fi

if [ "$removed" = 0 ]; then
  echo "nothing to remove (no manifest or helper dir found)"
else
  echo "note: the shared NVRTC vendor cache under /Library/SkyOneCode/NVK-CUDA/nvrtc-12.9.86/"
  echo "was left in place (shared across Hackintosh CUDA components; delete manually if unwanted)"
fi
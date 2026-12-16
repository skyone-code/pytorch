#!/bin/bash
# Hackintosh-cuda-pytorch uninstaller: removes /Library/SkyOneCode/pytorch-sm75 only.
# The shared CUDA userland (/Library/SkyOneCode/cuda-sm75) and other trees under
# /Library/SkyOneCode are untouched — remove those with their own uninstall.sh.
set -euo pipefail

dest="/Library/SkyOneCode/pytorch-sm75"

[ "$(id -u)" = 0 ] || { echo "STOP: run with sudo" >&2; exit 1; }

[ -d "$dest" ] || { echo "nothing to remove ($dest absent)"; exit 0; }
rm -rf "$dest"
echo "removed $dest"
echo "note: the per-user NVRTC vendor cache under ~/Library/Caches/GeekAudio/NVK-CUDA/"
echo "was left in place (shared across Hackintosh CUDA components; delete manually if unwanted)"

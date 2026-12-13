#!/bin/bash
# Hackintosh-pytorch uninstaller: removes /Library/SkyOneCode/pytorch-sm75 only.
# Other trees under /Library/SkyOneCode (driver, hackintosh-cuda) are untouched.
set -euo pipefail

dest="/Library/SkyOneCode/pytorch-sm75"

[ "$(id -u)" = 0 ] || { echo "STOP: run with sudo" >&2; exit 1; }

[ -d "$dest" ] || { echo "nothing to remove ($dest absent)"; exit 0; }
rm -rf "$dest"
echo "removed $dest"
echo "note: the per-user NVRTC vendor cache under ~/Library/Caches/GeekAudio/NVK-CUDA/"
echo "was left in place (shared across Hackintosh CUDA components; delete manually if unwanted)"

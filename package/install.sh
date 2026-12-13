#!/bin/bash
# Hackintosh-pytorch installer template: verify integrity, install to
# /Library/SkyOneCode/pytorch-sm75 (root:wheel), then fill the NVRTC vendor
# cache and run a GPU smoke test as the invoking user.
# Requires: the LAPQC71 NVIDIA driver (kext + renderer) already installed,
# and python3.13 on the invoking user's PATH (this torch build is cp313).
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd -P)
dest="/Library/SkyOneCode/pytorch-sm75"

step() { printf '\n== %s\n' "$*"; }
die()  { printf 'STOP: %s\n' "$*" >&2; exit 1; }

[ "$(id -u)" = 0 ] || die "run with sudo: sudo bash install.sh (the target /Library/SkyOneCode is root-owned)"

step "integrity check"
[ -f "$here/SHA256SUMS" ] || die "SHA256SUMS missing; package is incomplete"
cd "$here"
shasum -a 256 -c SHA256SUMS --quiet || die "integrity check failed; do not install a modified package"

step "target sanity"
[ "$(uname)" = Darwin ] && [ "$(uname -m)" = x86_64 ] || die "Intel x86_64 macOS required"

# Run a command as the invoking (non-root) user, with its own HOME.
run_as_user() {
  if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
    sudo -H -u "$SUDO_USER" "$@"
  else
    "$@"
  fi
}

step "python3.13 check"
PY3=$(run_as_user /bin/zsh -lc 'command -v python3' 2>/dev/null) || PY3=
[ -n "$PY3" ] || PY3=$(command -v python3 2>/dev/null || true)
[ -n "$PY3" ] || die "python3 not found on PATH"
run_as_user "$PY3" -c 'import sys; assert sys.version_info[:2] == (3, 13), sys.version' \
  || die "CPython 3.13 required (this torch build is cp313); see README prerequisites"

step "install to $dest"
mkdir -p /Library/SkyOneCode
rm -rf "$dest"
ditto "$here" "$dest"
rm -f "$dest/install.sh" "$dest/SHA256SUMS" "$dest/stage-pytorch.sh"
chown -R root:wheel "$dest"

step "fill NVRTC vendor cache (official NVIDIA 12.9.86, ~106MB download, once per user)"
run_as_user "$PY3" "$dest/tools/cache-nvrtc.py" \
  || die "vendor cache download failed; check network, then run: python3 $dest/tools/cache-nvrtc.py"

# Optional: nvJitLink cache — only needed for PTX-JIT of module images,
# not for the torch jiterator path. Best effort.
if run_as_user /bin/bash "$dest/tools/cache-nvjitlink.sh" >/dev/null 2>&1; then
  echo "OK: nvJitLink vendor cache filled"
else
  echo "NOTE: nvJitLink cache not filled (optional; only PTX-JIT needs it)."
fi

step "smoke test (GPU launch + NVRTC jiterator)"
run_as_user /bin/zsh -lc "source '$dest/env.sh' && '$PY3' '$dest/smoke.py'" \
  || die "GPU smoke test failed; check the LAPQC71 driver is installed and loaded"

cat <<USAGE

Installed. Quick start:

  source /Library/SkyOneCode/pytorch-sm75/env.sh
  python3 -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'

python3 on PATH must be CPython 3.13 (torch is cp313). The NVRTC vendor cache
under ~/Library/Caches/GeekAudio/NVK-CUDA/ was filled once during install; it
is per-user and shared across Hackintosh CUDA components.
To remove: sudo bash /Library/SkyOneCode/pytorch-sm75/uninstall.sh
USAGE

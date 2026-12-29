#!/bin/bash
# cuda-torch installer template: verify integrity, install to
# /Library/SkyOneCode/pytorch-sm75 (root:wheel), then fill the NVRTC vendor
# cache and run a GPU smoke test as the invoking user.
# Requires: the LAPQC71 NVIDIA driver (kext + renderer) already installed,
# the Hackintosh-cuda-userland package at /Library/SkyOneCode/cuda-sm75 (this
# package no longer bundles CUDA libraries/cubins/workers), and Python 3.13 for
# the invoking user (cp313 build; the installer offers to auto-download the
# official python.org 3.13.16 macOS pkg when missing).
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

step "CUDA userland check"
[ -f /Library/SkyOneCode/cuda-sm75/lib/libcuda_nvk.dylib ] \
  || die "CUDA userland missing at /Library/SkyOneCode/cuda-sm75; install Hackintosh-cuda-userland-v*-sm75 first (this package no longer bundles CUDA libraries)"

current_console_user() {
  local u=""
  if [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
    printf '%s' "$SUDO_USER"; return 0
  fi
  u=$(/usr/bin/stat -f '%Su' /dev/console 2>/dev/null || true)
  if [ -n "$u" ] && [ "$u" != root ]; then
    printf '%s' "$u"; return 0
  fi
  u=$(/usr/sbin/scutil 2>/dev/null <<'SC' | awk '/Name :/ {print $3; exit}'
show State:/Users/ConsoleUser
SC
)
  [ -n "$u" ] && printf '%s' "$u"
}

# Run a command as the desktop user, with its own HOME.  SkyCC runs this
# installer directly as root via osascript, where SUDO_USER is unset.
run_as_user() {
  local u
  u=$(current_console_user || true)
  if [ -n "$u" ] && [ "$u" != root ]; then
    /usr/bin/sudo -H -u "$u" "$@"
  else
    "$@"
  fi
}

step "python3.13 check"
# This torch build is cp313, so a CPython 3.13 is required (PyPy and other
# implementations will not do).  Look for it in the usual places; if absent,
# offer to fetch and install the official python.org macOS installer.
find_py313() {
  # Prefer explicit absolute paths (sudo secure_path lacks /usr/local/bin),
  # then whatever python3.13 the invoking user's PATH resolves to.
  local c
  for c in /usr/local/bin/python3.13 \
           /opt/homebrew/bin/python3.13 \
           /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 \
           "$(run_as_user /bin/zsh -lc 'command -v python3.13' 2>/dev/null || true)"; do
    [ -x "$c" ] || continue
    "$c" -c 'import sys; assert sys.version_info[:2] == (3, 13), sys.version' 2>/dev/null || continue
    printf '%s' "$c"; return 0
  done
  return 1
}

PY3=$(find_py313) || PY3=
if [ -z "$PY3" ]; then
  # fall back to whatever python3 the user has; accept it if it is 3.13
  u=$(run_as_user /bin/zsh -lc 'command -v python3' 2>/dev/null) || u=
  [ -n "$u" ] || u=$(command -v python3 2>/dev/null || true)
  if [ -n "$u" ] && "$u" -c 'import sys; assert sys.version_info[:2] == (3, 13), sys.version' 2>/dev/null; then
    PY3=$u
  fi
fi

if [ -z "$PY3" ]; then
  # Python 3.13 missing: fetch the official python.org macOS installer and
  # install it silently.  `installer -pkg` is fully headless (this is how
  # CI/MDM deploy pkgs); the file is python.org-signed and verified on install.
  PKG_URL="https://www.python.org/ftp/python/3.13.16/python-3.13.16-macos11.pkg"
  step "install Python 3.13 (official python.org 3.13.16, ~67MB, silent)"
  tmp=$(mktemp -d /var/tmp/py313.XXXXXX)
  curl -fL --progress-bar -o "$tmp/python313.pkg" "$PKG_URL" \
    || { rm -rf "$tmp"; die "Python 3.13 下载失败：$PKG_URL（可 brew install python@3.13 后重跑）"; }
  installer -pkg "$tmp/python313.pkg" -target / \
    || { rm -rf "$tmp"; die "Python 3.13 静默安装失败（可 brew install python@3.13 后重跑）"; }
  rm -rf "$tmp"
  PY3=$(find_py313) || PY3=/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13
  [ -x "$PY3" ] || die "Python 3.13 安装后仍未找到，请手动检查"
fi
printf 'ok  python3.13: %s\n' "$PY3"

step "Python CA certificates"
ca_bundle=$("$PY3" - <<'PY'
import ssl
print(ssl.get_default_verify_paths().openssl_cafile or "")
PY
)
if [ -n "$ca_bundle" ] && [ ! -e "$ca_bundle" ]; then
  if [ -f /etc/ssl/cert.pem ]; then
    mkdir -p "$(dirname "$ca_bundle")"
    ln -sfn /etc/ssl/cert.pem "$ca_bundle"
    echo "ok  linked system CA bundle: $ca_bundle -> /etc/ssl/cert.pem"
  else
    die "no CA bundle available for $PY3 (missing /etc/ssl/cert.pem)"
  fi
fi

step "signature check"
"$PY3" - "$here" <<'PY' || die "Mach-O signature verification failed"
import concurrent.futures
import os
import subprocess
import sys

root = sys.argv[1]
top = os.path.join(root, "pytorch")
MAGICS = {
    b'\xfe\xed\xfa\xce', b'\xce\xfa\xed\xfe',
    b'\xfe\xed\xfa\xcf', b'\xcf\xfa\xed\xfe',
    b'\xca\xfe\xba\xbe', b'\xbe\xba\xfe\xca',
    b'\xca\xfe\xba\xbf', b'\xbf\xba\xfe\xca',
}
paths = []
for dirpath, _dirs, files in os.walk(top):
    for name in files:
        path = os.path.join(dirpath, name)
        if os.path.islink(path) or not os.path.isfile(path):
            continue
        try:
            with open(path, 'rb') as fh:
                if fh.read(4) in MAGICS:
                    paths.append(path)
        except OSError:
            continue
if not paths:
    sys.exit("no Mach-O files found to verify")
paths.sort(key=lambda p: os.path.getsize(p), reverse=True)

def verify(path):
    result = subprocess.run(
        ['/usr/bin/codesign', '--verify', '--strict', path],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return path, result.returncode, result.stderr

workers = min(4, os.cpu_count() or 4)
failures = []
with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
    for path, code, err in pool.map(verify, paths):
        if code != 0:
            failures.append((path, err))
if failures:
    for path, err in failures:
        print(f"unsigned or invalid Mach-O signature: {os.path.relpath(path, root)}", file=sys.stderr)
        if err.strip():
            print(err.strip(), file=sys.stderr)
    sys.exit(1)
print(f"ok  {len(paths)} Mach-O files carry valid signatures")
PY

step "install to $dest"
mkdir -p /Library/SkyOneCode
rm -rf "$dest"
ditto "$here" "$dest"
rm -f "$dest/install.sh" "$dest/SHA256SUMS" "$dest/stage-pytorch.sh"
chown -R root:wheel "$dest"

step "fill NVRTC vendor cache (official NVIDIA 12.9.86, ~106MB download, once per install)"
"$PY3" "$dest/tools/cache-nvrtc.py" \
  || die "vendor cache download failed; check network, then run: sudo python3 $dest/tools/cache-nvrtc.py"

# Optional: nvJitLink cache — only needed for PTX-JIT of module images,
# not for the torch jiterator path. Best effort.
if /bin/bash "$dest/tools/cache-nvjitlink.sh" >/dev/null 2>&1; then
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
  python3.13 -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0))'

CUDA libraries, sm_75 cubins and the ptxjit/nvrtc_compile workers are provided by
/Library/SkyOneCode/cuda-sm75 (Hackintosh-cuda-userland package).
Python 3.13 is required (torch is cp313); if it was missing, this installer
fetched and silently installed the official python.org 3.13.16 macOS pkg. The NVRTC vendor cache
under /Library/SkyOneCode/NVK-CUDA/nvrtc-12.9.86/ was filled once during install
and is shared across Hackintosh CUDA components.
To remove: sudo bash /Library/SkyOneCode/pytorch-sm75/uninstall.sh
USAGE

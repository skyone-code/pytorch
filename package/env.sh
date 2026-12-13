#!/bin/sh
# Hackintosh-pytorch runtime environment — self-locating; source this file.
# Sets PYTHONPATH to the bundled torch tree and DYLD_FALLBACK_LIBRARY_PATH to
# the bundled same-round CUDA 13-lib copy. Nothing outside this directory is
# referenced except the LAPQC71 driver (kext + renderer) and the user-level
# NVRTC vendor cache under ~/Library/Caches.
_PT_HOME="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" 2>/dev/null && pwd -P)" || exit 1
export PYTHONPATH="$_PT_HOME/pytorch${PYTHONPATH:+:$PYTHONPATH}"
export DYLD_FALLBACK_LIBRARY_PATH="$_PT_HOME/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
unset _PT_HOME

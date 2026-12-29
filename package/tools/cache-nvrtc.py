#!/usr/bin/env python3
"""Cache the matching NVIDIA 12.9.86 NVRTC libraries, header and license."""

import argparse
import errno
import hashlib
from pathlib import Path
import os
import shutil
import ssl
import sys
import tempfile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

VERSION = "12.9.86"
CACHE_ROOT = Path("/Library/SkyOneCode/NVK-CUDA")
WHEEL = f"nvidia_cuda_nvrtc_cu12-{VERSION}-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl"
URL = f"https://files.pythonhosted.org/packages/b8/85/e4af82cc9202023862090bfca4ea827d533329e925c758f0cde964cb54b7/{WHEEL}"
WHEEL_SHA = "210cf05005a447e29214e9ce50851e83fc5f4358df8b453155d5e1918094dcb4"
MEMBERS = {
    "nvidia/cuda_nvrtc/lib/libnvrtc.so.12": "7c67c6b51ea0e0279634cebd676ff7efda1674806444520c84430ad5c35fe625",
    "nvidia/cuda_nvrtc/lib/libnvrtc-builtins.so.12.9": "6507cf33450cfb22970c2c1e7aa8e7c0a33e39d864720277b05f61a92791e2e8",
    "nvidia/cuda_nvrtc/include/nvrtc.h": "8bb76fd77dd057d36576d6e91123412b3c44d5bba355d1e4f298906b193ea1be",
    f"nvidia_cuda_nvrtc_cu12-{VERSION}.dist-info/licenses/License.txt": "ad6f5853fba0ca0d159d0f58d49ae49830c2f8c93f7a92648b9ce90adb4c6ccd",
}


def verify_file(path, expected):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing regular file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def ca_context():
    context = ssl.create_default_context()
    if context.cert_store_stats().get("x509_ca", 0) == 0:
        for bundle in ("/etc/ssl/cert.pem", "/private/etc/ssl/cert.pem"):
            if os.path.isfile(bundle):
                context.load_verify_locations(bundle)
                break
    return context


def verify_cache(directory):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"missing cache directory: {directory}")
    for member, digest in MEMBERS.items():
        verify_file(directory / Path(member).name, digest)


def install(directory, wheel):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".nvrtc-", dir=directory.parent) as scratch:
        work = Path(scratch)
        if wheel is None:
            wheel = work / WHEEL
            with urlopen(URL, timeout=60, context=ca_context()) as response, wheel.open("wb") as dst:
                shutil.copyfileobj(response, dst)
        verify_file(wheel, WHEEL_SHA)
        stage = work / "cache"
        stage.mkdir(mode=0o755)
        with ZipFile(wheel) as archive:
            for member in MEMBERS:
                target = stage / Path(member).name
                with archive.open(member) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
                os.chmod(target, 0o644)
        os.chmod(stage, 0o755)
        verify_cache(stage)
        try:
            stage.rename(directory)
        except OSError as exc:
            if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            verify_cache(directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--wheel", type=Path, help="use a downloaded wheel when populating the cache")
    group.add_argument("--verify", action="store_true", help="verify existing files without writing")
    parser.add_argument("--cache-dir", type=Path,
                        default=CACHE_ROOT / f"nvrtc-{VERSION}")
    args = parser.parse_args()
    directory = args.cache_dir.expanduser()
    if args.verify or os.path.lexists(directory):
        verify_cache(directory)
    else:
        install(directory, args.wheel)
    print(f"Verified NVIDIA NVRTC {VERSION}, builtins, public header and license: {directory}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, BadZipFile, KeyError) as exc:
        sys.exit(f"cache-nvrtc: {exc}")

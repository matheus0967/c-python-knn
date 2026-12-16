"""Build the C core as a shared library Python can load with ctypes.

Usage: python build.py
Works on Linux, macOS and Windows (needs gcc or clang on PATH).
"""
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def library_name() -> str:
    system = platform.system()
    if system == "Windows":
        return "cknn.dll"
    if system == "Darwin":
        return "libcknn.dylib"
    return "libcknn.so"


def main() -> int:
    compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
    if compiler is None:
        print("No C compiler found. Install gcc or clang and try again.")
        return 1
    out_dir = ROOT / "build"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / library_name()
    cmd = [
        compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Wpedantic",
        "-shared", "-fPIC", "-I", str(ROOT / "include"),
        str(ROOT / "src" / "cknn.c"), "-o", str(out),
    ]
    if platform.system() != "Windows":
        cmd.append("-lm")
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Built {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Compile `cpp/engine.cpp` into a portable statically-linked shared library for Python ctypes."""

import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "cpp" / "engine.cpp"
OUT_DIR = ROOT / "src" / "neural"


def build():
    ext = ".dll" if platform.system() == "Windows" else (".dylib" if platform.system() == "Darwin" else ".so")
    out_path = OUT_DIR / f"cpp_engine{ext}"
    tmp_out = out_path.with_name(f".{out_path.stem}.building.{os.getpid()}{ext}")

    cmd = ["g++", "-O3", "-mavx2", "-mfma", "-std=c++17", "-shared", str(SRC), "-o", str(tmp_out)]
    if platform.system() == "Windows":
        # Full -static embeds libgcc_s_seh, libstdc++, and winpthreads so Python 3.8+ CDLL needs zero extra DLLs
        cmd = [
            "g++",
            "-O3",
            "-mavx2",
            "-mfma",
            "-std=c++17",
            "-shared",
            "-static",
            str(SRC),
            "-o",
            str(tmp_out),
        ]
    else:
        cmd.insert(2, "-fPIC")

    print("Compiling:", " ".join(cmd))
    try:
        subprocess.run(cmd, check=True)
        try:
            os.replace(tmp_out, out_path)
        except PermissionError:
            if platform.system() != "Windows" or not out_path.exists():
                raise
            # Windows allows renaming/moving an in-use DLL on the same NTFS volume while
            # keeping existing processes' mapped file handles completely undisturbed.
            park_dir = ROOT / "runs" / ".locked_dlls"
            park_dir.mkdir(parents=True, exist_ok=True)
            parked_path = park_dir / f"{out_path.stem}.{int(time.time() * 1000)}{ext}"
            os.replace(out_path, parked_path)
            os.replace(tmp_out, out_path)
            print(f"Parked in-use DLL safely -> {parked_path}")
    finally:
        if tmp_out.exists():
            try:
                tmp_out.unlink()
            except OSError:
                pass
    print(f"Built native C++17 engine: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


if __name__ == "__main__":
    try:
        build()
    except Exception as exc:
        print(f"Build failed: {exc}", file=sys.stderr)
        raise SystemExit(1)

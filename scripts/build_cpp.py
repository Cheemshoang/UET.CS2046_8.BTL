"""Compile `cpp/engine.cpp` into a portable statically-linked shared library for Python ctypes."""

from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "cpp" / "engine.cpp"
OUT_DIR = ROOT / "src" / "neural"


def build():
    ext = ".dll" if platform.system() == "Windows" else (".dylib" if platform.system() == "Darwin" else ".so")
    out_path = OUT_DIR / f"cpp_engine{ext}"

    cmd = ["g++", "-O3", "-mavx2", "-mfma", "-std=c++17", "-shared", str(SRC), "-o", str(out_path)]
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
            str(out_path),
        ]
    else:
        cmd.insert(2, "-fPIC")

    print("Compiling:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"Built native C++17 engine: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


if __name__ == "__main__":
    try:
        build()
    except Exception as exc:
        print(f"Build failed: {exc}", file=sys.stderr)
        raise SystemExit(1)

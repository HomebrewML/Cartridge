"""Build script for Cartridge pure-C11 (`_atari_c`) and optional single-source CUDA (`_atari_cuda`) extensions."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


def _find_nvcc() -> str | None:
    if os.environ.get("CARTRIDGE_NO_CUDA", "0") == "1":
        return None
    env_nvcc = os.environ.get("CUDACXX")
    if env_nvcc and Path(env_nvcc).is_file():
        return env_nvcc
    found = shutil.which("nvcc")
    if found:
        return found
    for cand in ("/usr/local/cuda/bin/nvcc", "/usr/bin/nvcc"):
        if Path(cand).is_file():
            return cand
    return None


def _format_gencodes(caps: list[str]) -> list[str]:
    out: list[str] = []
    for c in caps:
        out.extend(["-gencode", f"arch=compute_{c},code=sm_{c}"])
    max_arch = max(caps, key=int)
    out.extend(["-gencode", f"arch=compute_{max_arch},code=compute_{max_arch}"])
    return out


def _detect_cuda_gencodes() -> list[str]:
    override = os.environ.get("CARTRIDGE_CUDA_ARCH", "").strip()
    if override:
        caps = sorted({arch.strip().replace(".", "") for arch in override.split(",") if arch.strip()}, key=int)
        if caps:
            return _format_gencodes(caps)
    smi = shutil.which("nvidia-smi")
    if smi:
        proc = subprocess.run(
            [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            caps = sorted({line.strip().replace(".", "") for line in proc.stdout.splitlines() if line.strip()}, key=int)
            if caps:
                return _format_gencodes(caps)
    return _format_gencodes(["80", "86", "89", "90"])


class _CartridgeBuildExt(build_ext):
    """Build `_atari_c` via setuptools and optionally compile `_atari_cuda` via `nvcc` when available."""

    def run(self) -> None:
        super().run()
        nvcc = _find_nvcc()
        if nvcc is None:
            return
        root = Path(__file__).resolve().parent
        csrc_dir = root / "csrc"
        src = csrc_dir / "atari_cuda.cu"
        if not src.is_file():
            return
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        out_path = Path(self.build_lib) / "cartridge" / f"_atari_cuda{ext_suffix}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        deps = [src, *sorted(csrc_dir.glob("*.h"))]
        newest_src_mtime = max(p.stat().st_mtime for p in deps)
        needs_build = bool(self.force) or not out_path.is_file() or out_path.stat().st_mtime < newest_src_mtime
        if needs_build:
            py_inc = sysconfig.get_path("include")
            plat_inc = sysconfig.get_path("platinclude")
            cmd = [
                nvcc,
                "-O3",
                "-std=c++17",
                "--fmad=false",
                "--shared",
                "-Xcompiler",
                "-fPIC,-O3",
                f"-I{csrc_dir}",
                f"-I{py_inc}",
                f"-I{plat_inc}",
                *_detect_cuda_gencodes(),
                str(src),
                "-o",
                str(out_path),
            ]
            print(f"[cartridge] Building CUDA extension: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True)
        if self.inplace:
            inplace_dst = root / "cartridge" / f"_atari_cuda{ext_suffix}"
            if out_path.resolve() != inplace_dst.resolve():
                shutil.copy2(out_path, inplace_dst)


use_openmp = os.environ.get("CARTRIDGE_OPENMP", "0" if sys.platform == "darwin" else "1") == "1"
extra_compile_args = ["-O3", "-std=c11", "-ffp-contract=off", "-Wall", "-Wextra", "-Wno-unused-function", "-Wno-unused-parameter"]
extra_link_args: list[str] = []
if use_openmp:
    extra_compile_args.append("-fopenmp")
    extra_link_args.append("-fopenmp")
if os.environ.get("CARTRIDGE_NATIVE", "0") == "1":
    extra_compile_args.append("-march=native")

setup(
    ext_modules=[
        Extension(
            "cartridge._atari_c",
            sources=["csrc/atari_c_engine.c", "csrc/_atari_c.c"],
            depends=[
                "csrc/atari_c.h",
                "csrc/atari_core.h",
                "csrc/games_part1.h",
                "csrc/games_part2.h",
                "csrc/render_rgb.h",
            ],
            include_dirs=["csrc", np.get_include()],
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
            libraries=["m"],
            define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
        )
    ],
    cmdclass={"build_ext": _CartridgeBuildExt},
)

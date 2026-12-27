"""Build script for the pure-C11 `cartridge._atari_c` extension."""

from __future__ import annotations

import os
import sys

import numpy as np
from setuptools import Extension, setup

use_openmp = os.environ.get("CARTRIDGE_OPENMP", "0" if sys.platform == "darwin" else "1") == "1"
extra_compile_args = ["-O3", "-std=c11", "-Wall", "-Wextra", "-Wno-unused-function", "-Wno-unused-parameter"]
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
            depends=["csrc/atari_c.h", "csrc/games_part1.h", "csrc/games_part2.h", "csrc/render_rgb.h"],
            include_dirs=["csrc", np.get_include()],
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
            libraries=["m"],
            define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
        )
    ]
)

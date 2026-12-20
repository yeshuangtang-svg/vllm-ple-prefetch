"""Build the Linux span reader against the active Python interpreter."""

import subprocess, sysconfig, os
from pathlib import Path

if __name__ == "__main__":
    subprocess.run(
        [
            os.environ.get("CXX", "g++"),
            "-I" + sysconfig.get_path("include"),
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-shared",
            "-pthread",
            "fs_io_spans.cpp",
            "spans_module.cpp",
            "-o",
            "eng_spans.so",
        ],
        cwd=Path(__file__).resolve().parent,
        check=True,
    )

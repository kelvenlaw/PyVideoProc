import os
import subprocess

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, library_paths

MODULE_NAME = "pvp"

os.environ.setdefault("CC", "gcc")
os.environ.setdefault("CXX", "g++")


def pkg_config(package, flag):
    try:
        output = subprocess.check_output(["pkg-config", flag, package]).decode().strip()
        if not output:
            return []
        return output.split()
    except subprocess.CalledProcessError:
        return []


def uniq(items):
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def env_flag(name, default=False):
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def detect_backend():
    backend = os.getenv("PVP_BACKEND", "auto").strip().lower()
    if backend not in {"auto", "cuda", "amd"}:
        raise RuntimeError(
            f"Unsupported PVP_BACKEND={backend!r}. "
            "Use one of: auto, cuda, amd."
        )

    if backend != "auto":
        return backend

    try:
        import torch
    except Exception:
        return "cuda"

    return "amd" if getattr(torch.version, "hip", None) else "cuda"


BACKEND = detect_backend()
SKIP_BUILD = env_flag("PVP_SKIP_BUILD", False)

if SKIP_BUILD:
    print("[PVP build] PVP_SKIP_BUILD=1, skip building C++ extension.")
    setup(name=MODULE_NAME, ext_modules=[], cmdclass={"build_ext": BuildExtension})
else:
    # NOTE:
    # Current C++ extension is still NVIDIA-oriented (TensorRT/NPP/CUDA APIs).
    # AMD/ROCm runtime is currently supported in Python path (main.py) without pvp.
    if BACKEND == "amd":
        raise RuntimeError(
            "PVP_BACKEND=amd is not yet supported by scripts/setup.py, because the current "
            "C++ extension still depends on TensorRT/NPP/CUDA-specific symbols.\n"
            "Use Python AMD path in main.py and set PVP_SKIP_BUILD=1 if you need installation "
            "without compiling pvp."
        )

    # Gather FFmpeg flags
    ffmpeg_packages = ["libavcodec", "libavformat", "libavutil", "libswscale"]
    include_dirs = []
    library_dirs = []
    libraries = ["nppicc", "nppig", "nppc", "nvinfer", "nvinfer_plugin"]

    for pkg in ffmpeg_packages:
        cflags = pkg_config(pkg, "--cflags")
        libs = pkg_config(pkg, "--libs")

        for flag in cflags:
            if flag.startswith("-I"):
                include_dirs.append(flag[2:])

        for flag in libs:
            if flag.startswith("-L"):
                library_dirs.append(flag[2:])
            elif flag.startswith("-l"):
                libraries.append(flag[2:])

    include_dirs = uniq(include_dirs)
    library_dirs = uniq(library_dirs)
    libraries = uniq(libraries)

    if "/lib/x86_64-linux-gnu" not in library_dirs:
        library_dirs.append("/lib/x86_64-linux-gnu")

    rpath_dirs = uniq(library_paths() + library_dirs)
    extra_link_args = [f"-Wl,-rpath,{p}" for p in rpath_dirs]

    print(f"[PVP build] backend={BACKEND}")
    print(f"[PVP build] include_dirs={include_dirs}")
    print(f"[PVP build] library_dirs={library_dirs}")
    print(f"[PVP build] libraries={libraries}")

    setup(
        name=MODULE_NAME,
        ext_modules=[
            CUDAExtension(
                MODULE_NAME,
                [
                    "cpp/src/Decoder.cpp",
                    "cpp/src/Encoder.cpp",
                    "cpp/src/bgr_to_nv12.cu",
                    "cpp/src/Yolo26DetTRT.cpp",
                    "cpp/src/preprocess.cu",
                    "cpp/bindings.cpp",
                ],
                include_dirs=include_dirs,
                library_dirs=library_dirs,
                libraries=libraries,
                extra_compile_args={"cxx": ["-std=c++17"], "nvcc": ["-O3", "-std=c++17"]},
                extra_link_args=extra_link_args,
            )
        ],
        cmdclass={"build_ext": BuildExtension},
    )

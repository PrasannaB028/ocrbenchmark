"""CPU-only runtime enforcement, hardware inspection, and model provenance."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional


def enforce_cpu_env(
    *,
    cpu_threads: Optional[int] = None,
    enable_mkldnn: Optional[bool] = None,
    offline: bool = False,
) -> Dict[str, str]:
    """Configure environment variables strictly for local CPU-only execution.

    Must be called BEFORE importing ``paddle``, ``paddleocr``, or ``paddlex``.
    """
    applied: Dict[str, str] = {
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
        "FLAGS_selected_gpus": "",
        "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True",
    }
    if cpu_threads is not None:
        t_str = str(int(cpu_threads))
        applied["PADDLE_PDX_CPU_NUM_THREADS"] = t_str
        applied["MKL_NUM_THREADS"] = t_str
        applied["OMP_NUM_THREADS"] = "1"
        applied["OPENBLAS_NUM_THREADS"] = "1"
    if enable_mkldnn is not None:
        val = "1" if enable_mkldnn else "0"
        applied["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = val
        # Never force FLAGS_use_mkldnn=1 globally: PaddleX relies on MKLDNN_BLOCKLIST
        # to keep UVDoc, SLANeXt_wired, SLANet_plus, etc. off oneDNN to avoid C++ crashes.
        if not enable_mkldnn:
            applied["FLAGS_use_mkldnn"] = "0"
    if offline:
        applied["HF_HUB_OFFLINE"] = "1"
        applied["NO_PROXY"] = "*"
    for key, value in applied.items():
        os.environ[key] = value
    return applied


def assert_paddle_cpu_runtime() -> Dict[str, Any]:
    """Import Paddle and assert CPU-only execution."""
    import paddle

    compiled_cuda = bool(paddle.is_compiled_with_cuda())
    if compiled_cuda:
        raise RuntimeError(
            "CPU-only constraint violated: installed paddlepaddle is compiled with CUDA."
        )
    paddle.set_device("cpu")
    active_device = str(paddle.device.get_device())
    if not active_device.startswith("cpu"):
        raise RuntimeError(f"Expected cpu device, got {active_device!r}.")
    return {
        "paddle_version": str(paddle.__version__),
        "compiled_with_cuda": compiled_cuda,
        "active_device": active_device,
    }


def query_windows_cpu_features() -> Dict[str, bool]:
    """Query x86_64 SIMD features on Windows via kernel32.IsProcessorFeaturePresent."""
    if os.name != "nt":
        return {}
    k32 = ctypes.windll.kernel32
    feature_ids = {
        "sse3": 13,
        "ssse3": 36,
        "sse4_1": 37,
        "sse4_2": 38,
        "avx": 39,
        "avx2": 40,
        "avx512f": 41,
    }
    return {
        name: bool(k32.IsProcessorFeaturePresent(fid))
        for name, fid in feature_ids.items()
    }


def collect_system_profile() -> Dict[str, Any]:
    """Collect CPU topology, RAM, OS, Python, and installed ML package versions."""
    import psutil

    mem = psutil.virtual_memory()
    cpu_name = platform.processor()
    if os.name == "nt":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1 -ExpandProperty Name)",
                ],
                text=True,
                timeout=5,
            ).strip()
            if out:
                cpu_name = out
        except Exception:
            pass

    pkg_versions: Dict[str, Optional[str]] = {}
    for mod_name in ("paddle", "paddleocr", "paddlex", "onnxruntime", "pymupdf", "PIL"):
        try:
            mod = __import__(mod_name)
            pkg_versions[mod_name] = getattr(mod, "__version__", "unknown")
        except Exception:
            pkg_versions[mod_name] = None

    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "cpu_model": cpu_name,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_total_bytes": int(mem.total),
        "ram_available_bytes": int(mem.available),
        "cpu_features": query_windows_cpu_features(),
        "package_versions": pkg_versions,
    }


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a local file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def inspect_paddlex_model_cache(
    model_names: Optional[List[str]] = None,
    cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Inspect downloaded official model files, sizes, and SHA-256 hashes."""
    root = cache_dir or (Path.home() / ".paddlex" / "official_models")
    if not root.exists():
        return {"cache_dir": str(root), "exists": False, "models": {}}

    targets = (
        [root / name for name in model_names]
        if model_names
        else sorted(p for p in root.iterdir() if p.is_dir())
    )
    models: Dict[str, Any] = {}
    for model_dir in targets:
        if not model_dir.exists():
            models[model_dir.name] = {"cached": False, "path": str(model_dir)}
            continue
        files_info: Dict[str, Any] = {}
        total_bytes = 0
        for file_path in sorted(model_dir.iterdir()):
            if file_path.is_file():
                size = int(file_path.stat().st_size)
                total_bytes += size
                entry: Dict[str, Any] = {"bytes": size}
                if file_path.suffix in {".json", ".pdiparams", ".yml", ".yaml", ".pdmodel"}:
                    entry["sha256"] = sha256_file(file_path)
                files_info[file_path.name] = entry
        models[model_dir.name] = {
            "cached": True,
            "path": str(model_dir),
            "total_bytes": total_bytes,
            "files": files_info,
        }
    return {"cache_dir": str(root), "exists": True, "models": models}

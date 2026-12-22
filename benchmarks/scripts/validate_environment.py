"""Validate and record the isolated VeriDoc benchmark Python environment."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REQUIRED_PACKAGES = (
    "torch",
    "transformers",
    "accelerate",
    "sentencepiece",
    "huggingface_hub",
    "psutil",
)


def processor_name() -> str:
    """Read the Windows CPU marketing name when available."""
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except (ImportError, OSError):
        return platform.processor()


def diagnose() -> dict[str, Any]:
    """Inspect required imports, versions, pip consistency, CPU, RAM, and CUDA."""
    package_versions: dict[str, str | None] = {}
    import_results: dict[str, str] = {}
    for package in REQUIRED_PACKAGES:
        try:
            importlib.import_module(package)
            import_results[package] = "ok"
            package_versions[package] = importlib.metadata.version(package)
        except Exception as exc:
            import_results[package] = f"failed: {type(exc).__name__}: {exc}"
            package_versions[package] = None

    pip_check = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        capture_output=True,
        text=True,
        check=False,
    )
    diagnostics: dict[str, Any] = {
        "diagnosed_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "processor": processor_name(),
        "package_versions": package_versions,
        "imports": import_results,
        "pip_check": {
            "return_code": pip_check.returncode,
            "stdout": pip_check.stdout.strip(),
            "stderr": pip_check.stderr.strip(),
        },
        "physical_cpu_cores": None,
        "logical_cpu_threads": None,
        "available_memory_bytes": None,
        "total_memory_bytes": None,
        "torch_threads": None,
        "torch_interop_threads": None,
        "cuda_available": None,
        "cuda_device_count": None,
    }

    try:
        psutil = importlib.import_module("psutil")
        memory = psutil.virtual_memory()
        diagnostics["physical_cpu_cores"] = psutil.cpu_count(logical=False)
        diagnostics["logical_cpu_threads"] = psutil.cpu_count(logical=True)
        diagnostics["available_memory_bytes"] = memory.available
        diagnostics["total_memory_bytes"] = memory.total
    except Exception as exc:
        diagnostics["resource_diagnostics_error"] = (
            f"{type(exc).__name__}: {exc}"
        )

    try:
        torch = importlib.import_module("torch")
        diagnostics["torch_threads"] = torch.get_num_threads()
        diagnostics["torch_interop_threads"] = torch.get_num_interop_threads()
        diagnostics["cuda_available"] = torch.cuda.is_available()
        diagnostics["cuda_device_count"] = torch.cuda.device_count()
    except Exception as exc:
        diagnostics["torch_diagnostics_error"] = f"{type(exc).__name__}: {exc}"

    required_ok = all(value == "ok" for value in import_results.values())
    diagnostics["valid"] = (
        sys.version_info[:2] == (3, 11)
        and required_ok
        and pip_check.returncode == 0
        and diagnostics["available_memory_bytes"] is not None
    )
    return diagnostics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()

    result = diagnose()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

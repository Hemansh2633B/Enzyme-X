"""Runtime hardware and optional-engine probing for simulation.

No GPU is assumed.  Detection is ordered CUDA, OpenCL/Apple, then CPU, and
all probes degrade to an explicit unavailable/false value when a tool is missing.
"""

from __future__ import annotations

import ctypes.util
import importlib.util
import platform
import shutil
import sys
from typing import Any


def _package_present(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False


def _opencl_library() -> bool:
    return bool(ctypes.util.find_library("OpenCL")) or shutil.which("clinfo") is not None


def detect_simulation_hardware() -> dict[str, Any]:
    """Return a JSON-safe hardware profile without requiring OpenMM.

    The first available accelerator wins.  ``platform`` is one of
    ``cuda``, ``opencl``, ``apple``, or ``cpu``; this is a preference, not a
    claim that OpenMM has been loaded or that a GPU run succeeded.
    """

    cuda = False
    try:
        from enzyme_x.hpc.hardware import discover_hardware

        hardware = discover_hardware()
        gpus = hardware.get("gpus") or []
        cuda = bool(gpus) and any("cuda" in str(gpu.get("driver", "")).lower() for gpu in gpus)
        # nvidia-smi is the reliable signal used by the HPC inventory.  Some
        # profiles do not include a driver string, so retain a direct probe.
        if not cuda and shutil.which("nvidia-smi"):
            cuda = True
    except Exception:  # noqa: BLE001 - hardware inventory is informational
        hardware = {}
        cuda = shutil.which("nvidia-smi") is not None

    apple = sys.platform == "darwin"
    opencl = _opencl_library()
    if cuda:
        selected = "cuda"
    elif opencl:
        selected = "opencl"
    elif apple:
        selected = "apple"
    else:
        selected = "cpu"
    return {
        "platform": selected,
        "preference_order": ["cuda", "opencl", "apple", "cpu"],
        "cuda": cuda,
        "opencl": opencl,
        "apple": apple,
        "cpu": True,
        "python": sys.version.split()[0],
        "system": platform.system(),
        "hardware": hardware,
    }


def inspect_openmm_platforms() -> dict[str, Any]:
    """Inspect OpenMM platforms lazily; return an unavailable report on CPU-only hosts."""

    if not _package_present("openmm"):
        return {"available": False, "platforms": [], "reason": "openmm is not installed"}
    try:
        import openmm

        platforms = []
        for index in range(openmm.Platform.getNumPlatforms()):
            item = openmm.Platform.getPlatform(index)
            platforms.append({"name": item.getName(), "index": index})
        return {
            "available": True,
            "platforms": platforms,
            "names": [item["name"] for item in platforms],
            "reason": None,
        }
    except Exception as exc:  # noqa: BLE001 - a broken optional install is a report
        return {
            "available": False,
            "platforms": [],
            "reason": f"OpenMM platform probe failed: {type(exc).__name__}",
        }


def detect_platform(requested: str | None = None) -> str:
    """Resolve ``auto``/requested platform to the hardware preference order."""

    if requested and requested.lower() not in {"", "auto"}:
        return requested.lower()
    return str(detect_simulation_hardware()["platform"])


def executable_availability() -> dict[str, dict[str, Any]]:
    """Probe optional external tools without executing them."""

    specs = {
        "openmm": ("openmm", _package_present("openmm")),
        "bioemu": ("bioemu", _package_present("bioemu")),
        "vina": ("vina", _package_present("vina") or shutil.which("vina") is not None),
        "gromacs": ("gmx", shutil.which("gmx") is not None or shutil.which("gmx_mpi") is not None),
    }
    return {
        key: {"package": package, "available": available}
        for key, (package, available) in specs.items()
    }


__all__ = [
    "detect_platform",
    "detect_simulation_hardware",
    "executable_availability",
    "inspect_openmm_platforms",
]

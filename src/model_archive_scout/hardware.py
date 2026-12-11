"""Cross-platform local hardware detection and model-fit threshold derivation.

Detects:
- Operating system and CPU architecture
- Total system RAM (macOS sysctl, Linux /proc/meminfo, fallback os.sysconf)
- Apple Silicon unified memory (when running on darwin/arm64)
- NVIDIA GPUs via `nvidia-smi`
- AMD GPUs via `rocm-smi` or Linux DRM sysfs (`mem_info_vram_total`)
- Intel GPUs via `lspci` / Linux DRM sysfs
- Mounted filesystems and free disk space across candidate storage locations

All parsers are exposed as pure functions so they are directly unit-testable
without touching host devices.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

GB = 1_000_000_000
GIB = 1024**3


@dataclass
class GPUDevice:
    vendor: str  # "apple", "nvidia", "amd", "intel", "unknown"
    name: str
    vram_bytes: int
    unified: bool = False

    @property
    def vram_gb(self) -> float:
        return round(self.vram_bytes / GB, 2)


@dataclass
class MountInfo:
    path: str
    total_bytes: int
    free_bytes: int

    @property
    def free_gb(self) -> float:
        return round(self.free_bytes / GB, 1)

    @property
    def total_gb(self) -> float:
        return round(self.total_bytes / GB, 1)


@dataclass
class HardwareProfile:
    os_name: str
    arch: str
    cpu_cores: int
    ram_bytes: int
    gpus: list[GPUDevice] = field(default_factory=list)
    mounts: list[MountInfo] = field(default_factory=list)

    @property
    def ram_gb(self) -> float:
        return round(self.ram_bytes / GB, 1)

    @property
    def max_gpu_vram_bytes(self) -> int:
        return max((g.vram_bytes for g in self.gpus), default=0)

    @property
    def total_gpu_vram_bytes(self) -> int:
        return sum(g.vram_bytes for g in self.gpus)

    @property
    def is_apple_silicon(self) -> bool:
        return any(g.vendor == "apple" and g.unified for g in self.gpus)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FitThresholds:
    """Decimal-byte size thresholds used to bucket candidate models."""

    clean_gpu_bytes: int
    hybrid_offload_bytes: int
    future_cold_bytes: int
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_proc_meminfo(text: str) -> int:
    """Parse Linux /proc/meminfo MemTotal into bytes."""
    m = re.search(r"^MemTotal:\s+(\d+)\s+kB", text, re.MULTILINE)
    if not m:
        return 0
    return int(m.group(1)) * 1024


def parse_nvidia_smi_csv(text: str) -> list[GPUDevice]:
    """Parse `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits`."""
    gpus: list[GPUDevice] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or "," not in line:
            continue
        name, mem_str = [part.strip() for part in line.rsplit(",", 1)]
        if not name:
            continue
        m = re.search(r"(\d+)", mem_str)
        if not m:
            continue
        vram_bytes = int(m.group(1)) * 1024 * 1024  # MiB -> bytes
        gpus.append(GPUDevice(vendor="nvidia", name=name, vram_bytes=vram_bytes))
    return gpus


def parse_rocm_smi_mem(text: str) -> list[GPUDevice]:
    """Parse `rocm-smi --showmeminfo vram` output into GPUDevice entries."""
    gpus: list[GPUDevice] = []
    for m in re.finditer(
        r"GPU\[(\d+)\]\s*:\s*VRAM Total Memory \(B\):\s*(\d+)", text
    ):
        idx, raw_bytes = m.group(1), int(m.group(2))
        gpus.append(
            GPUDevice(vendor="amd", name=f"AMD GPU {idx}", vram_bytes=raw_bytes)
        )
    return gpus


def parse_macos_sysctl(sysctl_out: str, cpu_brand: str = "") -> tuple[int, list[GPUDevice]]:
    """Parse macOS `sysctl -n hw.memsize` output and Apple Silicon unified memory."""
    mem_bytes = 0
    m = re.search(r"(\d+)", sysctl_out or "")
    if m:
        mem_bytes = int(m.group(1))
    gpus: list[GPUDevice] = []
    if mem_bytes > 0:
        # On Apple Silicon, macOS defaults wired GPU allocation to ~75% of unified RAM
        usable_gpu = int(mem_bytes * 0.75)
        name = cpu_brand.strip() or "Apple Silicon Unified GPU"
        gpus.append(
            GPUDevice(
                vendor="apple",
                name=name,
                vram_bytes=usable_gpu,
                unified=True,
            )
        )
    return mem_bytes, gpus


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        res = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
        return res.stdout if res.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _detect_linux_ram() -> int:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        try:
            return parse_proc_meminfo(meminfo.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages * page_size)
    except (AttributeError, ValueError, OSError):
        pass
    return 0


def _detect_linux_sysfs_gpus() -> list[GPUDevice]:
    """Detect AMD or Intel GPUs with exposed DRM VRAM counters on Linux."""
    gpus: list[GPUDevice] = []
    drm_root = Path("/sys/class/drm")
    if not drm_root.is_dir():
        return gpus
    for card in sorted(drm_root.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        dev = card / "device"
        vendor_file = dev / "vendor"
        vram_file = dev / "mem_info_vram_total"
        if not vendor_file.is_file():
            continue
        try:
            vendor_hex = vendor_file.read_text().strip().lower()
        except OSError:
            continue
        if vendor_hex == "0x1002":
            vendor = "amd"
        elif vendor_hex == "0x8086":
            vendor = "intel"
        else:
            continue
        vram = 0
        if vram_file.is_file():
            try:
                vram = int(vram_file.read_text().strip())
            except (OSError, ValueError):
                vram = 0
        # Intel Xe / i915 sometimes exposes lmem_total_bytes
        if vram == 0:
            for alt in (dev / "tile0/memory/lmem_total_bytes", dev / "lmem_total_bytes"):
                if alt.is_file():
                    try:
                        vram = int(alt.read_text().strip())
                        break
                    except (OSError, ValueError):
                        pass
        if vram > 0:
            gpus.append(
                GPUDevice(
                    vendor=vendor,
                    name=f"{vendor.upper()} GPU ({card.name})",
                    vram_bytes=vram,
                )
            )
    return gpus


def detect_mounts(extra_paths: list[Path] | None = None) -> list[MountInfo]:
    """Return deduplicated mount points with real free/total disk bytes."""
    candidates: list[Path] = [Path.home(), Path.cwd()]
    for p in (Path("/"), Path("/mnt"), Path("/Volumes"), Path("/data"), Path("/opt")):
        if p.exists():
            candidates.append(p)
            if p in (Path("/mnt"), Path("/Volumes")):
                try:
                    for child in sorted(p.iterdir()):
                        if child.is_dir():
                            candidates.append(child)
                except OSError:
                    pass
    if extra_paths:
        candidates.extend(extra_paths)

    seen_dev: set[int] = set()
    mounts: list[MountInfo] = []
    for path in candidates:
        try:
            resolved = path.resolve()
            st = os.stat(resolved)
            if st.st_dev in seen_dev:
                continue
            seen_dev.add(st.st_dev)
            du = shutil.disk_usage(resolved)
            mounts.append(
                MountInfo(
                    path=str(resolved),
                    total_bytes=int(du.total),
                    free_bytes=int(du.free),
                )
            )
        except OSError:
            continue
    mounts.sort(key=lambda m: m.free_bytes, reverse=True)
    return mounts


def detect_hardware(extra_paths: list[Path] | None = None) -> HardwareProfile:
    """Auto-detect local OS, RAM, GPU(s), and available storage."""
    sys_name = platform.system().lower()
    arch = platform.machine().lower()
    cores = os.cpu_count() or 1
    ram_bytes = 0
    gpus: list[GPUDevice] = []

    if sys_name == "darwin":
        mem_out = _run_cmd(["sysctl", "-n", "hw.memsize"])
        brand_out = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if arch in ("arm64", "aarch64"):
            ram_bytes, gpus = parse_macos_sysctl(mem_out, brand_out)
        else:
            m = re.search(r"(\d+)", mem_out or "")
            ram_bytes = int(m.group(1)) if m else 0
    else:
        ram_bytes = _detect_linux_ram()
        if shutil.which("nvidia-smi"):
            nv_out = _run_cmd(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ]
            )
            gpus.extend(parse_nvidia_smi_csv(nv_out))
        amd_intel = _detect_linux_sysfs_gpus()
        if not amd_intel and shutil.which("rocm-smi"):
            rocm_out = _run_cmd(["rocm-smi", "--showmeminfo", "vram"])
            amd_intel = parse_rocm_smi_mem(rocm_out)
        gpus.extend(amd_intel)

    mounts = detect_mounts(extra_paths=extra_paths)
    return HardwareProfile(
        os_name=sys_name,
        arch=arch,
        cpu_cores=cores,
        ram_bytes=ram_bytes,
        gpus=gpus,
        mounts=mounts,
    )


def derive_fit_thresholds(
    hw: HardwareProfile,
    future_hardware_gb: int | None = None,
) -> FitThresholds:
    """Derive clean-GPU, hybrid-offload, and future/cold-storage byte thresholds.

    Leaves ~25-33% headroom for KV cache, activations, and OS overhead so models
    flagged as clean-GPU actually load and run comfortably.
    """
    if hw.is_apple_silicon:
        # Unified memory: usable GPU pool already at ~75% of RAM; reserve ~15% more for KV cache
        usable = hw.max_gpu_vram_bytes
        clean = max(4 * GB, int(usable * 0.85))
        hybrid = max(clean, int(hw.ram_bytes * 0.90))
        rationale = (
            f"Apple Silicon unified memory ({hw.ram_gb:.0f} GB RAM -> "
            f"~{clean / GB:.0f} GB clean GPU fit, ~{hybrid / GB:.0f} GB max resident)"
        )
    elif hw.gpus:
        total_vram = hw.total_gpu_vram_bytes
        clean = max(4 * GB, int(total_vram * 0.70))
        # Hybrid CPU+GPU offload: VRAM + ~50% of system RAM (capped sensibly)
        hybrid = max(clean + 8 * GB, int(total_vram * 0.85 + hw.ram_bytes * 0.50))
        gpu_summary = ", ".join(f"{g.name} ({g.vram_gb:.0f} GB)" for g in hw.gpus)
        rationale = (
            f"Discrete GPU(s) [{gpu_summary}] + {hw.ram_gb:.0f} GB RAM -> "
            f"~{clean / GB:.0f} GB clean GPU, ~{hybrid / GB:.0f} GB hybrid offload"
        )
    else:
        # CPU-only machine: fit comfortably within 60% of RAM
        clean = max(4 * GB, int(hw.ram_bytes * 0.55)) if hw.ram_bytes else 8 * GB
        hybrid = max(clean, int(hw.ram_bytes * 0.80)) if hw.ram_bytes else 16 * GB
        rationale = (
            f"CPU-only ({hw.ram_gb:.0f} GB RAM) -> "
            f"~{clean / GB:.0f} GB comfortable RAM fit, ~{hybrid / GB:.0f} GB max RAM fit"
        )

    if future_hardware_gb is not None and future_hardware_gb > 0:
        future_cold = int(future_hardware_gb * GB)
    else:
        future_cold = max(hybrid * 2, 160 * GB)

    return FitThresholds(
        clean_gpu_bytes=clean,
        hybrid_offload_bytes=hybrid,
        future_cold_bytes=future_cold,
        rationale=rationale,
    )

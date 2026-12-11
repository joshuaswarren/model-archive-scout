"""Tests for hardware detection parsers and fit-threshold derivation."""

from model_archive_scout.hardware import (
    GB,
    GPUDevice,
    HardwareProfile,
    derive_fit_thresholds,
    parse_macos_sysctl,
    parse_nvidia_smi_csv,
    parse_proc_meminfo,
    parse_rocm_smi_mem,
)


def test_parse_proc_meminfo():
    sample = "MemTotal:       65798144 kB\nMemFree:        12345678 kB\n"
    assert parse_proc_meminfo(sample) == 65798144 * 1024
    assert parse_proc_meminfo("nothing here") == 0


def test_parse_nvidia_smi_csv_multi_gpu():
    sample = "NVIDIA GeForce RTX 4090, 24564\nNVIDIA RTX A6000, 49140\n"
    gpus = parse_nvidia_smi_csv(sample)
    assert len(gpus) == 2
    assert gpus[0].vendor == "nvidia"
    assert gpus[0].name == "NVIDIA GeForce RTX 4090"
    assert gpus[0].vram_bytes == 24564 * 1024 * 1024
    assert gpus[1].vram_bytes == 49140 * 1024 * 1024


def test_parse_rocm_smi_mem():
    sample = (
        "GPU[0]          : VRAM Total Memory (B): 17163091968\n"
        "GPU[1]          : VRAM Total Memory (B): 25753026560\n"
    )
    gpus = parse_rocm_smi_mem(sample)
    assert len(gpus) == 2
    assert gpus[0].vendor == "amd"
    assert gpus[0].vram_bytes == 17163091968
    assert gpus[1].vram_bytes == 25753026560


def test_parse_macos_sysctl_apple_silicon():
    mem, gpus = parse_macos_sysctl("137438953472\n", "Apple M4 Max")
    assert mem == 137438953472
    assert len(gpus) == 1
    assert gpus[0].vendor == "apple"
    assert gpus[0].unified is True
    assert gpus[0].name == "Apple M4 Max"
    assert gpus[0].vram_bytes == int(137438953472 * 0.75)


def test_derive_fit_thresholds_apple_silicon():
    mem, gpus = parse_macos_sysctl(str(128 * 1024**3), "Apple M4 Max")
    hw = HardwareProfile(os_name="darwin", arch="arm64", cpu_cores=16, ram_bytes=mem, gpus=gpus)
    fit = derive_fit_thresholds(hw)
    assert 80 * GB < fit.clean_gpu_bytes < 100 * GB
    assert fit.hybrid_offload_bytes > fit.clean_gpu_bytes
    assert fit.future_cold_bytes >= fit.hybrid_offload_bytes * 2


def test_derive_fit_thresholds_discrete_24gb_gpu():
    hw = HardwareProfile(
        os_name="linux",
        arch="x86_64",
        cpu_cores=16,
        ram_bytes=64 * GB,
        gpus=[GPUDevice(vendor="nvidia", name="RTX 4090", vram_bytes=24 * GB)],
    )
    fit = derive_fit_thresholds(hw)
    assert int(16 * GB) <= fit.clean_gpu_bytes <= int(18 * GB)
    assert fit.hybrid_offload_bytes > 45 * GB
    assert "RTX 4090" in fit.rationale


def test_derive_fit_thresholds_cpu_only():
    hw = HardwareProfile(os_name="linux", arch="x86_64", cpu_cores=8, ram_bytes=32 * GB, gpus=[])
    fit = derive_fit_thresholds(hw, future_hardware_gb=250)
    assert 16 * GB <= fit.clean_gpu_bytes <= 19 * GB
    assert fit.future_cold_bytes == 250 * GB

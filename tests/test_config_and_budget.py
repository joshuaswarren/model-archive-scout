"""Tests for configuration, first-run init interview, and budget/disk guards."""

import json

from model_archive_scout.config import (
    check_budget_and_disk,
    load_config,
    run_init,
)
from model_archive_scout.hardware import GB, GPUDevice, HardwareProfile, MountInfo


def _sample_hw(root_path: str) -> HardwareProfile:
    return HardwareProfile(
        os_name="linux",
        arch="x86_64",
        cpu_cores=16,
        ram_bytes=64 * GB,
        gpus=[GPUDevice(vendor="nvidia", name="RTX 4090", vram_bytes=24 * GB)],
        mounts=[MountInfo(path=root_path, total_bytes=2000 * GB, free_bytes=1200 * GB)],
    )


def test_non_interactive_init_creates_config_and_manifests(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_super_secret_should_never_be_saved")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_super_secret_should_never_be_saved")
    cfg_path = tmp_path / "config.json"
    archive_dir = tmp_path / "archive"

    cfg, saved, hf_man, gh_man = run_init(
        config_path=cfg_path,
        non_interactive=True,
        archive_root=str(archive_dir),
        budget_gb=800,
        reserve_gb=40,
        categories=["coding", "datasets", "github-runtimes"],
        purposes=["offline-resilience", "sovereignty-anti-takedown"],
        exclude_hints=["anime", "waifu"],
        hw=_sample_hw(str(tmp_path)),
    )

    assert saved == cfg_path
    assert cfg.capacity_limit_bytes == 800 * GB
    assert cfg.disk_reserve_bytes == 40 * GB
    assert hf_man.is_file()
    assert gh_man.is_file()

    # Tokens must NEVER appear in saved config or manifests
    raw_cfg = cfg_path.read_text(encoding="utf-8")
    assert "hf_super_secret" not in raw_cfg
    assert "ghp_super_secret" not in raw_cfg

    reloaded = load_config(cfg_path)
    assert reloaded is not None
    assert reloaded.archive_root == str(archive_dir)
    assert reloaded.exclude_hints == ["anime", "waifu"]


def test_interactive_init_interview(tmp_path):
    cfg_path = tmp_path / "config.json"
    archive_dir = tmp_path / "my-archive"
    answers = iter(
        [
            str(archive_dir),  # storage directory
            "500",  # budget GB
            "25",  # reserve GB
            "180",  # future hardware GB
            "1,2,8",  # coding, chat-reasoning, github-runtimes
            "offline-resilience,local-coding-agents",
            "anime,roleplay",
        ]
    )
    printed: list[str] = []
    cfg, _, _, _ = run_init(
        config_path=cfg_path,
        non_interactive=False,
        input_fn=lambda _prompt: next(answers),
        print_fn=printed.append,
        hw=_sample_hw(str(tmp_path)),
    )

    assert cfg.archive_root == str(archive_dir)
    assert cfg.capacity_limit_bytes == 500 * GB
    assert cfg.disk_reserve_bytes == 25 * GB
    assert cfg.fit_thresholds["future_cold_bytes"] == 180 * GB
    assert cfg.categories == ["coding", "chat-reasoning", "github-runtimes"]
    assert cfg.purposes == ["offline-resilience", "local-coding-agents"]
    assert cfg.exclude_hints == ["anime", "roleplay"]
    assert any("Hardware Inventory Detected" in line for line in printed)


def test_budget_guard_rejects_capacity_overflow(tmp_path):
    ok, msg, _ = check_budget_and_disk(
        tmp_path,
        capacity_limit_bytes=100 * GB,
        existing_payload_bytes=80 * GB,
        incoming_bytes=30 * GB,
        disk_reserve_bytes=10 * GB,
        free_bytes_override=500 * GB,
    )
    assert not ok
    assert "budget exceeded" in msg


def test_budget_guard_rejects_low_filesystem_free_space(tmp_path):
    ok, msg, stats = check_budget_and_disk(
        tmp_path,
        capacity_limit_bytes=1000 * GB,
        existing_payload_bytes=100 * GB,
        incoming_bytes=80 * GB,
        disk_reserve_bytes=50 * GB,
        free_bytes_override=100 * GB,  # needs 80 + 50 = 130 GB
    )
    assert not ok
    assert "insufficient disk free space" in msg
    assert stats["required_free_bytes"] == 130 * GB


def test_budget_guard_allows_within_budget_and_disk(tmp_path):
    ok, msg, _ = check_budget_and_disk(
        tmp_path,
        capacity_limit_bytes=500 * GB,
        existing_payload_bytes=100 * GB,
        incoming_bytes=50 * GB,
        disk_reserve_bytes=30 * GB,
        free_bytes_override=200 * GB,
    )
    assert ok
    assert msg == "ok"

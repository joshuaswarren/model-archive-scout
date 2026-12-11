"""Tests for manifest pinning, verified pulling, canonical merge, GitHub mirror, and scheduling."""

import json
import subprocess
from pathlib import Path

import pytest

from model_archive_scout.archive import (
    build_github_pin_manifest,
    build_hf_pin_manifest,
    pull_github_manifest,
    pull_hf_manifest,
    snapshot_path,
    verify_hf_archive,
)
from model_archive_scout.hardware import GB
from model_archive_scout.schedule import (
    render_cron,
    render_launchd_plist,
    render_systemd_units,
)


def test_build_hf_pin_manifest_skips_unresolved_and_pins_gguf(tmp_path):
    rows = [
        {
            "id": "org/good-GGUF",
            "kind": "model",
            "sha": "deadbeef1234",
            "tier": "grab-now-high-risk",
            "unresolved": False,
            "total": 40 * GB,
            "per_quant": {"Q4_K_M": 15 * GB, "Q8_0": 25 * GB},
            "quant_is_dir": {"Q4_K_M": False, "Q8_0": False},
            "candidates": [("model-Q4_K_M.gguf", 15 * GB), ("README.md", 1000)],
            "license": "apache-2.0",
            "risk": {"level": "HIGH"},
        },
        {
            "id": "org/truncated-dataset",
            "kind": "dataset",
            "sha": "cafebabe",
            "tier": "grab-now-high-risk",
            "unresolved": True,
            "total": 5 * GB,
            "risk": {"level": "HIGH"},
        },
    ]
    manifest, skipped = build_hf_pin_manifest(
        rows,
        tiers={"grab-now-high-risk"},
        archive_root=tmp_path / "hf",
        capacity_limit_bytes=500 * GB,
    )
    assert skipped == 1
    assert len(manifest["models"]) == 1
    entry = manifest["models"][0]
    assert entry["repo"] == "org/good-GGUF"
    assert entry["revision"] == "deadbeef1234"
    assert entry["expected_bytes"] == 15 * GB + 1000
    assert "model-Q4_K_M.gguf" in entry["allow_patterns"]


def test_pull_hf_manifest_writes_receipt_merges_and_verifies(tmp_path):
    hf_root = tmp_path / "hf"
    canonical = tmp_path / "manifests" / "manifest-hf.json"
    pending = tmp_path / "pending.json"
    payload_bytes = b"verified model weights bytes"

    pending.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "archive_root": str(hf_root),
                "capacity_limit_bytes": 100 * GB,
                "models": [
                    {
                        "repo": "org/tiny-model",
                        "revision": "1111aaaa",
                        "expected_bytes": len(payload_bytes),
                        "license": "mit",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    attempts = {"n": 0}

    def flaky_downloader(repo, rev, dest, **kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("transient CDN 503")
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "weights.gguf").write_bytes(payload_bytes)

    res = pull_hf_manifest(
        pending,
        canonical_manifest=canonical,
        disk_reserve_bytes=0,
        max_attempts=3,
        downloader=flaky_downloader,
        sleep_fn=lambda _: None,
    )
    assert res["verified"] == 1
    assert res["failed"] == 0
    assert attempts["n"] == 2
    assert canonical.is_file()

    canon_data = json.loads(canonical.read_text(encoding="utf-8"))
    assert len(canon_data["models"]) == 1
    assert canon_data["expected_total_bytes"] == len(payload_bytes)

    # Offline verification passes
    ver = verify_hf_archive(hf_root)
    assert ver["checked"] == 1
    assert ver["ok"] == 1
    assert ver["failed"] == 0

    # Tamper with file and verify catches corruption
    dest = snapshot_path(hf_root, "org/tiny-model", "1111aaaa")
    (dest / "weights.gguf").write_bytes(b"CORRUPTED model weights byte")
    ver_bad = verify_hf_archive(hf_root)
    assert ver_bad["failed"] == 1


def test_pull_hf_manifest_refuses_when_budget_exceeded(tmp_path):
    pending = tmp_path / "pending.json"
    pending.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "archive_root": str(tmp_path / "hf"),
                "capacity_limit_bytes": 1000,
                "models": [
                    {"repo": "org/big", "revision": "aaa", "expected_bytes": 5000}
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match="budget exceeded"):
        pull_hf_manifest(pending, disk_reserve_bytes=0)


def test_pull_github_manifest_mirrors_and_updates_canonical(tmp_path):
    # Create a real local git repository to mirror without network
    upstream = tmp_path / "upstream-repo"
    upstream.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=upstream, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=upstream, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=upstream, check=True)
    (upstream / "README.md").write_text("hello runtime\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=upstream, check=True)
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", "commit", "--no-verify", "-m", "init"],
        cwd=upstream,
        check=True,
        capture_output=True,
    )

    gh_root = tmp_path / "gh-archive"
    canonical = tmp_path / "manifests" / "manifest-github.json"
    pending = tmp_path / "pending-gh.json"
    doc = build_github_pin_manifest(
        [{"repo": "local/runtime", "category": "inference-runtime", "role": "test", "tier": "no-regret"}],
        archive_root=gh_root,
    )
    pending.write_text(json.dumps(doc), encoding="utf-8")

    def local_mirror(repo: str, dest: Path):
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--mirror", str(upstream), str(dest)], check=True, capture_output=True)
        sha = subprocess.run(["git", "--git-dir", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        return {"action": "cloned", "head_sha": sha, "branches": 1, "tags": 0, "git_bytes": 4096}

    res = pull_github_manifest(pending, canonical_manifest=canonical, skip_releases=True, mirror_fn=local_mirror)
    assert res["mirrored"] == 1
    assert res["failed"] == 0
    assert (gh_root / "receipts" / "local--runtime.json").is_file()
    assert (gh_root / "mirror-state.json").is_file()
    canon_data = json.loads(canonical.read_text(encoding="utf-8"))
    assert len(canon_data["repos"]) == 1
    assert canon_data["repos"][0]["head_sha"]


def test_schedule_generators_cron_systemd_launchd():
    cron = render_cron(cadence="weekly")
    assert "0 9 * * 1" in cron
    assert "model-archive-scout scan" in cron

    svc, tmr = render_systemd_units(cadence="daily")
    assert "Type=oneshot" in svc
    assert "OnCalendar=daily" in tmr

    plist = render_launchd_plist(cadence="weekly")
    assert "<key>Weekday</key>" in plist
    assert "com.model-archive-scout.scan" in plist

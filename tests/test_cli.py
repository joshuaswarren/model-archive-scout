"""End-to-end CLI tests (offline, zero network calls)."""

import json

from model_archive_scout.cli import main


def test_cli_init_status_schedule_pin_verify(tmp_path, capsys):
    cfg = tmp_path / "config.json"
    archive_root = tmp_path / "archive"

    rc = main(
        [
            "--config",
            str(cfg),
            "init",
            "--non-interactive",
            "--archive-root",
            str(archive_root),
            "--budget-gb",
            "300",
            "--reserve-gb",
            "20",
            "--json",
        ]
    )
    assert rc == 0
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["config"]["capacity_limit_bytes"] == 300_000_000_000

    rc = main(["--config", str(cfg), "status", "--json"])
    assert rc == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["configured"] is True
    assert status_out["archive"]["hf_repos_archived"] == 0

    # Schedule generation
    for target in ("cron", "systemd", "launchd"):
        rc = main(["--config", str(cfg), "schedule", "--target", target, "--cadence", "weekly"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "model-archive-scout" in out

    # Pin from a synthetic JSON scan file
    scan_json = tmp_path / "scan.json"
    scan_json.write_text(
        json.dumps(
            {
                "hf": {
                    "rows": [
                        {
                            "id": "org/model-a",
                            "kind": "model",
                            "sha": "abcd1234",
                            "tier": "grab-now-high-risk",
                            "unresolved": False,
                            "total": 10_000,
                            "effective_bytes": 10_000,
                            "license": "mit",
                            "risk": {"level": "HIGH"},
                        }
                    ]
                },
                "github": {
                    "rows": [
                        {
                            "repo": "ggml-org/llama.cpp",
                            "category": "inference-runtime",
                            "role": "GGUF engine",
                            "tier": "no-regret",
                            "risk": {"level": "MEDIUM"},
                        }
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    hf_pin = tmp_path / "pending-hf.json"
    gh_pin = tmp_path / "pending-gh.json"
    assert main(["--config", str(cfg), "pin", "--from-scan", str(scan_json), "--kind", "hf", "--out", str(hf_pin)]) == 0
    assert main(["--config", str(cfg), "pin", "--from-scan", str(scan_json), "--kind", "github", "--out", str(gh_pin)]) == 0
    capsys.readouterr()

    assert len(json.loads(hf_pin.read_text())["models"]) == 1
    assert len(json.loads(gh_pin.read_text())["repos"]) == 1

    # Verify empty archive returns 0
    assert main(["--config", str(cfg), "verify"]) == 0
    ver_out = json.loads(capsys.readouterr().out)
    assert ver_out["checked"] == 0
    assert ver_out["failed"] == 0

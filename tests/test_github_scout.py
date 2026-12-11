"""Tests for GitHub AI stack scouting and mirror manifest cross-referencing."""

import json
import urllib.error

from model_archive_scout.github_scout import TrackedRepo, scan_github_stack


def test_github_scout_filters_already_mirrored_and_scores_risk(tmp_path):
    manifest = tmp_path / "manifest-github.json"
    manifest.write_text(
        json.dumps({"repos": [{"repo": "ggml-org/llama.cpp"}]}),
        encoding="utf-8",
    )

    tracked = [
        TrackedRepo(repo="ggml-org/llama.cpp", category="inference-runtime", role="GGUF engine"),
        TrackedRepo(repo="elder-plinius/OBLITERATUS", category="abliteration-redteam", role="Abliteration toolkit"),
        TrackedRepo(repo="ml-explore/mlx-lm", category="inference-runtime", role="Apple Silicon LLM loader"),
    ]

    def fake_fetch(repo: str):
        return {
            "repo": repo,
            "stars": 5000,
            "size_kb": 12000,
            "default_branch": "main",
            "pushed_at": "2026-12-10",
            "archived": False,
            "license": "MIT",
            "description": f"desc for {repo}",
            "topics": ["llm"],
            "html_url": f"https://github.com/{repo}",
        }

    res = scan_github_stack(manifest_path=manifest, tracked=tracked, fetch_fn=fake_fetch)
    assert res["already_mirrored"] == 1
    assert res["candidates"] == 2
    repos = [r["repo"] for r in res["rows"]]
    assert "ggml-org/llama.cpp" not in repos
    assert repos[0] == "elder-plinius/OBLITERATUS"
    assert res["rows"][0]["risk"]["level"] == "HIGH"
    assert res["rows"][0]["tier"] == "grab-now-high-risk"


def test_github_scout_handles_rate_limit_gracefully():
    tracked = [
        TrackedRepo(repo="ggml-org/llama.cpp", category="inference-runtime", role="GGUF engine"),
        TrackedRepo(repo="vllm-project/vllm", category="inference-runtime", role="CUDA engine"),
    ]
    calls = {"n": 0}

    def rate_limited_fetch(repo: str):
        calls["n"] += 1
        raise urllib.error.HTTPError(f"https://api.github.com/repos/{repo}", 403, "rate limit", {}, None)

    res = scan_github_stack(tracked=tracked, fetch_fn=rate_limited_fetch)
    # Stops hitting API after first 403 and still returns both tracked repos with static metadata
    assert calls["n"] == 1
    assert len(res["rows"]) == 2
    assert len(res["errors"]) == 1

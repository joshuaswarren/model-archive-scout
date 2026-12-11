"""Regression tests for Hugging Face scouting, pagination, quant picking,
aux-module filtering, adapter detection, gate probing, and ranking."""

import io
import json
import urllib.error

from model_archive_scout.cli import format_scan_markdown
from model_archive_scout.hardware import GB, FitThresholds
from model_archive_scout.hf_scout import (
    api_tree,
    archive_headroom,
    bucket_candidate,
    classify_fit,
    is_adapter_only,
    is_aux_gguf,
    load_owned_repos,
    match_bytes,
    pick_quant,
    pre_rank_candidates,
    probe_gate_access,
    resolve_repo,
)


class _FakeResponse:
    def __init__(self, payload, headers=None, status=200):
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))
        self.headers = headers or {}
        self.status = status

    def read(self, *args):
        return self._buf.read(*args)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_api_tree_follows_link_rel_next_cursor():
    calls = []

    def fake_opener(req, timeout=60):
        calls.append(req.full_url)
        if len(calls) == 1:
            return _FakeResponse(
                [{"type": "file", "path": "a.bin", "size": 1000}],
                headers={"Link": '<https://huggingface.co/api/datasets/org/big/tree/main?cursor=p2>; rel="next"'},
            )
        return _FakeResponse([{"type": "file", "path": "b.bin", "size": 2000}])

    entries, truncated = api_tree("datasets/org/big/tree/main", opener=fake_opener)
    assert len(entries) == 2
    assert truncated is False
    assert len(calls) == 2


def test_api_tree_flags_truncated_when_max_pages_exhausted():
    def fake_opener(req, timeout=60):
        return _FakeResponse(
            [{"type": "file", "path": "chunk.parquet", "size": 1000}],
            headers={"Link": '<https://huggingface.co/api/datasets/org/huge/tree/main?cursor=more>; rel="next"'},
        )

    entries, truncated = api_tree("datasets/org/huge/tree/main", max_pages=2, opener=fake_opener)
    assert len(entries) == 2
    assert truncated is True


def test_aux_token_in_repo_name_is_not_aux_module():
    rid = "example-org/Model-9B-MTP-GGUF"
    assert not is_aux_gguf("Model-9B-MTP-Q4_K_M.gguf", rid)
    assert is_aux_gguf("mmproj-F32.gguf", rid)
    assert is_aux_gguf("Model-27B-mmproj-Q8_0.gguf", "example-org/Model-27B-gguf")
    assert is_aux_gguf("model-MTP-Q4K-Q8_0-F32.gguf", "example-org/model-v4-gguf")
    assert not is_aux_gguf("model-Q4_K_M.gguf", "example-org/plain-GGUF")


def test_dflash_drafter_never_wins_shortest_basename_tiebreak():
    rid = "example-org/Model-30B-GGUF"
    assert is_aux_gguf("dflash-Model-30B-Q4_K_M.gguf", rid)
    assert not is_aux_gguf("Model-30B-DFlash2-Q4_K_M.gguf", "example-org/Model-30B-DFlash2-GGUF")

    meta = {
        "rid": rid,
        "total": 39_440_000_000,
        "per_quant": {"Q4_K_M": 16_760_000_000, "Q4_K_XL": 19_650_000_000},
        "quant_is_dir": {"Q4_K_M": False, "Q4_K_XL": False},
        "candidates": [
            ("Model-30B-KQuant-17GB-Q4_K_M.gguf", 16_760_000_000),
            ("dflash-Model-30B-Q4_K_M.gguf", 1_630_000_000),
            ("mmproj-Model-30B-F16.gguf", 1_400_000_000),
        ],
    }
    name, size, pats = pick_quant(meta)
    assert name == "Q4_K_M"
    assert "Model-30B-KQuant-17GB-Q4_K_M.gguf" in pats
    assert "dflash-Model-30B-Q4_K_M.gguf" not in pats
    assert size > 16 * GB


def test_q4_quant_preference_ladder_covers_all_spellings():
    for expected_q, others in [
        ("Q4_K", {"Q2_K": 10 * GB, "Q3_K": 13 * GB, "Q4_K": 17 * GB, "Q8_0": 29 * GB}),
        ("Q4_K_P", {"IQ2_M": 10 * GB, "Q2_K_P": 11 * GB, "Q4_K_P": 18 * GB}),
        ("Q4_K_L", {"Q2_K": 10 * GB, "Q4_K_L": 18 * GB}),
        ("Q4_K_XL", {"Q3_K_XL": 12 * GB, "Q4_K_XL": 16 * GB}),
        ("IQ4_XS", {"IQ2_XXS": 8 * GB, "IQ3_S": 11 * GB, "IQ4_XS": 13 * GB}),
        ("Q4_K_M", {"Q4_K": 16 * GB, "Q4_K_M": 17 * GB}),
    ]:
        meta = {
            "rid": "org/test-GGUF",
            "total": sum(others.values()),
            "per_quant": dict(others),
            "quant_is_dir": {q: False for q in others},
            "candidates": [(f"model-{q}.gguf", b) for q, b in others.items()],
        }
        picked, _, _ = pick_quant(meta)
        assert picked == expected_q


def test_match_bytes_is_full_path_only():
    candidates = [
        ("model-Q4_K_M.gguf", 10_000),
        ("README.md", 500),
        ("nested/README.md", 9_999),
    ]
    assert match_bytes(candidates, ["model-Q4_K_M.gguf", "README.md"]) == 10_500


def test_root_quant_keeps_all_shards_and_excludes_siblings():
    meta = {
        "rid": "org/sharded-GGUF",
        "total": 20 * GB,
        "per_quant": {"Q4_K_M": 20 * GB},
        "quant_is_dir": {"Q4_K_M": False},
        "candidates": [
            ("model-Q4_K_M-00001-of-00002.gguf", 6 * GB),
            ("model-Q4_K_M-00002-of-00002.gguf", 6 * GB),
            ("model-LOW-Q4_K_M.gguf", 8 * GB),
        ],
    }
    name, size, pats = pick_quant(meta)
    assert name == "Q4_K_M"
    assert size == 12 * GB
    assert "model-Q4_K_M-00001-of-00002.gguf" in pats
    assert "model-Q4_K_M-00002-of-00002.gguf" in pats
    assert "model-LOW-Q4_K_M.gguf" not in pats


def test_adapter_only_detection():
    assert is_adapter_only(["adapter_config.json", "adapter_model.safetensors", "README.md"])
    assert not is_adapter_only(["config.json", "model-00001-of-00004.safetensors"])
    assert not is_adapter_only(["adapter_config.json", "adapter_model.safetensors", "model.safetensors"])


def test_resolve_repo_marks_adapter_and_truncated_tree():
    meta = resolve_repo(
        "org/lora-only",
        "model",
        api_fn=lambda path: {"sha": "abc123", "tags": ["license:apache-2.0"], "gated": False},
        tree_fn=lambda path, params: (
            [
                {"type": "file", "path": "adapter_config.json", "size": 500},
                {"type": "file", "path": "adapter_model.safetensors", "lfs": {"size": 800_000_000}},
            ],
            False,
        ),
    )
    assert meta["adapter_only"] is True
    assert meta["unresolved"] is False
    fit, detail, _ = classify_fit("model", meta)
    assert fit == "adapter-only"
    assert "adapter" in detail.lower()


def test_probe_gate_access_retries_429_and_never_reports_gated():
    attempts = {"n": 0}
    sleeps = []

    def fake_opener(req, timeout=20):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "1"}, None)
        return _FakeResponse({}, status=206)

    res = probe_gate_access(
        "org/gated-model",
        "model",
        "model.safetensors",
        max_retries=3,
        opener=fake_opener,
        sleep_fn=sleeps.append,
    )
    assert res["status"] == "accessible"
    assert res["http_code"] == 206
    assert len(sleeps) == 2

    # Exhausted 429s report rate_limited, NEVER gated
    def always_429(req, timeout=20):
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)

    res_rl = probe_gate_access(
        "org/throttled", "model", "model.safetensors", max_retries=1, opener=always_429, sleep_fn=lambda _: None
    )
    assert res_rl["status"] == "rate_limited"

    # 403 -> gated; 404 -> deleted
    def err_403(req, timeout=20):
        raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)

    def err_404(req, timeout=20):
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    assert probe_gate_access("org/g", "model", "w.bin", opener=err_403)["status"] == "gated"
    assert probe_gate_access("org/d", "model", "w.bin", opener=err_404)["status"] == "deleted"


def test_pre_rank_puts_attention_and_risk_above_raw_recency():
    candidates = [
        ("user/zero-like-recent", {"pre_risk_score": 0, "notable": False, "likes": 0, "trend": 0, "is_recent": True}),
        ("qwen/trending-big", {"pre_risk_score": 3, "notable": True, "likes": 500, "trend": 50, "is_recent": False}),
        ("anon/distill-dump", {"pre_risk_score": 4, "notable": False, "likes": 12, "trend": 20, "is_recent": True}),
    ]
    ranked = [rid for rid, _ in pre_rank_candidates(candidates)]
    assert ranked[0] == "anon/distill-dump"
    assert ranked[1] == "qwen/trending-big"
    assert ranked[2] == "user/zero-like-recent"


def test_never_truncates_long_repo_ids_in_markdown():
    long_id = "SomeVeryLongOrganizationName/Qwen4-35B-A3B-Uncensored-Distill-Abliterated-V2-GGUF"
    assert len(long_id) > 65
    hf_res = {
        "scanned_at": "2026-12-11T00:00:00Z",
        "window_since": "2026-12-08",
        "discovered": 1,
        "resolved": 1,
        "cap": 40,
        "truncated": False,
        "errors": [],
        "headroom_bytes": 500 * GB,
        "rows": [
            {
                "id": long_id,
                "tier": "grab-now-high-risk",
                "fit": "clean-gpu",
                "lic_tier": "permissive",
                "likes": 120,
                "detail": "GGUF Q4_K_M=18.2 GB",
                "is_recent": True,
                "risk": {"level": "HIGH", "score": 6, "reasons": ["uncensored/abliterated weights"]},
            }
        ],
    }
    md = format_scan_markdown(hf_res, None)
    assert long_id in md


def test_multi_tier_manifests_and_headroom_max_not_sum(tmp_path):
    warm = tmp_path / "warm.json"
    cold = tmp_path / "cold.json"
    warm.write_text(json.dumps({"capacity_limit_bytes": 10_000, "expected_total_bytes": 7_900, "models": [{"repo": "a/b"}]}))
    cold.write_text(json.dumps({"capacity_limit_bytes": 5_500, "expected_total_bytes": 4_700, "models": [{"repo": "c/d"}]}))

    owned, errs = load_owned_repos([warm, cold])
    assert owned == {"a/b", "c/d"}
    assert errs == []
    assert archive_headroom([warm, cold]) == 2_100


def test_bucketing_handles_high_risk_and_headroom():
    assert bucket_candidate("clean-gpu", gated=False, unresolved=False, risk_level="HIGH", effective_bytes=10 * GB, headroom_bytes=100 * GB) == "grab-now-high-risk"
    assert bucket_candidate("clean-gpu", gated=False, unresolved=False, risk_level="LOW", effective_bytes=10 * GB, headroom_bytes=100 * GB) == "no-regret"
    assert bucket_candidate("dataset", gated=False, unresolved=False, risk_level="LOW", effective_bytes=200 * GB, headroom_bytes=100 * GB) == "watch"
    assert bucket_candidate("clean-gpu", gated=True, unresolved=False, risk_level="HIGH", effective_bytes=10 * GB, headroom_bytes=100 * GB) == "gated"
    assert bucket_candidate("clean-gpu", gated=False, unresolved=True, risk_level="HIGH", effective_bytes=10 * GB, headroom_bytes=100 * GB) == "needs-verification"

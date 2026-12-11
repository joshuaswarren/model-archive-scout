"""Tests for takedown and restriction risk scoring."""

from model_archive_scout.hardware import GB
from model_archive_scout.risk import assess_github_risk, assess_hf_risk


def test_hf_risk_high_for_distillation_and_abliterated():
    r1 = assess_hf_risk("anon/claude-opus-reasoning-distill-v2")
    assert r1.level == "HIGH"
    assert any("distillation" in reason for reason in r1.reasons)

    r2 = assess_hf_risk("OBLITERATUS/Qwen4-35B-OBLITERATED")
    assert r2.level == "HIGH"
    assert any("abliterated" in reason or "takedown" in reason for reason in r2.reasons)


def test_hf_risk_high_for_foreign_frontier_and_cyber():
    r_frontier = assess_hf_risk("deepseek-ai/DeepSeek-V4-671B", total_bytes=400 * GB, notable=True)
    assert r_frontier.level == "HIGH"
    assert any("TRACE Act" in reason for reason in r_frontier.reasons)
    assert any("frontier" in reason for reason in r_frontier.reasons)

    r_cyber = assess_hf_risk("sec-lab/pentest-exploit-dataset", kind="dataset")
    assert r_cyber.level == "HIGH"
    assert any("cyber" in reason for reason in r_cyber.reasons)


def test_hf_risk_medium_and_low():
    r_med = assess_hf_risk("unsloth/Qwen4-8B-GGUF", notable=True)
    assert r_med.level == "MEDIUM"

    r_low = assess_hf_risk("google-bert/bert-base-uncased", notable=True)
    assert r_low.level == "LOW"


def test_github_risk_scores_redteam_and_critical_runtimes():
    r_red = assess_github_risk("elder-plinius/OBLITERATUS", category="abliteration-redteam")
    assert r_red.level == "HIGH"

    r_rt = assess_github_risk("ggml-org/llama.cpp", category="inference-runtime")
    assert r_rt.level == "MEDIUM"
    assert any("critical runtime" in reason for reason in r_rt.reasons)

    r_arch = assess_github_risk("turboderp-org/exllamav2", category="inference-runtime", archived=True)
    assert r_arch.level == "HIGH"

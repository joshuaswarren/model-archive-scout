"""Takedown and restriction risk scoring for Hugging Face models/datasets and GitHub repos.

Assigns an explicit risk level (`HIGH`, `MEDIUM`, `LOW`) plus human-readable
reasons so archive operators prioritize fragile or regulation-exposed artifacts
first.

Risk factors reflect both observed Hugging Face / GitHub takedown patterns
(distillation dumps removed within hours, uncensored/abliterated weights,
security/red-team datasets and repos) and proposed U.S. AI legislation such as
the TRACE Act (H.R. 11301, Dec 2026) and SAFE AI Act draft (Dec 2026), which
focus on foreign-origin open weights, frontier compute thresholds, AI agents,
cyber/security tooling, and safeguard-removal tools.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

GB = 1_000_000_000

# Labs/orgs whose open-weight releases sit directly in the scope of proposed
# country-of-origin KYC/distribution restrictions (e.g., TRACE Act H.R. 11301)
# or recent API-only pullback policies.
COUNTRY_OF_CONCERN_ORGS = frozenset(
    {
        "qwen",
        "deepseek-ai",
        "zai-org",
        "thudm",
        "moonshotai",
        "tencent",
        "bytedance",
        "bytedance-seed",
        "internlm",
        "01-ai",
        "openbmb",
        "baai",
        "opengvlab",
        "rednote-hilab",
        "inclusionai",
        "minimaxai",
        "stepfun-ai",
        "meituan",
        "sensetime",
        "modelbest",
        "baichuan-inc",
        "skywork",
        "shanghai_ai_laboratory",
    }
)

# High-takedown publishers / uncensored / abliteration communities
HIGH_TAKEDOWN_ORGS = frozenset(
    {
        "obliteratus",
        "elder-plinius",
        "huihui-ai",
        "hauhaucs",
        "mradermacher",
        "failspy",
        "mlabonne",
        "dealignai",
        "undii",
    }
)

DISTILLATION_HINTS = (
    "distill",
    "synthetic-traces",
    "reasoning-traces",
    "cot-traces",
    "opus",
    "claude-",
    "gpt-5",
    "gpt5",
    "o3-",
    "gemini-",
    "sonnet",
)

ABLITERATED_HINTS = (
    "abliterat",
    "obliterat",
    "uncensored",
    "heretic",
    "unaligned",
    "dealign",
    "jailbreak",
    "refusal-removed",
    "dolphin",
)

CYBER_SECURITY_HINTS = (
    "cyber",
    "redteam",
    "red-team",
    "pentest",
    "exploit",
    "vuln",
    "malware",
    "reverse-engineering",
    "infosec",
    "ctf",
    "offensive",
    "security-bench",
    "secbench",
    "cve",
)

# Model family prefixes that indicate foreign-origin weights even in community
# repacks / GGUF quant repos (e.g. `unsloth/Qwen4-35B-A3B-GGUF`).
FOREIGN_MODEL_FAMILY_RE = re.compile(
    r"(?:^|[-_/])(qwen\d*|deepseek|glm-?\d|kimi|minimax|hunyuan|hy[-_]?v?\d|internlm|yi-\d|step-?\d|baichuan|seed-?oss)",
    re.I,
)

# Parameter-count hint for frontier-scale models (e.g. 70B, 120B, 235B, 405B, 671B, 1T)
PARAM_COUNT_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)\s*([bBtT])(?:[-_./]|$)")

CRITICAL_RUNTIME_REPOS = frozenset(
    {
        "ggml-org/llama.cpp",
        "ikawrakow/ik_llama.cpp",
        "ml-explore/mlx",
        "ml-explore/mlx-lm",
        "blaizzy/mlx-vlm",
        "vllm-project/vllm",
        "sgl-project/sglang",
        "ollama/ollama",
        "huggingface/transformers",
        "huggingface/huggingface_hub",
        "turboderp-org/exllamav3",
        "turboderp-org/exllamav2",
        "unslothai/unsloth",
        "axolotl-ai-cloud/axolotl",
        "comfy-org/comfyui",
    }
)


@dataclass
class RiskAssessment:
    level: str  # "HIGH", "MEDIUM", "LOW"
    score: int
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_max_params_b(text: str) -> float:
    best = 0.0
    for m in PARAM_COUNT_RE.finditer(text):
        val = float(m.group(1))
        unit = m.group(2).lower()
        if unit == "t":
            val *= 1000.0
        if val > best:
            best = val
    return best


def assess_hf_risk(
    repo_id: str,
    *,
    kind: str = "model",
    tags: list[str] | None = None,
    total_bytes: int = 0,
    gated: Any = False,
    notable: bool = False,
    likes: int = 0,
) -> RiskAssessment:
    """Score takedown & restriction exposure for a Hugging Face repo."""
    rid_l = repo_id.lower()
    owner = rid_l.split("/", 1)[0] if "/" in rid_l else rid_l
    tags_l = [str(t).lower() for t in (tags or [])]
    hay = rid_l + " " + " ".join(tags_l)

    score = 0
    reasons: list[str] = []

    if owner in HIGH_TAKEDOWN_ORGS:
        score += 4
        reasons.append("high-takedown publisher/abliteration org")

    if any(h in hay for h in ABLITERATED_HINTS):
        score += 4
        reasons.append("uncensored/abliterated weights (safeguard-removal risk)")

    if any(h in hay for h in DISTILLATION_HINTS):
        score += 4
        reasons.append("distillation/synthetic-trace dump (rapid takedown history)")

    if any(h in hay for h in CYBER_SECURITY_HINTS):
        score += 4
        reasons.append("cybersecurity/red-team capability (KYC bill target)")

    if owner in COUNTRY_OF_CONCERN_ORGS:
        score += 3
        reasons.append("foreign-origin open-weight lab (TRACE Act KYC scope)")
    elif FOREIGN_MODEL_FAMILY_RE.search(rid_l):
        score += 2
        reasons.append("foreign-origin model family repack (TRACE Act KYC scope)")

    params_b = _extract_max_params_b(repo_id)
    if params_b >= 70.0 or total_bytes >= 120 * GB:
        score += 2
        reasons.append("frontier-scale weights (compute-threshold freeze exposure)")

    if gated:
        score += 2
        reasons.append("already gated (gate may tighten from click-through to ID)")

    if not notable and likes >= 20 and owner not in COUNTRY_OF_CONCERN_ORGS:
        score += 1
        reasons.append("independent/single-maintainer repo (higher disappearance risk)")

    if kind == "dataset" and any(
        w in hay for w in ("agent", "coding", "tool", "reasoning", "security")
    ):
        score += 1
        reasons.append("high-value training/eval dataset")

    if score >= 4:
        level = "HIGH"
    elif score >= 2:
        level = "MEDIUM"
    else:
        level = "LOW"
        if not reasons:
            reasons.append("standard open release")

    return RiskAssessment(level=level, score=score, reasons=reasons)


def assess_github_risk(
    repo: str,
    *,
    category: str = "",
    description: str = "",
    topics: list[str] | None = None,
    archived: bool = False,
) -> RiskAssessment:
    """Score takedown & restriction exposure for a GitHub AI repository."""
    repo_l = repo.lower()
    owner = repo_l.split("/", 1)[0] if "/" in repo_l else repo_l
    topics_l = [str(t).lower() for t in (topics or [])]
    hay = f"{repo_l} {category.lower()} {description.lower()} {' '.join(topics_l)}"

    score = 0
    reasons: list[str] = []

    if owner in HIGH_TAKEDOWN_ORGS or any(h in hay for h in ABLITERATED_HINTS):
        score += 4
        reasons.append("abliteration/uncensored toolkit (high takedown exposure)")

    if any(h in hay for h in CYBER_SECURITY_HINTS) or "redteam" in category.lower():
        score += 4
        reasons.append("security/red-team AI tooling (TRACE Act GitHub scope)")

    if repo_l in CRITICAL_RUNTIME_REPOS or category in (
        "inference-runtime",
        "training-quant",
    ):
        score += 3
        reasons.append("critical runtime/loader required to run archived weights offline")

    if owner in COUNTRY_OF_CONCERN_ORGS or FOREIGN_MODEL_FAMILY_RE.search(hay):
        score += 2
        reasons.append("linked to foreign-origin model architectures")

    if archived:
        score += 2
        reasons.append("upstream repo already archived (no future upstream maintenance)")

    if score >= 4:
        level = "HIGH"
    elif score >= 2:
        level = "MEDIUM"
    else:
        level = "LOW"
        if not reasons:
            reasons.append("supporting AI tool")

    return RiskAssessment(level=level, score=score, reasons=reasons)

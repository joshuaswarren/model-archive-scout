"""GitHub AI stack scout: tracks inference engines, loaders, training tools,
and high-takedown open-weights tooling alongside Hugging Face model weights.

Model weights without the fast-moving open-source loaders required to run them
are dead bytes. This module tracks a curated baseline of critical AI repos plus
optional user additions, checks live GitHub metadata (default branch, stars,
push date, size, archive status), cross-references the local GitHub mirror
manifest, and scores takedown/restriction exposure.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .risk import assess_github_risk

UA_BASE = "model-archive-scout/0.1"


@dataclass(frozen=True)
class TrackedRepo:
    repo: str
    category: str
    role: str
    mirror_releases: bool = False
    release_asset_regex: str | None = None
    max_asset_mb: int = 512


# Core open-source AI runtime, training, UI, and open-weights security stack.
# All entries are public repositories; users can extend or filter via config.
DEFAULT_GITHUB_STACK: tuple[TrackedRepo, ...] = (
    TrackedRepo(
        repo="ggml-org/llama.cpp",
        category="inference-runtime",
        role="Primary GGUF CPU/CUDA/Metal/Vulkan inference engine & quantizer",
        mirror_releases=True,
        release_asset_regex=r"(macos-arm64|ubuntu-x64|ubuntu-arm64).*\.(tar\.gz|zip)$",
        max_asset_mb=512,
    ),
    TrackedRepo(
        repo="ikawrakow/ik_llama.cpp",
        category="inference-runtime",
        role="High-throughput MoE & IQ-quant llama.cpp fork for large offload",
    ),
    TrackedRepo(
        repo="ml-explore/mlx",
        category="inference-runtime",
        role="Apple Silicon MLX array framework",
    ),
    TrackedRepo(
        repo="ml-explore/mlx-lm",
        category="inference-runtime",
        role="Apple Silicon LLM loader, quantizer, and local server",
    ),
    TrackedRepo(
        repo="Blaizzy/mlx-vlm",
        category="inference-runtime",
        role="Apple Silicon vision/multimodal VLM loader",
    ),
    TrackedRepo(
        repo="vllm-project/vllm",
        category="inference-runtime",
        role="High-throughput CUDA/ROCm serving engine (FP8/NVFP4/MoE)",
    ),
    TrackedRepo(
        repo="sgl-project/sglang",
        category="inference-runtime",
        role="Structured generation & high-throughput serving engine",
    ),
    TrackedRepo(
        repo="ollama/ollama",
        category="inference-runtime",
        role="Local model runner and packaging runtime",
        mirror_releases=True,
        release_asset_regex=r"(ollama-linux-amd64\.tar\.zst|ollama-linux-arm64\.tar\.zst|ollama-darwin\.tgz|sha256sum\.txt)$",
        max_asset_mb=2048,
    ),
    TrackedRepo(
        repo="huggingface/transformers",
        category="inference-runtime",
        role="Reference model architectures and tokenizers for safetensors masters",
    ),
    TrackedRepo(
        repo="huggingface/huggingface_hub",
        category="inference-runtime",
        role="Hugging Face Hub snapshot downloader and CLI",
    ),
    TrackedRepo(
        repo="turboderp-org/exllamav3",
        category="inference-runtime",
        role="EXL3 CUDA quantization and fast inference engine",
    ),
    TrackedRepo(
        repo="Comfy-Org/ComfyUI",
        category="inference-runtime",
        role="Local image and video workflow engine",
    ),
    TrackedRepo(
        repo="unslothai/unsloth",
        category="training-quant",
        role="Local LoRA/QLoRA fine-tuning and dynamic GGUF quantization",
    ),
    TrackedRepo(
        repo="axolotl-ai-cloud/axolotl",
        category="training-quant",
        role="Post-training, SFT, and RL fine-tuning framework",
    ),
    TrackedRepo(
        repo="open-webui/open-webui",
        category="serving-ui",
        role="Offline local chat and RAG web interface",
    ),
    TrackedRepo(
        repo="BerriAI/litellm",
        category="serving-router",
        role="Local OpenAI-compatible model router and proxy",
    ),
    TrackedRepo(
        repo="elder-plinius/OBLITERATUS",
        category="abliteration-redteam",
        role="Open abliteration and refusal-research toolkit (high takedown exposure)",
    ),
)


def gh_headers() -> dict[str, str]:
    headers = {
        "User-Agent": UA_BASE,
        "Accept": "application/vnd.github+json",
    }
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok.strip()}"
    return headers


def fetch_github_repo(
    repo: str,
    *,
    opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fetch live metadata for a single GitHub repository."""
    open_fn = opener or urllib.request.urlopen
    url = f"https://api.github.com/repos/{repo}"
    req = urllib.request.Request(url, headers=gh_headers())
    with open_fn(req, timeout=20) as resp:
        data = json.load(resp)
    return {
        "repo": data.get("full_name") or repo,
        "stars": int(data.get("stargazers_count", 0) or 0),
        "size_kb": int(data.get("size", 0) or 0),
        "default_branch": data.get("default_branch") or "main",
        "pushed_at": (data.get("pushed_at") or "")[:10],
        "archived": bool(data.get("archived", False)),
        "license": (data.get("license") or {}).get("spdx_id") or "unknown",
        "description": data.get("description") or "",
        "topics": list(data.get("topics") or []),
        "html_url": data.get("html_url") or f"https://github.com/{repo}",
    }


def load_mirrored_github_repos(manifest_path: Path | None) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Load already-mirrored GitHub repos from a local manifest."""
    if not manifest_path or not Path(manifest_path).is_file():
        return {}, []
    try:
        data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        owned = {
            entry["repo"].lower(): entry
            for entry in data.get("repos", [])
            if isinstance(entry, dict) and entry.get("repo")
        }
        return owned, []
    except Exception as exc:
        return {}, [f"WARN github manifest '{manifest_path}': {exc}"]


def scan_github_stack(
    *,
    manifest_path: Path | None = None,
    tracked: list[TrackedRepo] | None = None,
    categories: list[str] | None = None,
    include_mirrored: bool = False,
    fetch_live: bool = True,
    fetch_fn: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Scout the GitHub AI runtime/tooling stack against the local mirror manifest."""
    now_dt = datetime.now(timezone.utc)
    items = list(tracked) if tracked is not None else list(DEFAULT_GITHUB_STACK)
    owned, errors = load_mirrored_github_repos(manifest_path)
    fetcher = fetch_fn or fetch_github_repo

    cat_filter = {c.lower() for c in categories} if categories else None
    rows: list[dict[str, Any]] = []

    for item in items:
        if cat_filter and item.category.lower() not in cat_filter:
            continue
        is_mirrored = item.repo.lower() in owned
        if is_mirrored and not include_mirrored:
            continue

        live: dict[str, Any] = {}
        if fetch_live:
            try:
                live = fetcher(item.repo)
            except urllib.error.HTTPError as exc:
                errors.append(f"github {item.repo}: HTTP {exc.code}")
                if exc.code == 403:
                    # Rate-limited: stop hammering GitHub API, fall back to static metadata
                    fetch_live = False
            except Exception as exc:
                errors.append(f"github {item.repo}: {exc}")

        risk = assess_github_risk(
            item.repo,
            category=item.category,
            description=live.get("description") or item.role,
            topics=live.get("topics"),
            archived=bool(live.get("archived", False)),
        )
        tier = "grab-now-high-risk" if risk.level == "HIGH" else "no-regret"

        rows.append(
            {
                **asdict(item),
                "mirrored": is_mirrored,
                "stars": live.get("stars"),
                "size_kb": live.get("size_kb"),
                "default_branch": live.get("default_branch", "main"),
                "pushed_at": live.get("pushed_at", ""),
                "archived": live.get("archived", False),
                "license": live.get("license", "unknown"),
                "description": live.get("description") or item.role,
                "html_url": live.get("html_url") or f"https://github.com/{item.repo}",
                "risk": risk.to_dict(),
                "tier": tier,
            }
        )

    rows.sort(key=lambda r: (-r["risk"]["score"], -(r.get("stars") or 0), r["repo"].lower()))
    return {
        "scanned_at": now_dt.isoformat(),
        "total_tracked": len(items),
        "already_mirrored": len(owned),
        "candidates": len(rows),
        "errors": errors,
        "rows": rows,
    }

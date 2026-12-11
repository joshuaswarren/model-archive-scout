"""User configuration, first-run interactive interview, and capacity accounting.

Configuration lives in `~/.config/model-archive-scout/config.json` (or
`$MODEL_ARCHIVE_SCOUT_CONFIG` / `--config`). Tokens (`HF_TOKEN`, `GITHUB_TOKEN`)
are NEVER written to config files or git manifests; they are read strictly from
environment variables or existing user token caches (`~/.cache/huggingface/token`).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .hardware import (
    GB,
    FitThresholds,
    HardwareProfile,
    derive_fit_thresholds,
    detect_hardware,
)

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "model-archive-scout" / "config.json"

ALL_CATEGORIES = (
    "coding",
    "chat-reasoning",
    "vision-multimodal",
    "audio-speech",
    "uncensored-abliterated",
    "distillation-research",
    "datasets",
    "github-runtimes",
)

ALL_PURPOSES = (
    "offline-resilience",
    "sovereignty-anti-takedown",
    "reproducible-research",
    "local-coding-agents",
    "air-gapped",
)


@dataclass
class ScoutConfig:
    schema_version: int = 1
    archive_root: str = ""
    capacity_limit_bytes: int = 500 * GB
    disk_reserve_bytes: int = 50 * GB
    fit_thresholds: dict[str, Any] = field(default_factory=dict)
    hardware_snapshot: dict[str, Any] = field(default_factory=dict)
    categories: list[str] = field(default_factory=lambda: list(ALL_CATEGORIES))
    purposes: list[str] = field(
        default_factory=lambda: ["offline-resilience", "sovereignty-anti-takedown"]
    )
    exclude_hints: list[str] = field(default_factory=list)
    exclude_orgs: list[str] = field(default_factory=list)
    exclude_repos: list[str] = field(default_factory=list)
    notable_orgs_extra: list[str] = field(default_factory=list)
    hf_manifests: list[str] = field(default_factory=list)
    github_manifest: str = ""
    prioritize_high_risk: bool = True
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ScoutConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


def atomic_write_json(path: Path, payload: object) -> None:
    """Write JSON atomically via same-directory temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as fh:
        json.dump(payload, fh, indent=2)
        fh.write("\n")
        tmp = Path(fh.name)
    os.replace(tmp, path)


def resolve_config_path(explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit.expanduser()
    env = os.environ.get("MODEL_ARCHIVE_SCOUT_CONFIG")
    if env:
        return Path(env).expanduser()
    return DEFAULT_CONFIG_PATH


def load_config(path: Path | None = None) -> ScoutConfig | None:
    cfg_path = resolve_config_path(path)
    if not cfg_path.is_file():
        return None
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    return ScoutConfig.from_dict(data)


def save_config(cfg: ScoutConfig, path: Path | None = None) -> Path:
    cfg_path = resolve_config_path(path)
    atomic_write_json(cfg_path, cfg.to_dict())
    return cfg_path


def init_manifests(archive_root: Path, capacity_limit_bytes: int) -> tuple[Path, Path]:
    """Ensure canonical Hugging Face and GitHub manifests exist in archive_root."""
    archive_root.mkdir(parents=True, exist_ok=True)
    manifests_dir = archive_root / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).isoformat()

    hf_manifest = manifests_dir / "manifest-hf.json"
    if not hf_manifest.exists():
        atomic_write_json(
            hf_manifest,
            {
                "schema_version": 1,
                "generated_at": now,
                "archive_root": str(archive_root / "hf"),
                "capacity_limit_bytes": capacity_limit_bytes,
                "expected_total_bytes": 0,
                "models": [],
            },
        )

    gh_manifest = manifests_dir / "manifest-github.json"
    if not gh_manifest.exists():
        atomic_write_json(
            gh_manifest,
            {
                "schema_version": 1,
                "generated_at": now,
                "archive_root": str(archive_root / "github"),
                "repos": [],
            },
        )

    return hf_manifest, gh_manifest


def check_budget_and_disk(
    archive_root: Path,
    *,
    capacity_limit_bytes: int,
    existing_payload_bytes: int,
    incoming_bytes: int,
    disk_reserve_bytes: int = 50 * GB,
    free_bytes_override: int | None = None,
) -> tuple[bool, str, dict[str, int]]:
    """Enforce BOTH the configured capacity budget and real filesystem free space.

    Returns (ok, message, stats).
    """
    projected = existing_payload_bytes + incoming_bytes
    if free_bytes_override is not None:
        free = free_bytes_override
    else:
        target = archive_root if archive_root.exists() else archive_root.parent
        target.mkdir(parents=True, exist_ok=True)
        free = int(shutil.disk_usage(target).free)

    # Require reserve margin plus ~15% transient cache/staging overhead on incoming payload
    transient_reserve = max(disk_reserve_bytes, int(incoming_bytes * 0.15))
    required_free = incoming_bytes + transient_reserve

    stats = {
        "capacity_limit_bytes": capacity_limit_bytes,
        "existing_payload_bytes": existing_payload_bytes,
        "incoming_bytes": incoming_bytes,
        "projected_payload_bytes": projected,
        "disk_free_bytes": free,
        "required_free_bytes": required_free,
        "reserve_bytes": transient_reserve,
    }

    if capacity_limit_bytes > 0 and projected > capacity_limit_bytes:
        return (
            False,
            (
                f"budget exceeded: projected {projected / GB:.2f} GB > "
                f"configured limit {capacity_limit_bytes / GB:.2f} GB"
            ),
            stats,
        )

    if required_free > free:
        return (
            False,
            (
                f"insufficient disk free space: need {incoming_bytes / GB:.2f} GB "
                f"+ {transient_reserve / GB:.2f} GB safety margin "
                f"({required_free / GB:.2f} GB total), "
                f"only {free / GB:.2f} GB free on filesystem"
            ),
            stats,
        )

    return True, "ok", stats


def _default_archive_root(hw: HardwareProfile) -> Path:
    if hw.mounts:
        best = Path(hw.mounts[0].path)
        if best == Path.home() or str(best) == "/":
            return Path.home() / "model-archive"
        # Use home if best mount isn't writable
        if os.access(best, os.W_OK):
            return best / "model-archive"
    return Path.home() / "model-archive"


def _default_budget_gb(archive_root: Path, hw: HardwareProfile) -> int:
    try:
        probe = archive_root if archive_root.exists() else archive_root.parent
        while not probe.exists() and probe != probe.parent:
            probe = probe.parent
        free_gb = int(shutil.disk_usage(probe).free / GB)
    except OSError:
        free_gb = int(hw.mounts[0].free_bytes / GB) if hw.mounts else 200
    # Default to ~70% of currently free space, leaving a healthy reserve
    suggested = max(50, int(free_gb * 0.70))
    return suggested


def _parse_csv_choice(raw: str, valid: tuple[str, ...], default: list[str]) -> list[str]:
    text = raw.strip()
    if not text:
        return list(default)
    if text.lower() == "all":
        return list(valid)
    chosen = []
    for tok in text.split(","):
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok.isdigit():
            idx = int(tok) - 1
            if 0 <= idx < len(valid) and valid[idx] not in chosen:
                chosen.append(valid[idx])
        elif tok in valid and tok not in chosen:
            chosen.append(tok)
    return chosen or list(default)


def run_init(
    *,
    config_path: Path | None = None,
    non_interactive: bool = False,
    archive_root: str | None = None,
    budget_gb: int | None = None,
    reserve_gb: int | None = None,
    clean_gpu_gb: int | None = None,
    hybrid_gb: int | None = None,
    future_hardware_gb: int | None = None,
    categories: list[str] | None = None,
    purposes: list[str] | None = None,
    exclude_hints: list[str] | None = None,
    input_fn: Callable[[str], str] = input,
    print_fn: Callable[[str], None] = print,
    hw: HardwareProfile | None = None,
) -> tuple[ScoutConfig, Path, Path, Path]:
    """Run first-run hardware inventory and configuration interview."""
    hw = hw or detect_hardware()
    fit: FitThresholds = derive_fit_thresholds(hw, future_hardware_gb=future_hardware_gb)

    default_root = Path(archive_root).expanduser() if archive_root else _default_archive_root(hw)
    default_budget = budget_gb if budget_gb is not None else _default_budget_gb(default_root, hw)
    default_reserve = reserve_gb if reserve_gb is not None else min(50, max(10, default_budget // 10))
    default_cats = categories if categories is not None else list(ALL_CATEGORIES)
    default_purposes = purposes if purposes is not None else [
        "offline-resilience",
        "sovereignty-anti-takedown",
        "local-coding-agents",
    ]
    default_excludes = list(exclude_hints or [])

    if not non_interactive:
        print_fn("\n=== Hardware Inventory Detected ===")
        print_fn(f"OS / Arch : {hw.os_name} ({hw.arch}), {hw.cpu_cores} CPU cores")
        print_fn(f"System RAM: {hw.ram_gb:.1f} GB")
        if hw.gpus:
            for g in hw.gpus:
                kind = "unified" if g.unified else "VRAM"
                print_fn(f"GPU       : {g.name} ({g.vram_gb:.1f} GB {kind})")
        else:
            print_fn("GPU       : none detected (CPU-only fit thresholds)")
        if hw.mounts:
            print_fn("Storage   :")
            for m in hw.mounts[:5]:
                print_fn(f"  - {m.path}: {m.free_gb:.1f} GB free / {m.total_gb:.1f} GB total")
        print_fn(f"Auto fit  : {fit.rationale}\n")

        ans_root = input_fn(f"1. Archive storage directory [{default_root}]: ").strip()
        chosen_root = Path(ans_root).expanduser() if ans_root else default_root

        # Recompute default budget against the chosen directory
        rec_budget = budget_gb if budget_gb is not None else _default_budget_gb(chosen_root, hw)
        ans_budget = input_fn(
            f"2. Dedicated archive disk budget in GB (hard cap) [{rec_budget}]: "
        ).strip()
        chosen_budget_gb = int(ans_budget) if ans_budget.isdigit() and int(ans_budget) > 0 else rec_budget

        ans_reserve = input_fn(
            f"   Filesystem free-space safety margin in GB [{default_reserve}]: "
        ).strip()
        chosen_reserve_gb = int(ans_reserve) if ans_reserve.isdigit() and int(ans_reserve) >= 0 else default_reserve

        rec_future = int(fit.future_cold_bytes / GB)
        ans_future = input_fn(
            f"3. Max model size for future-hardware / cold storage in GB [{rec_future}]: "
        ).strip()
        chosen_future_gb = int(ans_future) if ans_future.isdigit() and int(ans_future) > 0 else rec_future
        fit = derive_fit_thresholds(hw, future_hardware_gb=chosen_future_gb)

        print_fn("\n4. Model & repo categories to track:")
        for idx, c in enumerate(ALL_CATEGORIES, 1):
            print_fn(f"   {idx}. {c}")
        ans_cats = input_fn(
            f"   Select numbers/names comma-separated, or 'all' [all]: "
        )
        chosen_cats = _parse_csv_choice(ans_cats, ALL_CATEGORIES, default_cats)

        print_fn("\n5. What are you archiving for?")
        for idx, p in enumerate(ALL_PURPOSES, 1):
            print_fn(f"   {idx}. {p}")
        ans_purp = input_fn(
            f"   Select numbers/names comma-separated [{','.join(default_purposes)}]: "
        )
        chosen_purposes = _parse_csv_choice(ans_purp, ALL_PURPOSES, default_purposes)

        ans_excl = input_fn(
            "\n6. Optional content exclusion keywords (comma-separated, e.g. 'anime,roleplay') [none]: "
        ).strip()
        chosen_excludes = [x.strip().lower() for x in ans_excl.split(",") if x.strip()]

        has_hf = bool(os.environ.get("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").is_file())
        has_gh = bool(os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN"))
        print_fn("\n7. API tokens (read from env only, never saved to config/git):")
        print_fn(f"   HF_TOKEN     : {'detected' if has_hf else 'not set (recommended: export HF_TOKEN=hf_... to avoid 429 limits)'}")
        print_fn(f"   GITHUB_TOKEN : {'detected' if has_gh else 'not set (optional: export GITHUB_TOKEN=ghp_... for 5000 req/hr)'}")
    else:
        chosen_root = default_root
        chosen_budget_gb = default_budget
        chosen_reserve_gb = default_reserve
        chosen_cats = list(default_cats)
        chosen_purposes = list(default_purposes)
        chosen_excludes = [x.strip().lower() for x in default_excludes if x.strip()]

    if clean_gpu_gb is not None and clean_gpu_gb > 0:
        fit.clean_gpu_bytes = int(clean_gpu_gb * GB)
    if hybrid_gb is not None and hybrid_gb > 0:
        fit.hybrid_offload_bytes = int(hybrid_gb * GB)
    if future_hardware_gb is not None and future_hardware_gb > 0:
        fit.future_cold_bytes = int(future_hardware_gb * GB)

    capacity_bytes = int(chosen_budget_gb * GB)
    reserve_bytes = int(chosen_reserve_gb * GB)
    hf_manifest, gh_manifest = init_manifests(chosen_root, capacity_bytes)

    cfg = ScoutConfig(
        schema_version=1,
        archive_root=str(chosen_root),
        capacity_limit_bytes=capacity_bytes,
        disk_reserve_bytes=reserve_bytes,
        fit_thresholds=fit.to_dict(),
        hardware_snapshot=hw.to_dict(),
        categories=chosen_cats,
        purposes=chosen_purposes,
        exclude_hints=chosen_excludes,
        hf_manifests=[str(hf_manifest)],
        github_manifest=str(gh_manifest),
        prioritize_high_risk=True,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    saved_path = save_config(cfg, config_path)
    return cfg, saved_path, hf_manifest, gh_manifest

---
name: model-archive-scout
description: "Hardware-aware Hugging Face and GitHub AI archive scout. Runs a first-run hardware inventory and storage interview, scouts new/trending HF models, datasets, and critical GitHub inference/training repos, prioritizes items by takedown and restriction risk, generates commit-SHA-pinned manifests, and pulls verified SHA-256 archives within strict disk budgets."
---

# Model Archive Scout

Keep a verified, offline-capable local archive of open-weight AI models, datasets, and the GitHub inference/training repositories required to run them.

## When to use this skill

- First-time setup of a local AI model and code archive on a workstation, laptop, or NAS.
- Periodic checks ("what new models or datasets are worth archiving this week?").
- Triaging high-takedown or restriction-exposed releases (foreign-origin open weights, distillation dumps, uncensored/abliterated models, security/red-team tooling, and core runtimes).
- Pinning exact commit SHAs + GGUF quant patterns and pulling SHA-256 verified snapshots.

## Workflow

### 1. First-run hardware inventory and interview

Check if `~/.config/model-archive-scout/config.json` exists via `model-archive-scout status`. If not configured, run the interactive interview:

```bash
model-archive-scout init
```

Or pass flags directly in non-interactive / agent sessions after asking the user their storage path, budget, and priorities:

```bash
model-archive-scout init --non-interactive \
  --archive-root /path/to/model-archive \
  --budget-gb 1000 \
  --reserve-gb 50 \
  --categories coding,chat-reasoning,vision-multimodal,uncensored-abliterated,datasets,github-runtimes \
  --purposes offline-resilience,sovereignty-anti-takedown,local-coding-agents
```

`init` automatically detects OS, CPU RAM, Apple Silicon unified memory or NVIDIA/AMD/Intel GPU VRAM, and free disk space across mounts, then derives hardware-matched fit thresholds (clean GPU fit, hybrid CPU/GPU offload, and cold/future-hardware ceiling) and initializes canonical Hugging Face and GitHub manifests.

### 2. Scout Hugging Face and GitHub (read-only)

Derive the current date from the machine clock (`date -u`), then run:

```bash
model-archive-scout scan --days 3
```

Useful flags:
- `--days N`: recency window (widen `--max-resolve` proportionally when widening `--days`, e.g., `--days 7 --max-resolve 120`).
- `--probe-gated`: runs a `Range: bytes=0-0` payload probe with HTTP 429 retry/backoff to separate truly accessible repos from gated (403) or deleted (404) repos.
- `--json --out /tmp/scan.json`: saves structured output for `pin`.
- Exit code `3` indicates an incomplete scan (either a resolve error or `--max-resolve` truncated candidates). Never treat an incomplete scan as exhaustive.

### 3. Review tiered buckets before pulling

Every candidate is bucketed into one of:
- **`grab-now-high-risk`**: fits hardware and budget AND carries `HIGH` takedown/restriction risk (distillation dumps, uncensored/abliterated weights, security/red-team capabilities, foreign-origin frontier releases, or critical runtimes). Grab these first; distillation dumps can vanish within hours.
- **`no-regret`**: fits clean GPU or dataset headroom.
- **`conditional`**: fits with CPU/GPU offload or reserved for future hardware.
- **`needs-verification`**: file tree was truncated or missing LFS sizes; never trust partial byte totals until re-checked.
- **`watch`**: exceeds hardware ceiling, exceeds available disk headroom, or is an adapter-only LoRA (requires its base model).
- **`gated`**: requires accepting terms on Hugging Face before download.

### 4. Pin commit SHAs, then pull and verify

Pinning and downloading are deliberately separate steps:

```bash
# Pin high-risk + no-regret HF models and GitHub runtimes from a saved scan
model-archive-scout pin --from-scan /tmp/scan.json --kind hf --tier grab-now-high-risk,no-regret --out /tmp/pending-hf.json
model-archive-scout pin --from-scan /tmp/scan.json --kind github --out /tmp/pending-github.json

# Pull with budget guard, real df check, resume/retry, and SHA-256 receipts
model-archive-scout pull /tmp/pending-hf.json
model-archive-scout pull /tmp/pending-github.json
```

`pull` refuses any batch that would exceed `capacity_limit_bytes` OR violate real filesystem free space + safety reserve. Verified snapshots write atomic SHA-256 receipts under `checksums/` and merge into the canonical manifest at measured byte counts.

### 5. Re-verify or schedule periodic scans

```bash
# Offline SHA-256 integrity audit of archived snapshots
model-archive-scout verify

# Print or install weekly/daily periodic scan schedules (cron, systemd --user, or macOS launchd)
model-archive-scout schedule --cadence weekly
```

## Operational safeguards

- **Never truncate repo IDs.** Always pass complete `owner/repo` names from API/JSON output.
- **Mirror code alongside weights.** Modern open-weight architectures require current loaders (`llama.cpp`, `ik_llama.cpp`, `mlx`, `mlx-lm`, `mlx-vlm`, `vllm`, `sglang`, `ollama`, `transformers`, `unsloth`). Weights without loaders become unusable offline.
- **Distinguish HTTP codes.** Metadata `200` does not prove payload access on gated repos; probe payload bytes (`--probe-gated`). HTTP `429` is rate limiting, never a gated verdict; set `HF_TOKEN` and `GITHUB_TOKEN` in your environment (never in config files or git).
- **Spot-check model cards.** Popularity and download counts signal attention, not verified benchmark quality.

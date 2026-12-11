# model-archive-scout

A local CLI and AI agent skill for archiving open-weight Hugging Face models, datasets, and the GitHub code needed to run them offline.

Core commands run on Python 3.10+ with no extra packages. You can install the `hub` extra if you want faster multi-threaded downloads from Hugging Face.

## Why this exists

Model weights without the code that loads them turn into dead bytes offline. New open models rely on fast-moving GitHub repos like `llama.cpp`, `ik_llama.cpp`, `mlx`, `mlx-lm`, `mlx-vlm`, `vllm`, `sglang`, `ollama`, `transformers`, and `unsloth`.

At the same time, distillation dumps vanish from Hugging Face within hours. Labs are also tightening release rules. Proposed U.S. bills like the TRACE Act (H.R. 11301) and the SAFE AI Act draft point straight at both Hugging Face and GitHub.

This tool turns local AI archiving into five plain steps.

1. Run `init`. It checks your RAM, GPU VRAM, and free disk space. Then it walks you through a short setup to pick a storage path, disk cap, model types, and goals.
2. Run `scan`. It checks Hugging Face and GitHub against what you already own. Each item gets a risk score (`HIGH`, `MEDIUM`, `LOW`) and a hardware fit check.
3. Run `pin`. It locks real commit hashes, single-quant GGUF rules, and exact byte counts into a manifest file.
4. Run `pull`. It checks your disk cap and real free space first, retries drop-outs, writes SHA-256 receipts, mirrors GitHub repos with `git clone --mirror`, and updates your master list.
5. Run `schedule`. It prints or installs a `cron`, `systemd --user`, or macOS `launchd` timer for weekly or daily runs.

## Quick start

```bash
git clone https://github.com/joshuaswarren/model-archive-scout.git
cd model-archive-scout
pip install -e .
pip install -e ".[hub]"
```

Run the first-time hardware check and setup:

```bash
model-archive-scout init
```

Run a read-only scan of Hugging Face and GitHub:

```bash
model-archive-scout scan --days 3
```

Save a JSON scan, pin your picks, and pull them with SHA-256 checks:

```bash
model-archive-scout scan --days 3 --json --out /tmp/scan.json
model-archive-scout pin --from-scan /tmp/scan.json --kind hf --tier grab-now-high-risk,no-regret --out /tmp/pending-hf.json
model-archive-scout pin --from-scan /tmp/scan.json --kind github --out /tmp/pending-github.json
model-archive-scout pull /tmp/pending-hf.json
model-archive-scout pull /tmp/pending-github.json
```

Check your saved snapshots offline anytime:

```bash
model-archive-scout verify
```

Set up a weekly or daily scan job:

```bash
model-archive-scout schedule --cadence weekly
model-archive-scout schedule --cadence weekly --install
```

## Use as an AI agent skill

This repo ships `SKILL.md` at the root and at `skills/model-archive-scout/SKILL.md`. It works with Claude Code, Codex, Antigravity, Cursor, and omp.

Link it into your skills folder:

```bash
mkdir -p ~/.agents/skills
ln -s "$(pwd)/skills/model-archive-scout" ~/.agents/skills/model-archive-scout
```

Then ask your agent to set up your archive and list the high-risk models and GitHub tools to grab this week.

## Built-in safeguards

One page of a Hugging Face file tree stops at 1,000 files. That single call can under-count big repos by 3x to 30x. This tool follows every `Link rel="next"` page and flags cut-off trees so you never trust a half-counted size.

Extra GGUF files (`mmproj`, `mtp`, `dflash`) stay out of quant sizing unless that word is part of the model's own repo name. A small projector or draft file will not hijack your quant pick. Models named `...-MTP-GGUF` still size their real weights.

GGUF quant picks walk a full Q4 list (`Q4_K_M`, `UD-Q4_K_XL`, `Q4_K_XL`, `UD-Q4_K_M`, `Q4_K`, `Q4_K_P`, `Q4_K_L`, `Q4_K_S`, `IQ4_XS`, `IQ4_NL`, `UD-Q3_K_XL`). Repos with older or custom Q4 names will not drop down to Q2 weights by mistake.

Size math uses full-path `fnmatch`, just like `snapshot_download`. Adapter-only LoRA repos get flagged so a 1 GB adapter is never labeled as a full base model. Repo names are never cut off in reports.

With `--probe-gated`, the scout sends a `Range: bytes=0-0` check to a real weight or config file with HTTP 429 retry and wait. Rate limits are never called gated repos.

Before any pull starts, the tool checks both your configured byte cap and live free disk space minus a safety reserve.

## Tokens and security

Tokens come only from env vars (`HF_TOKEN`, `GITHUB_TOKEN`, `GH_TOKEN`) or an existing `~/.cache/huggingface/token` file. The tool never saves tokens to config files or manifests.

```bash
export HF_TOKEN="hf_..."
export GITHUB_TOKEN="ghp_..."
```

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

## License

MIT. See [LICENSE](LICENSE).

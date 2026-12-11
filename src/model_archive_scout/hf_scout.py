"""Hugging Face archive scout with hardware fit, risk scoring, and battle-tested sizing.

Zero required third-party dependencies (stdlib urllib + json).

Key safeguards carried forward from production archive operations:
- Cursor-paginated `/tree/main?recursive=1` following `Link rel="next"` so large
  repos (>1000 files) never silently under-report size.
- Auxiliary GGUF filtering (`mmproj`, `mtp`, `dflash`) scoped against the repo ID
  so standalone projectors/drafters never hijack quant selection while models named
  `...-MTP-GGUF` or `...-DFlash2-GGUF` still size normally.
- Full Q4 quant preference ladder (`Q4_K_M`, `UD-Q4_K_XL`, `Q4_K_XL`, `UD-Q4_K_M`,
  `Q4_K`, `Q4_K_P`, `Q4_K_L`, `Q4_K_S`, `IQ4_XS`, `IQ4_NL`, `UD-Q3_K_XL`) so
  non-standard quant spellings never fall back to the smallest Q2/IQ2 file.
- Full-path-only `fnmatch` in `match_bytes()` matching `snapshot_download` semantics.
- Adapter-only detection so a 1 GB LoRA is never classified as a standalone model.
- Payload-range gate probing (`Range: bytes=0-0`) with HTTP 429 retry/backoff so
  rate limits are never misreported as gated repos and 200 metadata never masks 403.
- Attention-over-recency pre-ranking so widening `--days` never starves high-signal
  repos behind zero-like uploads.
- Never-truncated repository IDs in all reports and JSON output.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from .hardware import GB, FitThresholds
from .risk import assess_hf_risk

UA_BASE = "model-archive-scout/0.1"

# Default fallback thresholds if no config/hardware profile is supplied
DEFAULT_CLEAN_GPU = 16 * GB
DEFAULT_HYBRID_FIT = 48 * GB
DEFAULT_FUTURE_COLD = 160 * GB

# Orgs whose releases merit inspection even before like counts build up
NOTABLE_ORGS = frozenset(
    {
        "qwen",
        "deepseek-ai",
        "google",
        "meta-llama",
        "mistralai",
        "unsloth",
        "allenai",
        "nvidia",
        "microsoft",
        "huggingfacetb",
        "openai",
        "zai-org",
        "thudm",
        "moonshotai",
        "ai21",
        "ibm-granite",
        "cohereforai",
        "nousresearch",
        "tiiuae",
        "stabilityai",
        "bigcode",
        "facebook",
        "apple",
        "tencent",
        "bytedance",
        "bytedance-seed",
        "internlm",
        "01-ai",
        "xai-org",
        "lmstudio-community",
        "mlx-community",
        "bartowski",
        "ggml-org",
        "openbmb",
        "kyutai",
        "liquidai",
        "arcee-ai",
        "perplexity-ai",
        "servicenow",
        "salesforce",
        "jinaai",
        "baai",
        "opengvlab",
        "rednote-hilab",
        "inclusionai",
        "minimaxai",
        "stepfun-ai",
        "resembleai",
        "bosonai",
        "fishaudio",
        "sesame",
        "obliteratus",
        "elder-plinius",
        "huihui-ai",
        "hauhaucs",
        "mradermacher",
        "lightricks",
        "z-lab",
    }
)

NONCOMMERCIAL_HINTS = (
    "-nc",
    "noncommercial",
    "non-commercial",
    "research",
    "cpml",
    "cc-by-nc",
    "coqui",
)

PERMISSIVE_LICENSES = frozenset(
    {
        "mit",
        "apache-2.0",
        "bsd",
        "bsd-3-clause",
        "bsd-2-clause",
        "cc0-1.0",
        "cc-by-4.0",
        "cc-by-sa-4.0",
        "mpl-2.0",
        "unlicense",
        "openrail",
        "cdla-permissive-2.0",
    }
)

QUANT_RE = re.compile(
    r"(?:^|[-_./])(UD-[A-Z0-9_]+|IQ\d+_[A-Z]+|Q\d+_[A-Z0-9_]+|BF16|F16|F32|MXFP4)(?:[-_.]|$)",
    re.I,
)

QUANT_PREF = (
    "Q4_K_M",
    "UD-Q4_K_XL",
    "Q4_K_XL",
    "UD-Q4_K_M",
    "Q4_K",
    "Q4_K_P",
    "Q4_K_L",
    "Q4_K_S",
    "IQ4_XS",
    "IQ4_NL",
    "UD-Q3_K_XL",
)

AUX_RE = re.compile(r"(mmproj.*\.gguf|\.json|README\.md|LICENSE)", re.I)
AUX_GGUF_TOKENS = ("mmproj", "mtp", "dflash")

ADAPTER_FILES = frozenset(
    {
        "adapter_model.safetensors",
        "adapter_model.bin",
        "adapter_config.json",
    }
)

WEIGHT_FILE_RE = re.compile(
    r"(?:^|/)(?!adapter_model\.)(?:.*\.(?:safetensors|gguf|mlx)|pytorch_model.*\.bin|consolidated.*\.pth)$",
    re.I,
)


def hf_token() -> str:
    """Resolve HF_TOKEN from environment or local HF CLI token cache."""
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.is_file():
        try:
            return token_file.read_text(encoding="utf-8").strip()
        except OSError:
            return ""
    return ""


def hf_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"User-Agent": UA_BASE}
    tok = hf_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    if extra:
        headers.update(extra)
    return headers


def api_get_json(
    path: str,
    params: dict[str, str] | None = None,
    *,
    timeout: int = 30,
    max_retries: int = 3,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """GET JSON from huggingface.co/api with HTTP 429 retry/backoff."""
    url = "https://huggingface.co/api/" + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, headers=hf_headers())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                delay = float(retry_after) if retry_after and retry_after.isdigit() else (2 ** attempt) * 5.0
                sleep_fn(min(delay, 60.0))
                continue
            raise
    raise RuntimeError(f"exhausted retries fetching {url}")


def api_tree(
    path: str,
    params: dict[str, str] | None = None,
    *,
    max_pages: int = 80,
    opener: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[list[dict[str, Any]], bool]:
    """Fetch a COMPLETE recursive file tree by following `Link rel="next"`.

    Returns `(entries, truncated)` where `truncated=True` means `max_pages`
    was reached before exhaustion and the total byte count must not be trusted.
    """
    open_fn = opener or urllib.request.urlopen
    url: str | None = "https://huggingface.co/api/" + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    entries: list[dict[str, Any]] = []
    pages = 0
    while url and pages < max_pages:
        for attempt in range(4):
            req = urllib.request.Request(url, headers=hf_headers())
            try:
                with open_fn(req, timeout=60) as resp:
                    entries.extend(json.load(resp))
                    link = resp.headers.get("Link", "") if resp.headers else ""
                break
            except urllib.error.HTTPError as exc:
                if exc.code == 429 and attempt < 3:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else (2 ** attempt) * 5.0
                    sleep_fn(min(delay, 60.0))
                    continue
                raise
        pages += 1
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return entries, bool(url)


def probe_gate_access(
    repo_id: str,
    kind: str,
    sample_path: str,
    *,
    max_retries: int = 3,
    base_backoff_s: float = 5.0,
    opener: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Probe actual payload access via `Range: bytes=0-0` with 429 retry/backoff.

    Metadata endpoints (`/api/models/<repo>`) and READMEs return HTTP 200 even
    on gated repos. Only a ranged GET on a real weight or config file yields a
    reliable access verdict:
      - 200/206/302/307 -> "accessible"
      - 403 -> "gated"
      - 404 -> "deleted"
      - 401 -> "unauthorized" (gated or deleted when unauthenticated)
      - 429 -> retried with backoff; never classified as "gated"
    """
    prefix = "datasets/" if kind == "dataset" else ""
    encoded_path = urllib.parse.quote(sample_path, safe="/")
    url = f"https://huggingface.co/{prefix}{repo_id}/resolve/main/{encoded_path}"
    open_fn = opener or urllib.request.urlopen

    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, headers=hf_headers({"Range": "bytes=0-0"}))
        try:
            with open_fn(req, timeout=20) as resp:
                code = getattr(resp, "status", 200)
                if code in (200, 206, 302, 307):
                    return {"status": "accessible", "http_code": code, "path": sample_path}
                return {"status": "unknown", "http_code": code, "path": sample_path}
        except urllib.error.HTTPError as exc:
            code = exc.code
            if code in (302, 307):
                return {"status": "accessible", "http_code": code, "path": sample_path}
            if code == 403:
                return {"status": "gated", "http_code": 403, "path": sample_path}
            if code == 404:
                return {"status": "deleted", "http_code": 404, "path": sample_path}
            if code == 401:
                return {"status": "unauthorized", "http_code": 401, "path": sample_path}
            if code == 429:
                if attempt < max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = (
                        float(retry_after)
                        if retry_after and retry_after.isdigit()
                        else base_backoff_s * (2 ** attempt)
                    )
                    sleep_fn(delay)
                    continue
                return {"status": "rate_limited", "http_code": 429, "path": sample_path}
            return {"status": "error", "http_code": code, "path": sample_path}
        except Exception as exc:
            return {"status": "error", "http_code": 0, "path": sample_path, "error": str(exc)}

    return {"status": "rate_limited", "http_code": 429, "path": sample_path}


def is_recent(ts: str | None, cutoff: datetime) -> bool:
    if not ts:
        return False
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")) >= cutoff
    except ValueError:
        return False


def license_tier(lic: str | None) -> str:
    if not lic or lic in ("?", "unknown"):
        return "unknown"
    low = lic.lower()
    if any(h in low for h in NONCOMMERCIAL_HINTS):
        return "noncommercial"
    if low in PERMISSIVE_LICENSES or low.startswith(("cc-by-4", "cc-by-sa-4")):
        return "permissive"
    if low == "gated":
        return "gated"
    return "other"


def is_aux_gguf(basename: str, rid: str = "") -> bool:
    """True when a `.gguf` basename is an auxiliary module (projector/MTP/drafter).

    A token only marks an aux module if it is ABSENT from the repo's own ID, so
    models whose base name contains `MTP` or `DFlash` still size their genuine
    quants while standalone aux files never hijack quant selection.
    """
    b = basename.lower()
    r = (rid or "").lower()
    return any(tok in b and tok not in r for tok in AUX_GGUF_TOKENS)


def is_adapter_only(file_paths: list[str]) -> bool:
    """Return True if a model repo ships only LoRA/PEFT adapters without base weights."""
    basenames = {p.rsplit("/", 1)[-1].lower() for p in file_paths}
    has_adapter = bool(ADAPTER_FILES.intersection(basenames))
    if not has_adapter:
        return False
    has_base_weights = any(WEIGHT_FILE_RE.search(p) for p in file_paths)
    return not has_base_weights


def quant_group(path: str) -> tuple[str, bool]:
    """Label a `.gguf` file by quant and whether it lives in a per-quant subdir."""
    head = path.split("/")[0]
    if "/" in path and QUANT_RE.search(head):
        return head, True
    m = QUANT_RE.search(path.rsplit("/", 1)[-1])
    return (m.group(1).upper() if m else "other"), False


def match_bytes(candidates: list[tuple[str, int]], pats: list[str]) -> int:
    """Sum bytes matching `pats` using full-path-only `fnmatch` (matching HF download)."""
    return sum(size for path, size in candidates if any(fnmatch.fnmatch(path, pat) for pat in pats))


def pick_quant(meta: dict[str, Any]) -> tuple[str | None, int, list[str] | None]:
    """Select the single GGUF quant to pin and its exact `allow_patterns` + byte total."""
    rid = meta.get("rid", "")

    def root_files(quant: str) -> list[tuple[str, int]]:
        return [
            (path, size)
            for path, size in meta.get("candidates", [])
            if path.lower().endswith(".gguf")
            and not is_aux_gguf(path.rsplit("/", 1)[-1], rid)
            and quant_group(path) == (quant, False)
        ]

    real: dict[str, int] = {}
    for quant, size in meta.get("per_quant", {}).items():
        if any(x in quant.lower() for x in ("imatrix", "mmproj", "other")):
            continue
        if meta.get("quant_is_dir", {}).get(quant):
            if size >= 8 * GB:
                real[quant] = size
        elif any(fsize >= 100_000_000 for _, fsize in root_files(quant)):
            real[quant] = size

    if not real:
        return None, meta["total"], None

    name = next(
        (k for pref in QUANT_PREF for k in real if pref.upper() == k.upper()),
        None,
    ) or min(real, key=real.get)

    if meta.get("quant_is_dir", {}).get(name):
        pats = [f"{name}/*"]
    else:
        groups: dict[str, list[tuple[str, int]]] = {}
        for path, size in root_files(name):
            key = re.sub(r"-\d{5}-of-\d{5}(?=\.gguf$)", "", path, flags=re.I)
            groups.setdefault(key, []).append((path, size))
        selected = min(groups, key=lambda p: (len(p.rsplit("/", 1)[-1]), p))
        pats = sorted(path for path, _ in groups[selected])

    mm = [
        p
        for p, _ in meta.get("candidates", [])
        if "mmproj" in p.rsplit("/", 1)[-1].lower()
    ]
    proj = next((p for p in mm if re.search(r"(?<!B)F16", p)), None) or (mm[0] if mm else None)
    if proj:
        pats.append(proj)
    pats += ["*.json", "README.md", "LICENSE*"]
    return name, match_bytes(meta.get("candidates", []), pats), pats


def resolve_repo(
    rid: str,
    kind: str,
    *,
    probe_gated: bool = False,
    api_fn: Callable[..., Any] | None = None,
    tree_fn: Callable[..., Any] | None = None,
    probe_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fetch commit SHA, paginated tree size, quant breakdown, adapter flag, and gate state."""
    get_json = api_fn or api_get_json
    get_tree = tree_fn or api_tree
    do_probe = probe_fn or probe_gate_access

    d = get_json(f"{kind}s/{rid}")
    tree, truncated = get_tree(f"{kind}s/{rid}/tree/main", {"recursive": "true"})

    total = 0
    per_quant: dict[str, int] = {}
    quant_is_dir: dict[str, bool] = {}
    missing_sizes = 0
    candidates: list[tuple[str, int]] = []
    file_paths: list[str] = []
    sample_weight_path: str | None = None

    for item in tree:
        if item.get("type") != "file":
            continue
        path = item["path"]
        file_paths.append(path)
        lfs = item.get("lfs") or {}
        raw_size = lfs.get("size") if "size" in lfs else item.get("size")
        if raw_size is None:
            missing_sizes += 1
            continue
        size = int(raw_size)
        total += size
        is_gguf = path.lower().endswith(".gguf")
        if is_gguf and not is_aux_gguf(path.rsplit("/", 1)[-1], rid):
            grp, is_dir = quant_group(path)
            per_quant[grp] = per_quant.get(grp, 0) + size
            quant_is_dir[grp] = is_dir
        if is_gguf or AUX_RE.search(path):
            candidates.append((path, size))
        if sample_weight_path is None and (
            is_gguf or path.lower().endswith(".safetensors") or path.lower().endswith(".parquet")
        ):
            sample_weight_path = path

    if sample_weight_path is None and file_paths:
        # Prefer config.json over README.md for payload probe
        sample_weight_path = next(
            (p for p in file_paths if p.endswith("config.json")),
            file_paths[0],
        )

    tags = d.get("tags") or []
    lic = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    adapter_only = kind == "model" and is_adapter_only(file_paths)
    gated_flag = d.get("gated")

    gate_probe = None
    effective_gated = bool(gated_flag)
    if probe_gated and sample_weight_path and (gated_flag or kind == "model"):
        gate_probe = do_probe(rid, kind, sample_weight_path)
        if gate_probe["status"] == "accessible":
            effective_gated = False
        elif gate_probe["status"] == "gated":
            effective_gated = True

    return {
        "rid": rid,
        "total": total,
        "per_quant": per_quant,
        "quant_is_dir": quant_is_dir,
        "candidates": candidates,
        "license": lic,
        "tags": tags,
        "sha": d.get("sha"),
        "gated": effective_gated,
        "gated_metadata": gated_flag,
        "gate_probe": gate_probe,
        "adapter_only": adapter_only,
        "lastmod": (d.get("lastModified") or "")[:10],
        "unresolved": (total == 0 or missing_sizes > 0 or truncated),
        "truncated_tree": truncated,
        "file_count": len(file_paths),
    }


def classify_fit(
    kind: str,
    meta: dict[str, Any],
    thresholds: FitThresholds | None = None,
) -> tuple[str, str, int]:
    """Classify hardware fit and return `(fit_label, detail, effective_bytes)`."""
    clean_gpu = thresholds.clean_gpu_bytes if thresholds else DEFAULT_CLEAN_GPU
    hybrid_fit = thresholds.hybrid_offload_bytes if thresholds else DEFAULT_HYBRID_FIT
    future_cold = thresholds.future_cold_bytes if thresholds else DEFAULT_FUTURE_COLD

    total = meta["total"]
    if kind == "dataset":
        return "dataset", f"{total / GB:.2f} GB dataset", total

    if meta.get("adapter_only"):
        return "adapter-only", f"{total / GB:.2f} GB LoRA/adapter (requires base model)", total

    effective_bytes = total
    prefix = f"{total / GB:.1f} GB"
    if meta.get("per_quant"):
        qname, qsize, _ = pick_quant(meta)
        if qname:
            effective_bytes = qsize
            prefix = f"GGUF {qname}={qsize / GB:.1f} GB"

    if effective_bytes <= clean_gpu:
        return "clean-gpu", f"{prefix} fits GPU cleanly (<= {clean_gpu / GB:.0f} GB)", effective_bytes
    if effective_bytes <= hybrid_fit:
        return "hybrid", f"{prefix} fits with CPU/GPU offload (<= {hybrid_fit / GB:.0f} GB)", effective_bytes
    if effective_bytes <= future_cold:
        return "cold-future", f"{prefix} exceeds current GPU; cold/future hardware fit (<= {future_cold / GB:.0f} GB)", effective_bytes
    return "too-big", f"{prefix} exceeds configured ceiling ({future_cold / GB:.0f} GB)", effective_bytes


def bucket_candidate(
    fit: str,
    *,
    gated: bool,
    unresolved: bool,
    risk_level: str,
    effective_bytes: int,
    headroom_bytes: int | None = None,
    prioritize_high_risk: bool = True,
) -> str:
    """Assign candidate to one of the actionable archive tiers."""
    if unresolved:
        return "needs-verification"
    if gated:
        return "gated"
    if fit == "adapter-only":
        return "watch"
    if fit == "too-big":
        return "watch"
    if headroom_bytes is not None and effective_bytes > headroom_bytes:
        return "watch"
    if prioritize_high_risk and risk_level == "HIGH" and fit in ("clean-gpu", "hybrid", "dataset", "cold-future"):
        return "grab-now-high-risk"
    if fit in ("clean-gpu", "dataset"):
        return "no-regret"
    return "conditional"


def pre_rank_candidates(
    pending: list[tuple[str, dict[str, Any]]],
) -> list[tuple[str, dict[str, Any]]]:
    """Rank candidates before spending tree API calls.

    High takedown risk and attention (notable org, likes, trend) ALWAYS outrank
    raw recency so widening `--days` never starves high-signal repos behind
    zero-like personal uploads.
    """
    return sorted(
        pending,
        key=lambda kc: (
            kc[1].get("pre_risk_score", 0) >= 4,
            kc[1].get("notable", False),
            kc[1].get("likes", 0),
            kc[1].get("trend", 0),
            kc[1].get("is_recent", False),
        ),
        reverse=True,
    )


def load_owned_repos(manifests: list[Path]) -> tuple[set[str], list[str]]:
    """Return the union of HF repo IDs already tracked across all manifests."""
    owned: set[str] = set()
    errors: list[str] = []
    for path in manifests:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            owned.update(m["repo"] for m in data.get("models", []) if "repo" in m)
        except Exception as exc:
            errors.append(f"WARN archive manifest '{path}': {exc}")
    return owned, errors


def archive_headroom(manifests: list[Path]) -> int | None:
    """Return the largest single manifest tier's remaining capacity bytes."""
    free: list[int] = []
    for path in manifests:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            ceil = data.get("capacity_limit_bytes")
            used = data.get("expected_total_bytes")
            if ceil is not None and used is not None:
                free.append(max(0, int(ceil) - int(used)))
        except Exception:
            continue
    return max(free) if free else None


def scan_hf_kind(
    kind: str,
    cutoff: datetime,
    *,
    min_likes: int = 25,
    notable_extra: set[str] | None = None,
    exclude_hints: list[str] | None = None,
    exclude_orgs: set[str] | None = None,
    exclude_repos: set[str] | None = None,
    api_fn: Callable[..., Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Discover recent and trending HF models or datasets."""
    get_json = api_fn or api_get_json
    notable = set(NOTABLE_ORGS) | {o.lower() for o in (notable_extra or set())}
    ex_hints = tuple(h.lower() for h in (exclude_hints or []))
    ex_orgs = {o.lower() for o in (exclude_orgs or set())}
    ex_repos = {r.lower() for r in (exclude_repos or set())}

    out: dict[str, dict[str, Any]] = {}
    errs: list[str] = []
    for sort in ("trendingScore", "createdAt", "lastModified"):
        try:
            data = get_json(
                kind,
                {"sort": sort, "direction": "-1", "limit": "100", "full": "true"},
            )
        except Exception as exc:
            errs.append(f"scan {kind}/{sort}: {exc}")
            continue

        for d in data:
            rid = d.get("id", "")
            if not rid or rid in out:
                continue
            tags_l = [str(t).lower() for t in (d.get("tags") or [])]
            rid_l = rid.lower()
            hay = rid_l + " " + " ".join(tags_l)
            auth = rid_l.split("/", 1)[0] if "/" in rid_l else rid_l

            if ex_hints and any(h in hay for h in ex_hints):
                continue
            if rid_l in ex_repos or auth in ex_orgs:
                continue

            created = d.get("createdAt")
            lm = d.get("lastModified")
            trend = d.get("trendingScore", 0) or 0
            likes = d.get("likes", 0) or 0
            rec = is_recent(created, cutoff) or is_recent(lm, cutoff)
            is_notable = auth in notable
            pre_risk = assess_hf_risk(
                rid,
                kind=kind[:-1],
                tags=tags_l,
                gated=d.get("gated"),
                notable=is_notable,
                likes=likes,
            )

            keep = rec or (trend >= 8 and (is_notable or likes >= min_likes or pre_risk.score >= 4))
            if keep:
                out[rid] = {
                    "id": rid,
                    "kind": kind[:-1],
                    "auth": auth,
                    "likes": likes,
                    "downloads": d.get("downloads", 0) or 0,
                    "trend": trend,
                    "created": (created or "")[:10],
                    "lm": (lm or "")[:10],
                    "is_recent": rec,
                    "pipeline": d.get("pipeline_tag"),
                    "notable": is_notable,
                    "pre_risk_score": pre_risk.score,
                }
    return out, errs


def run_hf_scan(
    *,
    manifests: list[Path],
    days: int = 3,
    min_likes: int = 25,
    max_resolve: int = 40,
    thresholds: FitThresholds | None = None,
    headroom_bytes: int | None = None,
    notable_extra: set[str] | None = None,
    exclude_hints: list[str] | None = None,
    exclude_orgs: set[str] | None = None,
    exclude_repos: set[str] | None = None,
    include_datasets: bool = True,
    probe_gated: bool = False,
    prioritize_high_risk: bool = True,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Run an end-to-end Hugging Face discovery, resolution, and risk-scoring scan."""
    now_dt = now or datetime.now(timezone.utc)
    cutoff = now_dt - timedelta(days=days)

    owned, manifest_errors = load_owned_repos(manifests)
    if headroom_bytes is None:
        headroom_bytes = archive_headroom(manifests)

    kinds = ("models", "datasets") if include_datasets else ("models",)
    cands: dict[str, dict[str, Any]] = {}
    errors: list[str] = list(manifest_errors)
    for kind in kinds:
        found, scan_errs = scan_hf_kind(
            kind,
            cutoff,
            min_likes=min_likes,
            notable_extra=notable_extra,
            exclude_hints=exclude_hints,
            exclude_orgs=exclude_orgs,
            exclude_repos=exclude_repos,
        )
        cands.update(found)
        errors.extend(scan_errs)

    pending = [(rid, c) for rid, c in cands.items() if rid not in owned]
    pending = pre_rank_candidates(pending)

    rows: list[dict[str, Any]] = []
    for rid, cand in pending[:max_resolve]:
        try:
            meta = resolve_repo(rid, cand["kind"], probe_gated=probe_gated)
        except Exception as exc:
            errors.append(f"{rid}: {exc}")
            continue

        fit, detail, effective_bytes = classify_fit(cand["kind"], meta, thresholds)
        lt = license_tier(meta["license"])
        risk = assess_hf_risk(
            rid,
            kind=cand["kind"],
            tags=meta.get("tags"),
            total_bytes=effective_bytes,
            gated=meta["gated"],
            notable=cand["notable"],
            likes=cand["likes"],
        )
        tier = bucket_candidate(
            fit,
            gated=bool(meta["gated"]),
            unresolved=bool(meta["unresolved"]),
            risk_level=risk.level,
            effective_bytes=effective_bytes,
            headroom_bytes=headroom_bytes,
            prioritize_high_risk=prioritize_high_risk,
        )
        if meta.get("unresolved"):
            detail += " [UNRESOLVED size - verify before grabbing]"

        qname, qbytes, pats = (None, effective_bytes, None)
        if cand["kind"] == "model" and meta.get("per_quant"):
            qname, qbytes, pats = pick_quant(meta)

        rows.append(
            {
                **cand,
                **meta,
                "fit": fit,
                "detail": detail,
                "effective_bytes": effective_bytes,
                "picked_quant": qname,
                "allow_patterns": pats,
                "lic_tier": lt,
                "risk": risk.to_dict(),
                "tier": tier,
            }
        )

    tier_order = {
        "grab-now-high-risk": 0,
        "no-regret": 1,
        "conditional": 2,
        "needs-verification": 3,
        "watch": 4,
        "gated": 5,
    }
    rows.sort(
        key=lambda r: (
            tier_order.get(r["tier"], 9),
            -r["risk"]["score"],
            -r["likes"],
        )
    )

    truncated = len(pending) > max_resolve
    return {
        "scanned_at": now_dt.isoformat(),
        "window_since": str(cutoff.date()),
        "discovered": len(pending),
        "resolved": len(rows),
        "cap": max_resolve,
        "truncated": truncated,
        "incomplete": bool(errors) or truncated,
        "headroom_bytes": headroom_bytes,
        "errors": errors,
        "rows": rows,
    }

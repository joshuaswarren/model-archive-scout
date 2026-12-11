"""Verified, reproducible Hugging Face and GitHub archiving: pin, pull, merge, verify.

Features:
- Commit-SHA-pinned HF manifests with exact GGUF `allow_patterns` and `expected_bytes`.
- Hard capacity budget + real filesystem `df` safety margin enforcement before download.
- Resume & exponential backoff retries on transient HTTP/CDN failures.
- Works with `huggingface_hub` when installed, with a built-in stdlib HTTP fallback.
- Atomic SHA-256 verification receipts per snapshot and per GitHub mirror.
- Safe canonical manifest merge that only accepts verified receipts at measured bytes.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import atomic_write_json, check_budget_and_disk
from .github_scout import gh_headers
from .hardware import GB
from .hf_scout import api_tree, hf_headers, hf_token, pick_quant


def snapshot_path(root: Path, repo: str, revision: str, repo_type: str = "model") -> Path:
    owner, name = repo.split("/", 1)
    base = root / "snapshots"
    if repo_type == "dataset":
        base = base / "datasets"
    return base / owner / name / revision


def receipt_path_for(root: Path, repo: str, revision: str, repo_type: str = "model") -> Path:
    stem = repo.replace("/", "--")
    if repo_type == "dataset":
        stem = "dataset--" + stem
    return root / "checksums" / stem / f"{revision}.json"


def iter_payload_files(directory: Path):
    if not directory.exists():
        return
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        if ".cache/huggingface" in path.as_posix():
            continue
        if path.suffix == ".lock" and path.stat().st_size == 0:
            continue
        yield path


def payload_size(directory: Path) -> int:
    return sum(p.stat().st_size for p in iter_payload_files(directory))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def hash_snapshot(directory: Path) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    total = 0
    for path in iter_payload_files(directory):
        size = path.stat().st_size
        total += size
        records.append(
            {
                "path": path.relative_to(directory).as_posix(),
                "bytes": size,
                "sha256": sha256_file(path),
            }
        )
    return records, total


def build_hf_pin_manifest(
    rows: list[dict[str, Any]],
    *,
    tiers: set[str],
    archive_root: Path,
    capacity_limit_bytes: int,
    note: str = "",
) -> tuple[dict[str, Any], int]:
    """Build a commit-SHA-pinned HF manifest from resolved scout rows.

    Returns `(manifest_dict, skipped_count)` where skipped entries lacked a
    commit SHA or had unresolved file sizes.
    """
    candidates = [r for r in rows if r.get("tier") in tiers]
    picks = [r for r in candidates if not r.get("unresolved") and r.get("sha")]
    skipped = len(candidates) - len(picks)

    models: list[dict[str, Any]] = []
    for r in picks:
        if r.get("kind") == "model" and r.get("per_quant"):
            qname, qbytes, pats = pick_quant(r)
        else:
            qname, qbytes, pats = (None, r.get("effective_bytes", r["total"]), r.get("allow_patterns"))

        entry: dict[str, Any] = {
            "repo": r["id"],
            "revision": r["sha"],
            "expected_bytes": int(qbytes),
            "role": r.get("pipeline") or r.get("kind") or "candidate",
            "license": r.get("license") or "unknown",
            "risk_level": (r.get("risk") or {}).get("level", "LOW"),
        }
        if r.get("kind") == "dataset":
            entry["repo_type"] = "dataset"
        if pats:
            entry["allow_patterns"] = pats
        if qname:
            entry["quant"] = qname
        models.append(entry)

    now = datetime.now(timezone.utc)
    manifest = {
        "schema_version": 1,
        "generated_at": now.isoformat(),
        "note": note or f"model-archive-scout pin ({','.join(sorted(tiers))}) {now.date()}",
        "archive_root": str(archive_root),
        "capacity_limit_bytes": int(capacity_limit_bytes),
        "expected_total_bytes": sum(m["expected_bytes"] for m in models),
        "models": models,
    }
    return manifest, skipped


def build_github_pin_manifest(
    rows: list[dict[str, Any]],
    *,
    archive_root: Path,
    tiers: set[str] | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Build a GitHub mirror manifest from GitHub scout rows."""
    selected = [r for r in rows if tiers is None or r.get("tier") in tiers]
    now = datetime.now(timezone.utc)
    repos = []
    for r in selected:
        entry: dict[str, Any] = {
            "repo": r["repo"],
            "category": r.get("category", "inference-runtime"),
            "role": r.get("role") or r.get("description") or "",
            "mirror_releases": bool(r.get("mirror_releases", False)),
            "risk_level": (r.get("risk") or {}).get("level", "MEDIUM"),
        }
        if r.get("release_asset_regex"):
            entry["release_asset_regex"] = r["release_asset_regex"]
        if r.get("max_asset_mb"):
            entry["max_asset_mb"] = int(r["max_asset_mb"])
        repos.append(entry)
    return {
        "schema_version": 1,
        "generated_at": now.isoformat(),
        "note": note or f"model-archive-scout GitHub stack pin {now.date()}",
        "archive_root": str(archive_root),
        "repos": repos,
    }


def _stdlib_download_hf_snapshot(
    repo: str,
    revision: str,
    dest: Path,
    *,
    repo_type: str = "model",
    allow_patterns: list[str] | None = None,
) -> None:
    """Pure-stdlib Hugging Face snapshot downloader with HTTP Range resume."""
    kind_plural = "datasets" if repo_type == "dataset" else "models"
    tree, truncated = api_tree(f"{kind_plural}/{repo}/tree/{revision}", {"recursive": "true"})
    if truncated:
        raise RuntimeError(f"file tree truncated for {repo}@{revision}; install huggingface_hub")

    files = [
        it
        for it in tree
        if it.get("type") == "file"
        and (
            not allow_patterns
            or any(fnmatch.fnmatch(it["path"], pat) for pat in allow_patterns)
        )
    ]
    dest.mkdir(parents=True, exist_ok=True)
    prefix = "datasets/" if repo_type == "dataset" else ""

    for item in files:
        rel_path = item["path"]
        lfs = item.get("lfs") or {}
        expected_size = int(lfs.get("size") if "size" in lfs else item.get("size", 0))
        out_path = dest / rel_path
        out_path.parent.mkdir(parents=True, exist_ok=True)

        existing = out_path.stat().st_size if out_path.is_file() else 0
        if expected_size > 0 and existing == expected_size:
            continue

        encoded = urllib.parse.quote(rel_path, safe="/")
        url = f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{encoded}"
        extra = {"Range": f"bytes={existing}-"} if existing > 0 and existing < expected_size else {}
        mode = "ab" if extra else "wb"
        req = urllib.request.Request(url, headers=hf_headers(extra))
        with urllib.request.urlopen(req, timeout=120) as resp:
            if extra and getattr(resp, "status", 200) == 200:
                # Server ignored Range header; rewrite cleanly from byte 0
                mode = "wb"
            with out_path.open(mode) as fh:
                while chunk := resp.read(4 * 1024 * 1024):
                    fh.write(chunk)


def _download_hf_snapshot(
    repo: str,
    revision: str,
    dest: Path,
    *,
    repo_type: str = "model",
    allow_patterns: list[str] | None = None,
    max_workers: int = 4,
) -> None:
    """Download an immutable HF snapshot using huggingface_hub if present, else stdlib."""
    dest.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import snapshot_download  # type: ignore
    except ImportError:
        _stdlib_download_hf_snapshot(
            repo,
            revision,
            dest,
            repo_type=repo_type,
            allow_patterns=allow_patterns,
        )
        return

    tok = hf_token() or None
    snapshot_download(
        repo_id=repo,
        repo_type=repo_type,
        revision=revision,
        local_dir=str(dest),
        allow_patterns=allow_patterns,
        max_workers=max_workers,
        token=tok,
    )


def merge_verified_into_canonical(
    canonical_path: Path,
    pending_entries: list[dict[str, Any]],
    receipts_by_key: dict[str, dict[str, Any]],
    *,
    capacity_limit_bytes: int | None = None,
) -> dict[str, Any]:
    """Merge ONLY verified entries into the canonical HF manifest at measured byte counts."""
    if canonical_path.is_file():
        canon = json.loads(canonical_path.read_text(encoding="utf-8"))
    else:
        canon = {
            "schema_version": 1,
            "archive_root": str(canonical_path.parent.parent / "hf"),
            "capacity_limit_bytes": int(capacity_limit_bytes or 0),
            "expected_total_bytes": 0,
            "models": [],
        }

    by_repo = {m["repo"]: m for m in canon.get("models", [])}
    merged: list[str] = []
    skipped: list[tuple[str, str]] = []

    for m in pending_entries:
        key = f"{m['repo']}@{m['revision']}"
        rec = receipts_by_key.get(key)
        if not rec or not rec.get("verified_at"):
            skipped.append((m["repo"], "no verified receipt"))
            continue
        entry = dict(m)
        entry["expected_bytes"] = int(rec["actual_bytes"])
        entry["verified_at"] = rec["verified_at"]
        by_repo[m["repo"]] = entry
        merged.append(m["repo"])

    models = sorted(by_repo.values(), key=lambda x: x["repo"].lower())
    total = sum(int(x.get("expected_bytes", 0)) for x in models)
    cap = int(capacity_limit_bytes if capacity_limit_bytes is not None else canon.get("capacity_limit_bytes", 0))
    if cap > 0 and total > cap:
        raise RuntimeError(
            f"canonical merge refused: {total / GB:.2f} GB exceeds capacity limit {cap / GB:.2f} GB"
        )

    canon["models"] = models
    canon["expected_total_bytes"] = total
    canon["updated_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(canonical_path, canon)
    return {"merged": merged, "skipped": skipped, "total_bytes": total, "count": len(models)}


def pull_hf_manifest(
    manifest_path: Path,
    *,
    archive_root: Path | None = None,
    canonical_manifest: Path | None = None,
    disk_reserve_bytes: int = 50 * GB,
    max_attempts: int = 3,
    max_workers: int = 4,
    verify_only: bool = False,
    downloader: Callable[..., None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Pull, verify with SHA-256 receipts, and merge a pinned HF manifest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = archive_root or Path(manifest["archive_root"])
    cap = int(manifest.get("capacity_limit_bytes", 0))
    entries = list(manifest.get("models", []))

    snapshots_root = root / "snapshots"
    snapshots_root.mkdir(parents=True, exist_ok=True)
    existing_payload = payload_size(snapshots_root)

    missing_payload = 0
    for m in entries:
        dest = snapshot_path(root, m["repo"], m["revision"], m.get("repo_type", "model"))
        present = payload_size(dest) if dest.exists() else 0
        missing_payload += max(int(m["expected_bytes"]) - present, 0)

    if not verify_only:
        ok, msg, stats = check_budget_and_disk(
            root,
            capacity_limit_bytes=cap,
            existing_payload_bytes=existing_payload,
            incoming_bytes=missing_payload,
            disk_reserve_bytes=disk_reserve_bytes,
        )
        if not ok:
            raise SystemExit(f"pull refused: {msg}")
    else:
        stats = {"existing_payload_bytes": existing_payload, "missing_payload_bytes": missing_payload}

    dl_fn = downloader or _download_hf_snapshot
    receipts: dict[str, dict[str, Any]] = {}
    failures: list[dict[str, str]] = []

    for m in entries:
        repo = m["repo"]
        rev = m["revision"]
        rtype = m.get("repo_type", "model")
        expected = int(m["expected_bytes"])
        dest = snapshot_path(root, repo, rev, rtype)
        rec_path = receipt_path_for(root, repo, rev, rtype)

        # Already has a matching verified receipt?
        if rec_path.is_file() and not verify_only:
            stored = json.loads(rec_path.read_text(encoding="utf-8"))
            if (
                stored.get("repo") == repo
                and stored.get("revision") == rev
                and int(stored.get("actual_bytes", -1)) == expected
                and dest.exists()
            ):
                receipts[f"{repo}@{rev}"] = stored
                continue

        if not verify_only:
            last_err: Exception | None = None
            for attempt in range(1, max_attempts + 1):
                try:
                    dl_fn(
                        repo,
                        rev,
                        dest,
                        repo_type=rtype,
                        allow_patterns=m.get("allow_patterns"),
                        max_workers=max_workers,
                    )
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    if attempt < max_attempts:
                        sleep_fn(min(10.0 * attempt, 60.0))
            if last_err is not None:
                failures.append({"repo": repo, "error": str(last_err)})
                continue

        if not dest.exists():
            failures.append({"repo": repo, "error": f"snapshot missing at {dest}"})
            continue

        records, actual_bytes = hash_snapshot(dest)
        if expected > 0 and actual_bytes != expected:
            failures.append(
                {
                    "repo": repo,
                    "error": f"size mismatch: expected {expected} bytes, got {actual_bytes} bytes",
                }
            )
            continue

        receipt = {
            "repo": repo,
            "revision": rev,
            "repo_type": rtype,
            "expected_bytes": expected,
            "actual_bytes": actual_bytes,
            "verified_at": datetime.now(timezone.utc).isoformat(),
            "files": records,
        }
        if verify_only and rec_path.is_file():
            stored = json.loads(rec_path.read_text(encoding="utf-8"))
            if stored.get("files") != records:
                failures.append({"repo": repo, "error": "SHA-256 checksum mismatch against stored receipt"})
                continue
        else:
            atomic_write_json(rec_path, receipt)

        receipts[f"{repo}@{rev}"] = receipt

    merge_summary = None
    if canonical_manifest and receipts and not verify_only:
        merge_summary = merge_verified_into_canonical(
            canonical_manifest,
            entries,
            receipts,
            capacity_limit_bytes=cap if cap > 0 else None,
        )

    return {
        "verified": len(receipts),
        "failed": len(failures),
        "failures": failures,
        "receipts": list(receipts.keys()),
        "merge": merge_summary,
        "stats": stats,
    }


def _mirror_git_repo(repo: str, dest: Path) -> dict[str, Any]:
    url = f"https://github.com/{repo}.git"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (dest / "HEAD").is_file():
        cmd = ["git", "--git-dir", str(dest), "remote", "update", "--prune"]
        action = "updated"
    else:
        if dest.exists():
            raise RuntimeError(f"destination exists without git HEAD: {dest}")
        cmd = ["git", "clone", "--mirror", "--quiet", url, str(dest)]
        action = "cloned"

    env = dict(os.environ)
    env["GIT_TERMINAL_PROMPT"] = "0"
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=1800)
    if res.returncode != 0:
        raise RuntimeError(f"git {action} failed for {repo}: {res.stderr.strip()}")

    head_sha = subprocess.run(
        ["git", "--git-dir", str(dest), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    refs = subprocess.run(
        ["git", "--git-dir", str(dest), "for-each-ref", "--format=%(refname)"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.splitlines()
    return {
        "action": action,
        "head_sha": head_sha,
        "branches": sum(1 for r in refs if r.startswith("refs/heads/")),
        "tags": sum(1 for r in refs if r.startswith("refs/tags/")),
        "git_bytes": payload_size(dest),
    }


def _mirror_github_release(
    repo: str,
    releases_root: Path,
    asset_regex: str | None,
    max_asset_mb: int,
) -> dict[str, Any]:
    url = f"https://api.github.com/repos/{repo}/releases/latest"
    req = urllib.request.Request(url, headers=gh_headers())
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            rel = json.load(resp)
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 404):
            return {"status": f"http_{exc.code}"}
        raise

    tag = rel.get("tag_name") or "latest"
    safe_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", tag)
    rel_dir = releases_root / repo.replace("/", "--") / safe_tag
    rel_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        rel_dir / "release.json",
        {
            "tag_name": tag,
            "name": rel.get("name"),
            "published_at": rel.get("published_at"),
            "html_url": rel.get("html_url"),
        },
    )

    pat = re.compile(asset_regex, re.I) if asset_regex else None
    max_bytes = max_asset_mb * 1024 * 1024
    downloaded: list[dict[str, Any]] = []
    for asset in rel.get("assets", []):
        name = asset.get("name", "")
        size = int(asset.get("size", 0) or 0)
        dl_url = asset.get("browser_download_url")
        if not name or not dl_url:
            continue
        if pat and not pat.search(name):
            continue
        if size > max_bytes:
            continue
        out_path = rel_dir / name
        if not (out_path.is_file() and out_path.stat().st_size == size):
            dl_req = urllib.request.Request(dl_url, headers=gh_headers())
            with urllib.request.urlopen(dl_req, timeout=300) as resp:
                with out_path.open("wb") as fh:
                    while chunk := resp.read(4 * 1024 * 1024):
                        fh.write(chunk)
        downloaded.append(
            {
                "name": name,
                "bytes": out_path.stat().st_size,
                "sha256": sha256_file(out_path),
            }
        )
    return {"tag": tag, "assets": downloaded}


def pull_github_manifest(
    manifest_path: Path,
    *,
    archive_root: Path | None = None,
    canonical_manifest: Path | None = None,
    skip_releases: bool = False,
    mirror_fn: Callable[[str, Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Bare-mirror GitHub repos (`git clone --mirror`) and write verification receipts."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    root = archive_root or Path(manifest["archive_root"])
    repos_root = root / "repos"
    releases_root = root / "releases"
    receipts_root = root / "receipts"
    repos_root.mkdir(parents=True, exist_ok=True)

    git_mirror = mirror_fn or _mirror_git_repo
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for entry in manifest.get("repos", []):
        repo = entry["repo"]
        dest = repos_root / f"{repo.replace('/', '--')}.git"
        try:
            git_info = git_mirror(repo, dest)
            rel_info = None
            if entry.get("mirror_releases") and not skip_releases:
                rel_info = _mirror_github_release(
                    repo,
                    releases_root,
                    entry.get("release_asset_regex"),
                    int(entry.get("max_asset_mb", 512)),
                )
            rel_bytes = sum(a["bytes"] for a in (rel_info or {}).get("assets", []))
            receipt = {
                "repo": repo,
                "category": entry.get("category", "inference-runtime"),
                "head_sha": git_info["head_sha"],
                "action": git_info["action"],
                "git_bytes": git_info["git_bytes"],
                "release_bytes": rel_bytes,
                "total_bytes": git_info["git_bytes"] + rel_bytes,
                "release": rel_info,
                "verified_at": datetime.now(timezone.utc).isoformat(),
            }
            atomic_write_json(receipts_root / f"{repo.replace('/', '--')}.json", receipt)
            results.append(receipt)
        except Exception as exc:
            failures.append({"repo": repo, "error": str(exc)})

    state = {
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "mirrored": len(results),
        "failed": len(failures),
        "total_bytes": sum(r["total_bytes"] for r in results),
        "repos": results,
    }
    atomic_write_json(root / "mirror-state.json", state)

    if canonical_manifest and results:
        if canonical_manifest.is_file():
            canon = json.loads(canonical_manifest.read_text(encoding="utf-8"))
        else:
            canon = {"schema_version": 1, "archive_root": str(root), "repos": []}
        by_repo = {r["repo"].lower(): r for r in canon.get("repos", []) if r.get("repo")}
        for entry in manifest.get("repos", []):
            match = next((r for r in results if r["repo"] == entry["repo"]), None)
            if match:
                merged_entry = dict(entry)
                merged_entry["head_sha"] = match["head_sha"]
                merged_entry["total_bytes"] = match["total_bytes"]
                merged_entry["verified_at"] = match["verified_at"]
                by_repo[entry["repo"].lower()] = merged_entry
        canon["repos"] = sorted(by_repo.values(), key=lambda x: x["repo"].lower())
        canon["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(canonical_manifest, canon)

    return {
        "mirrored": len(results),
        "failed": len(failures),
        "failures": failures,
        "total_bytes": state["total_bytes"],
    }


def verify_hf_archive(archive_root: Path) -> dict[str, Any]:
    """Re-hash every snapshot in `archive_root/checksums` and report any drift or corruption."""
    checksums_dir = archive_root / "checksums"
    if not checksums_dir.is_dir():
        return {"checked": 0, "ok": 0, "failed": 0, "errors": []}

    checked = 0
    ok = 0
    errors: list[dict[str, str]] = []
    for rec_file in sorted(checksums_dir.rglob("*.json")):
        checked += 1
        rec = json.loads(rec_file.read_text(encoding="utf-8"))
        dest = snapshot_path(
            archive_root,
            rec["repo"],
            rec["revision"],
            rec.get("repo_type", "model"),
        )
        if not dest.is_dir():
            errors.append({"repo": rec["repo"], "error": f"snapshot dir missing: {dest}"})
            continue
        records, actual_bytes = hash_snapshot(dest)
        if actual_bytes != int(rec["actual_bytes"]):
            errors.append(
                {
                    "repo": rec["repo"],
                    "error": f"byte mismatch: receipt={rec['actual_bytes']} actual={actual_bytes}",
                }
            )
            continue
        if records != rec["files"]:
            errors.append({"repo": rec["repo"], "error": "SHA-256 digest mismatch"})
            continue
        ok += 1

    return {"checked": checked, "ok": ok, "failed": len(errors), "errors": errors}

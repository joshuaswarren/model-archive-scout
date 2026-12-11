"""Command-line interface for model-archive-scout."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .archive import (
    build_github_pin_manifest,
    build_hf_pin_manifest,
    pull_github_manifest,
    pull_hf_manifest,
    verify_hf_archive,
)
from .config import (
    ALL_CATEGORIES,
    ALL_PURPOSES,
    ScoutConfig,
    atomic_write_json,
    load_config,
    resolve_config_path,
    run_init,
)
from .github_scout import scan_github_stack
from .hardware import GB, FitThresholds, detect_hardware
from .hf_scout import archive_headroom, load_owned_repos, run_hf_scan
from .schedule import (
    detect_default_scheduler,
    render_cron,
    render_launchd_plist,
    render_systemd_units,
)


def _thresholds_from_cfg(cfg: ScoutConfig | None) -> FitThresholds | None:
    if not cfg or not cfg.fit_thresholds:
        return None
    ft = cfg.fit_thresholds
    return FitThresholds(
        clean_gpu_bytes=int(ft["clean_gpu_bytes"]),
        hybrid_offload_bytes=int(ft["hybrid_offload_bytes"]),
        future_cold_bytes=int(ft["future_cold_bytes"]),
        rationale=str(ft.get("rationale", "")),
    )


def format_scan_markdown(
    hf_result: dict[str, Any] | None,
    gh_result: dict[str, Any] | None,
) -> str:
    """Render scan results as crisp Markdown with never-truncated repo IDs."""
    lines: list[str] = ["# Model Archive Scout Report", ""]

    if hf_result is not None:
        lines.append(
            f"- **Scanned (UTC):** `{hf_result['scanned_at']}` (window >= `{hf_result['window_since']}`)"
        )
        lines.append(
            f"- **Hugging Face candidates:** {hf_result['resolved']} resolved of {hf_result['discovered']} discovered "
            f"(cap={hf_result['cap']}, errors={len(hf_result['errors'])})"
        )
        if hf_result.get("headroom_bytes") is not None:
            lines.append(
                f"- **Archive headroom (largest tier):** {hf_result['headroom_bytes'] / GB:.1f} GB"
            )
        lines.append("")

        cur_tier = None
        for r in hf_result["rows"]:
            if r["tier"] != cur_tier:
                cur_tier = r["tier"]
                lines.append(f"## HF: {cur_tier.upper()}")
                lines.append("")
                lines.append("| Repo ID | Risk | Fit | License | Likes | Details |")
                lines.append("| --- | --- | --- | --- | ---: | --- |")
            reasons = "; ".join((r.get("risk") or {}).get("reasons", [])[:2])
            risk_col = f"**{r['risk']['level']}** ({reasons})" if reasons else r["risk"]["level"]
            tag = "" if r.get("is_recent") else " [trending]"
            # Never truncate repo IDs!
            lines.append(
                f"| `{r['id']}` | {risk_col} | {r['fit']} | {r['lic_tier']} | {r['likes']} | {r['detail']}{tag} |"
            )
        if not hf_result["rows"]:
            lines.append("_No new Hugging Face candidates matched the filter window._")
        lines.append("")

        if hf_result.get("truncated"):
            lines.append(
                f"> **INCOMPLETE:** `--max-resolve {hf_result['cap']}` cut "
                f"{hf_result['discovered'] - hf_result['cap']} candidates. Raise `--max-resolve` or narrow `--days`."
            )
            lines.append("")

    if gh_result is not None:
        lines.append("## GitHub AI Stack (Unmirrored / Tracked)")
        lines.append("")
        lines.append(
            f"- **Tracked:** {gh_result['total_tracked']} repos | "
            f"**Already mirrored:** {gh_result['already_mirrored']} | "
            f"**Actionable:** {gh_result['candidates']}"
        )
        lines.append("")
        if gh_result["rows"]:
            lines.append("| Repository | Risk | Category | Stars | Pushed | Role |")
            lines.append("| --- | --- | --- | ---: | --- | --- |")
            for r in gh_result["rows"]:
                stars = r["stars"] if r.get("stars") is not None else "-"
                pushed = r.get("pushed_at") or "-"
                reasons = "; ".join((r.get("risk") or {}).get("reasons", [])[:1])
                risk_col = f"**{r['risk']['level']}** ({reasons})" if reasons else r["risk"]["level"]
                lines.append(
                    f"| `{r['repo']}` | {risk_col} | {r['category']} | {stars} | {pushed} | {r['role']} |"
                )
        else:
            lines.append("_All tracked GitHub repositories are already in your local mirror manifest._")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def cmd_init(args: argparse.Namespace) -> int:
    cfg, saved_path, hf_manifest, gh_manifest = run_init(
        config_path=args.config,
        non_interactive=args.non_interactive,
        archive_root=args.archive_root,
        budget_gb=args.budget_gb,
        reserve_gb=args.reserve_gb,
        clean_gpu_gb=args.clean_gpu_gb,
        hybrid_gb=args.hybrid_gb,
        future_hardware_gb=args.future_hardware_gb,
        categories=args.categories.split(",") if args.categories else None,
        purposes=args.purposes.split(",") if args.purposes else None,
        exclude_hints=args.exclude.split(",") if args.exclude else None,
    )
    if args.json:
        print(
            json.dumps(
                {
                    "config_path": str(saved_path),
                    "hf_manifest": str(hf_manifest),
                    "github_manifest": str(gh_manifest),
                    "config": cfg.to_dict(),
                },
                indent=2,
            )
        )
    else:
        print(f"\nSaved config     : {saved_path}")
        print(f"Archive root     : {cfg.archive_root}")
        print(f"Capacity budget  : {cfg.capacity_limit_bytes / GB:.1f} GB (reserve: {cfg.disk_reserve_bytes / GB:.1f} GB)")
        print(f"HF manifest      : {hf_manifest}")
        print(f"GitHub manifest  : {gh_manifest}")
        print("Next step        : model-archive-scout scan --days 3")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    hw = detect_hardware()
    payload: dict[str, Any] = {
        "version": __version__,
        "config_path": str(resolve_config_path(args.config)),
        "configured": cfg is not None,
        "hardware": hw.to_dict(),
    }
    if cfg:
        manifests = [Path(p) for p in cfg.hf_manifests]
        owned, errs = load_owned_repos(manifests)
        headroom = archive_headroom(manifests)
        root = Path(cfg.archive_root)
        disk_free = shutil.disk_usage(root).free if root.exists() else None
        payload["archive"] = {
            "root": cfg.archive_root,
            "capacity_limit_bytes": cfg.capacity_limit_bytes,
            "headroom_bytes": headroom,
            "disk_free_bytes": disk_free,
            "hf_repos_archived": len(owned),
            "manifest_errors": errs,
        }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"model-archive-scout v{__version__}")
    print(f"Hardware: {hw.os_name}/{hw.arch}, {hw.ram_gb:.1f} GB RAM, {len(hw.gpus)} GPU(s)")
    if not cfg:
        print("Status  : Not initialized. Run `model-archive-scout init`.")
        return 0
    arch = payload["archive"]
    print(f"Config  : {payload['config_path']}")
    print(f"Root    : {arch['root']}")
    print(f"Budget  : {arch['capacity_limit_bytes'] / GB:.1f} GB")
    if arch["headroom_bytes"] is not None:
        print(f"Headroom: {arch['headroom_bytes'] / GB:.1f} GB (manifest)")
    if arch["disk_free_bytes"] is not None:
        print(f"DiskFree: {arch['disk_free_bytes'] / GB:.1f} GB (live df)")
    print(f"Archived: {arch['hf_repos_archived']} Hugging Face repos")
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    manifests = (
        [Path(p) for p in args.archive_manifest]
        if args.archive_manifest
        else ([Path(p) for p in cfg.hf_manifests] if cfg else [])
    )
    gh_manifest = (
        Path(args.github_manifest)
        if args.github_manifest
        else (Path(cfg.github_manifest) if cfg and cfg.github_manifest else None)
    )
    thresholds = _thresholds_from_cfg(cfg)

    hf_result = None
    if not args.github_only:
        include_datasets = not args.no_datasets and (
            cfg is None or "datasets" in cfg.categories
        )
        hf_result = run_hf_scan(
            manifests=manifests,
            days=args.days,
            min_likes=args.min_likes,
            max_resolve=args.max_resolve,
            thresholds=thresholds,
            notable_extra=set(cfg.notable_orgs_extra) if cfg else None,
            exclude_hints=cfg.exclude_hints if cfg else None,
            exclude_orgs=set(cfg.exclude_orgs) if cfg else None,
            exclude_repos=set(cfg.exclude_repos) if cfg else None,
            include_datasets=include_datasets,
            probe_gated=args.probe_gated,
            prioritize_high_risk=cfg.prioritize_high_risk if cfg else True,
        )

    gh_result = None
    if not args.hf_only and (cfg is None or "github-runtimes" in cfg.categories):
        gh_result = scan_github_stack(
            manifest_path=gh_manifest,
            include_mirrored=args.include_mirrored,
            fetch_live=not args.offline_github,
        )

    if args.pin_out and hf_result is not None:
        tiers = set(args.pin_tier.split(","))
        root = Path(cfg.archive_root) / "hf" if cfg else Path.home() / "model-archive" / "hf"
        cap = cfg.capacity_limit_bytes if cfg else 500 * GB
        pin_doc, skipped = build_hf_pin_manifest(
            hf_result["rows"],
            tiers=tiers,
            archive_root=root,
            capacity_limit_bytes=cap,
        )
        atomic_write_json(Path(args.pin_out), pin_doc)
        print(
            f"Wrote {len(pin_doc['models'])} pinned HF entries -> {args.pin_out}"
            + (f" ({skipped} skipped: unresolved/no-SHA)" if skipped else ""),
            file=sys.stderr,
        )

    if args.github_pin_out and gh_result is not None:
        root = Path(cfg.archive_root) / "github" if cfg else Path.home() / "model-archive" / "github"
        gh_doc = build_github_pin_manifest(gh_result["rows"], archive_root=root)
        atomic_write_json(Path(args.github_pin_out), gh_doc)
        print(
            f"Wrote {len(gh_doc['repos'])} pinned GitHub entries -> {args.github_pin_out}",
            file=sys.stderr,
        )

    if args.json:
        output_text = json.dumps({"hf": hf_result, "github": gh_result}, indent=2) + "\n"
    else:
        output_text = format_scan_markdown(hf_result, gh_result)

    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text, encoding="utf-8")
    else:
        sys.stdout.write(output_text)

    incomplete = bool(hf_result and hf_result.get("incomplete"))
    return 3 if incomplete else 0


def cmd_pin(args: argparse.Namespace) -> int:
    """Create a pinned manifest from a previous JSON scan file or direct GitHub stack."""
    cfg = load_config(args.config)
    scan_data = json.loads(Path(args.from_scan).read_text(encoding="utf-8"))
    out_path = Path(args.out)

    if args.kind == "github":
        gh = scan_data.get("github") or scan_data
        root = Path(cfg.archive_root) / "github" if cfg else Path.home() / "model-archive" / "github"
        tiers = set(args.tier.split(",")) if args.tier else None
        doc = build_github_pin_manifest(gh.get("rows", []), archive_root=root, tiers=tiers)
        atomic_write_json(out_path, doc)
        print(f"Pinned {len(doc['repos'])} GitHub repos -> {out_path}")
        return 0

    hf = scan_data.get("hf") or scan_data
    root = Path(cfg.archive_root) / "hf" if cfg else Path.home() / "model-archive" / "hf"
    cap = cfg.capacity_limit_bytes if cfg else 500 * GB
    tiers = set((args.tier or "grab-now-high-risk,no-regret").split(","))
    doc, skipped = build_hf_pin_manifest(
        hf.get("rows", []),
        tiers=tiers,
        archive_root=root,
        capacity_limit_bytes=cap,
    )
    atomic_write_json(out_path, doc)
    print(
        f"Pinned {len(doc['models'])} HF entries ({doc['expected_total_bytes'] / GB:.2f} GB) -> {out_path}"
        + (f" ({skipped} skipped)" if skipped else "")
    )
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    is_github = args.kind == "github" or ("repos" in manifest and "models" not in manifest)

    if is_github:
        canonical = (
            Path(cfg.github_manifest)
            if cfg and cfg.github_manifest and not args.no_merge
            else None
        )
        res = pull_github_manifest(
            manifest_path,
            archive_root=Path(args.archive_root) if args.archive_root else None,
            canonical_manifest=canonical,
            skip_releases=args.skip_releases,
        )
        print(json.dumps(res, indent=2))
        return 1 if res["failed"] else 0

    canonical = (
        Path(cfg.hf_manifests[0])
        if cfg and cfg.hf_manifests and not args.no_merge
        else None
    )
    reserve = cfg.disk_reserve_bytes if cfg else 50 * GB
    res = pull_hf_manifest(
        manifest_path,
        archive_root=Path(args.archive_root) if args.archive_root else None,
        canonical_manifest=canonical,
        disk_reserve_bytes=reserve,
        max_attempts=args.max_attempts,
        max_workers=args.max_workers,
        verify_only=args.verify_only,
    )
    print(json.dumps(res, indent=2))
    return 1 if res["failed"] else 0


def cmd_verify(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.archive_root:
        root = Path(args.archive_root)
    elif cfg:
        root = Path(cfg.archive_root) / "hf"
    else:
        raise SystemExit("Specify --archive-root or run `model-archive-scout init` first.")
    res = verify_hf_archive(root)
    print(json.dumps(res, indent=2))
    return 1 if res["failed"] else 0


def cmd_schedule(args: argparse.Namespace) -> int:
    target = args.target or detect_default_scheduler()
    exe = shutil.which("model-archive-scout") or "model-archive-scout"
    cfg_path = args.config

    if target == "cron":
        text = render_cron(cadence=args.cadence, command=f"{exe} scan --days {7 if args.cadence == 'weekly' else 2}")
        print(text)
        return 0

    if target == "systemd":
        service, timer = render_systemd_units(
            cadence=args.cadence, executable=exe, config_path=cfg_path
        )
        if args.install:
            unit_dir = Path.home() / ".config" / "systemd" / "user"
            unit_dir.mkdir(parents=True, exist_ok=True)
            (unit_dir / "model-archive-scout.service").write_text(service, encoding="utf-8")
            (unit_dir / "model-archive-scout.timer").write_text(timer, encoding="utf-8")
            print(f"Installed systemd user units in {unit_dir}")
            print("Enable with: systemctl --user daemon-reload && systemctl --user enable --now model-archive-scout.timer")
        else:
            print("# ~/.config/systemd/user/model-archive-scout.service")
            print(service)
            print("# ~/.config/systemd/user/model-archive-scout.timer")
            print(timer)
        return 0

    if target == "launchd":
        plist = render_launchd_plist(
            cadence=args.cadence, executable=exe, config_path=cfg_path
        )
        if args.install:
            dest = Path.home() / "Library" / "LaunchAgents" / "com.model-archive-scout.scan.plist"
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(plist, encoding="utf-8")
            print(f"Installed launchd agent: {dest}")
            print(f"Load with: launchctl load -w {dest}")
        else:
            print(plist)
        return 0

    raise SystemExit(f"Unsupported scheduler target: {target}")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="model-archive-scout",
        description="Hardware-aware Hugging Face & GitHub AI archive scout with takedown-risk prioritization.",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--config", type=Path, default=None, help="Path to config.json")
    sub = ap.add_subparsers(dest="command", required=True)

    # init
    p_init = sub.add_parser("init", help="Detect hardware and configure your local archive")
    p_init.add_argument("--non-interactive", action="store_true", help="Use auto-detected defaults/flags without prompts")
    p_init.add_argument("--archive-root", help="Directory where archive snapshots and mirrors live")
    p_init.add_argument("--budget-gb", type=int, help="Hard archive disk budget in GB")
    p_init.add_argument("--reserve-gb", type=int, help="Minimum free-space safety margin in GB")
    p_init.add_argument("--clean-gpu-gb", type=int, help="Override clean-GPU fit threshold in GB")
    p_init.add_argument("--hybrid-gb", type=int, help="Override hybrid CPU/GPU offload threshold in GB")
    p_init.add_argument("--future-hardware-gb", type=int, help="Override cold/future-hardware ceiling in GB")
    p_init.add_argument("--categories", help=f"Comma-separated categories ({','.join(ALL_CATEGORIES)})")
    p_init.add_argument("--purposes", help=f"Comma-separated archive goals ({','.join(ALL_PURPOSES)})")
    p_init.add_argument("--exclude", help="Comma-separated exclusion keywords")
    p_init.add_argument("--json", action="store_true", help="Emit JSON summary")
    p_init.set_defaults(func=cmd_init)

    # status
    p_status = sub.add_parser("status", help="Show detected hardware, budget, and archive headroom")
    p_status.add_argument("--json", action="store_true")
    p_status.set_defaults(func=cmd_status)

    # scan
    p_scan = sub.add_parser("scan", help="Scout Hugging Face and GitHub for new/high-risk items")
    p_scan.add_argument("--archive-manifest", action="append", help="HF archive manifest path (repeatable)")
    p_scan.add_argument("--github-manifest", help="GitHub mirror manifest path")
    p_scan.add_argument("--days", type=int, default=3, help="Recency window in days (default: 3)")
    p_scan.add_argument("--min-likes", type=int, default=25, help="Minimum likes for trending non-notable repos")
    p_scan.add_argument("--max-resolve", type=int, default=40, help="Max HF repos to fetch file trees for")
    p_scan.add_argument("--probe-gated", action="store_true", help="Run Range: bytes=0-0 payload probe on HF repos")
    p_scan.add_argument("--no-datasets", action="store_true", help="Skip Hugging Face datasets")
    p_scan.add_argument("--hf-only", action="store_true", help="Scan Hugging Face only")
    p_scan.add_argument("--github-only", action="store_true", help="Scan GitHub AI stack only")
    p_scan.add_argument("--include-mirrored", action="store_true", help="Include already-mirrored GitHub repos")
    p_scan.add_argument("--offline-github", action="store_true", help="Skip live GitHub API calls")
    p_scan.add_argument("--pin-tier", default="grab-now-high-risk,no-regret", help="Comma-separated HF tiers to pin when --pin-out is set")
    p_scan.add_argument("--pin-out", help="Write SHA-pinned HF manifest to PATH")
    p_scan.add_argument("--github-pin-out", help="Write GitHub mirror manifest to PATH")
    p_scan.add_argument("--out", help="Write report output to PATH instead of stdout")
    p_scan.add_argument("--json", action="store_true", help="Emit JSON output")
    p_scan.set_defaults(func=cmd_scan)

    # pin
    p_pin = sub.add_parser("pin", help="Generate a SHA-pinned manifest from a saved JSON scan")
    p_pin.add_argument("--from-scan", required=True, help="Path to JSON output from `scan --json`")
    p_pin.add_argument("--kind", choices=["hf", "github"], default="hf")
    p_pin.add_argument("--tier", help="Comma-separated tiers to include")
    p_pin.add_argument("--out", required=True, help="Output pending manifest path")
    p_pin.set_defaults(func=cmd_pin)

    # pull
    p_pull = sub.add_parser("pull", help="Download and SHA-256 verify a pinned HF or GitHub manifest")
    p_pull.add_argument("manifest", help="Path to pending HF or GitHub manifest JSON")
    p_pull.add_argument("--kind", choices=["auto", "hf", "github"], default="auto")
    p_pull.add_argument("--archive-root", help="Override archive_root from manifest")
    p_pull.add_argument("--max-attempts", type=int, default=3, help="Retry attempts per HF snapshot")
    p_pull.add_argument("--max-workers", type=int, default=4, help="Parallel HF download workers")
    p_pull.add_argument("--verify-only", action="store_true", help="Verify existing snapshots without downloading")
    p_pull.add_argument("--skip-releases", action="store_true", help="Skip GitHub release binary assets")
    p_pull.add_argument("--no-merge", action="store_true", help="Do not merge into canonical manifest")
    p_pull.set_defaults(func=cmd_pull)

    # verify
    p_ver = sub.add_parser("verify", help="Re-hash archived snapshots against stored SHA-256 receipts")
    p_ver.add_argument("--archive-root", help="Path to HF archive root containing snapshots/ and checksums/")
    p_ver.set_defaults(func=cmd_verify)

    # schedule
    p_sched = sub.add_parser("schedule", help="Generate cron, systemd --user, or macOS launchd scan schedules")
    p_sched.add_argument("--target", choices=["cron", "systemd", "launchd"], help="Scheduler format (auto-detected if omitted)")
    p_sched.add_argument("--cadence", choices=["daily", "weekly"], default="weekly")
    p_sched.add_argument("--install", action="store_true", help="Write unit/plist directly into user directory")
    p_sched.set_defaults(func=cmd_schedule)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

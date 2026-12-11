"""Generate ready-to-install periodic scan schedules for cron, systemd --user, and macOS launchd."""

from __future__ import annotations

import platform
import shutil
from pathlib import Path


def detect_default_scheduler() -> str:
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        return "launchd"
    if shutil.which("systemctl"):
        return "systemd"
    return "cron"


def render_cron(
    *,
    cadence: str = "weekly",
    command: str = "model-archive-scout scan --days 7",
    log_path: str = "$HOME/.local/state/model-archive-scout/scan.log",
) -> str:
    expr = "0 9 * * *" if cadence == "daily" else "0 9 * * 1"
    return (
        f"# model-archive-scout ({cadence} periodic scan)\n"
        f"{expr} mkdir -p $(dirname \"{log_path}\") && {command} >> \"{log_path}\" 2>&1\n"
    )


def render_systemd_units(
    *,
    cadence: str = "weekly",
    executable: str = "model-archive-scout",
    days: int | None = None,
    config_path: Path | None = None,
) -> tuple[str, str]:
    win = days if days is not None else (2 if cadence == "daily" else 7)
    cfg_arg = f" --config {config_path}" if config_path else ""
    on_calendar = "daily" if cadence == "daily" else "Mon *-*-* 09:00:00"

    service = (
        "[Unit]\n"
        "Description=Model Archive Scout periodic HF + GitHub scan\n"
        "After=network-online.target\n\n"
        "[Service]\n"
        "Type=oneshot\n"
        f"ExecStart={executable}{cfg_arg} scan --days {win} --out %h/.local/state/model-archive-scout/latest-scan.md\n"
        "StandardOutput=journal\n"
        "StandardError=journal\n"
    )
    timer = (
        "[Unit]\n"
        f"Description=Run Model Archive Scout ({cadence})\n\n"
        "[Timer]\n"
        f"OnCalendar={on_calendar}\n"
        "Persistent=true\n"
        "RandomizedDelaySec=15m\n\n"
        "[Install]\n"
        "WantedBy=timers.target\n"
    )
    return service, timer


def render_launchd_plist(
    *,
    cadence: str = "weekly",
    executable: str = "/usr/local/bin/model-archive-scout",
    days: int | None = None,
    config_path: Path | None = None,
    label: str = "com.model-archive-scout.scan",
) -> str:
    win = days if days is not None else (2 if cadence == "daily" else 7)
    args = [executable]
    if config_path:
        args.extend(["--config", str(config_path)])
    args.extend(["scan", "--days", str(win)])

    args_xml = "\n".join(f"        <string>{a}</string>" for a in args)
    if cadence == "daily":
        cal_xml = (
            "        <key>Hour</key>\n"
            "        <integer>9</integer>\n"
            "        <key>Minute</key>\n"
            "        <integer>0</integer>"
        )
    else:
        cal_xml = (
            "        <key>Weekday</key>\n"
            "        <integer>1</integer>\n"
            "        <key>Hour</key>\n"
            "        <integer>9</integer>\n"
            "        <key>Minute</key>\n"
            "        <integer>0</integer>"
        )

    return f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>{label}</string>
    <key>ProgramArguments</key>
    <array>
{args_xml}
    </array>
    <key>StartCalendarInterval</key>
    <dict>
{cal_xml}
    </dict>
    <key>StandardOutPath</key>
    <string>/tmp/model-archive-scout.out.log</string>
    <key>StandardErrorPath</key>
    <string>/tmp/model-archive-scout.err.log</string>
</dict>
</plist>
"""

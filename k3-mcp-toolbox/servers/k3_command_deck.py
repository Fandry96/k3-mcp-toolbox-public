#!/usr/bin/env python3
"""
K3 Command Deck — MCP App Server

Provides an interactive MCP App (`ui://k3-deck/app.html`) combining:
1. PR Fleet Radar: batched GraphQL status across open PRs, CI check rollups,
   unresolved review threads, behind-nx2 detection, and latest non-author comments.
2. RTX 5080 & Local Stack: NVIDIA VRAM vs. 14.2 GB WDDM budget, host CPU/RAM/disk
   telemetry, local service port probes, allowlisted port freeing, and zombie reaping.
"""

from __future__ import annotations

from datetime import datetime, timezone
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent

APP_URI = "ui://k3-deck/app.html"
DEFAULT_HTML_PATH = Path(__file__).resolve().parent.parent / "assets" / "k3_command_deck.html"
ALLOWED_FREE_PORTS = frozenset({3000, 5173, 8080, 8081, 8082, 8188})
WDDM_VRAM_BUDGET_MIB = 14540.8  # 14.2 GiB usable WDDM ceiling on RTX 5080
WDDM_VRAM_BUDGET_GB = 14.2
MAX_COMMENT_CHARS = 400

_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_AUTHOR_RE = re.compile(r"^[A-Za-z0-9_-]+$")

CURRENT_PID = os.getpid()

_PR_GRAPHQL_QUERY = """
query($owner: String!, $name: String!, $searchQuery: String!) {
  repository(owner: $owner, name: $name) {
    ref(qualifiedName: "refs/heads/nx2") {
      target { oid }
    }
  }
  search(query: $searchQuery, type: ISSUE, first: 25) {
    nodes {
      ... on PullRequest {
        number
        title
        url
        isDraft
        mergeable
        baseRefName
        baseRefOid
        headRefName
        headRefOid
        updatedAt
        reviewDecision
        commits(last: 1) {
          nodes {
            commit {
              statusCheckRollup {
                state
                contexts(first: 50) {
                  nodes {
                    ... on CheckRun { name status conclusion }
                    ... on StatusContext { context state }
                  }
                }
              }
            }
          }
        }
        reviewThreads(first: 50) {
          nodes { isResolved }
        }
        comments(last: 15) {
          nodes {
            author { login }
            body
            createdAt
            url
          }
        }
      }
    }
  }
}
""".strip()

_LOCAL_SERVICES = (
    (8080, "llama-server"),
    (8081, "Vision"),
    (8082, "MRL"),
    (8188, "ComfyUI"),
    (18789, "OpenClaw"),
)

_FAIL_CONCLUSIONS = frozenset(
    {"FAILURE", "TIMED_OUT", "CANCELLED", "ACTION_REQUIRED", "STARTUP_FAILURE", "STALE"}
)
_PASS_CONCLUSIONS = frozenset({"SUCCESS", "NEUTRAL", "SKIPPED"})

mcp = FastMCP("k3-command-deck")
mcp._mcp_server.version = "1.0.0"

_OPEN_META = {
    "ui": {"resourceUri": APP_URI},
    "com.google.antigravity/ui": {
        "entrypoints": [
            {"type": "aux_pane", "title": "K3 Command Deck"},
            {"type": "global", "title": "K3 Command Deck"},
        ]
    },
}
_APP_ONLY_META = {"ui": {"visibility": ["app"]}}


def _truncate(text: str | None, limit: int = MAX_COMMENT_CHARS) -> str:
    """Truncate text to at most `limit` characters."""
    if not text:
        return ""
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 3)].rstrip() + "..."


def _run_powershell(command: str, timeout: int = 10) -> str:
    """Execute a PowerShell command with UTF-8 encoding and error capture."""
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return proc.stdout.strip()
    except subprocess.TimeoutExpired:
        return f"Error: PowerShell command timed out ({timeout}s)."
    except Exception as exc:
        return f"Error executing PowerShell: {exc}"


def _tcp_probe(port: int, timeout: float = 0.3) -> bool:
    """Return True if 127.0.0.1:<port> accepts a TCP connection within timeout."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def parse_pr_graphql_payload(payload: dict[str, Any], author: str) -> dict[str, Any]:
    """Parse batched GitHub GraphQL PR payload into compact K3 Command Deck records."""
    if not isinstance(payload, dict):
        return {"nx2BaseSha": None, "prs": [], "prError": "Malformed GraphQL payload."}

    errors = payload.get("errors")
    data = payload.get("data")
    if data is None and "repository" not in payload and "search" not in payload:
        msg = "GraphQL returned no data."
        if isinstance(errors, list) and errors:
            first_msg = errors[0].get("message") if isinstance(errors[0], dict) else str(errors[0])
            msg = _truncate(str(first_msg), 300) or msg
        return {"nx2BaseSha": None, "prs": [], "prError": msg}

    root = data if isinstance(data, dict) else payload
    repo_obj = root.get("repository") or {}
    ref_obj = repo_obj.get("ref") or {}
    target_obj = ref_obj.get("target") or {}
    nx2_base_sha: str | None = target_obj.get("oid")

    search_obj = root.get("search") or {}
    raw_nodes = search_obj.get("nodes") or []
    author_lower = author.lower()

    prs: list[dict[str, Any]] = []
    for node in raw_nodes:
        if not isinstance(node, dict) or "number" not in node:
            continue

        commits_nodes = (node.get("commits") or {}).get("nodes") or []
        rollup = None
        if commits_nodes and isinstance(commits_nodes[-1], dict):
            commit_obj = commits_nodes[-1].get("commit") or {}
            rollup = commit_obj.get("statusCheckRollup")

        rollup_state: str | None = rollup.get("state") if isinstance(rollup, dict) else None
        contexts = ((rollup or {}).get("contexts") or {}).get("nodes") or []

        ci_pass = 0
        ci_fail = 0
        ci_pending = 0
        for ctx in contexts:
            if not isinstance(ctx, dict):
                continue
            if "status" in ctx or "conclusion" in ctx:
                status = (ctx.get("status") or "").upper()
                conclusion = (ctx.get("conclusion") or "").upper()
                if status != "COMPLETED":
                    ci_pending += 1
                elif conclusion in _FAIL_CONCLUSIONS:
                    ci_fail += 1
                elif conclusion in _PASS_CONCLUSIONS:
                    ci_pass += 1
                else:
                    ci_pending += 1
            elif "state" in ctx:
                state = (ctx.get("state") or "").upper()
                if state in {"FAILURE", "ERROR"}:
                    ci_fail += 1
                elif state == "SUCCESS":
                    ci_pass += 1
                else:
                    ci_pending += 1

        threads = (node.get("reviewThreads") or {}).get("nodes") or []
        unresolved_threads = sum(
            1 for t in threads if isinstance(t, dict) and t.get("isResolved") is False
        )

        base_ref_name = node.get("baseRefName") or ""
        base_ref_oid = node.get("baseRefOid") or ""
        behind_nx2 = bool(
            base_ref_name == "nx2"
            and nx2_base_sha
            and base_ref_oid
            and base_ref_oid != nx2_base_sha
        )

        comments = (node.get("comments") or {}).get("nodes") or []
        other_comments = [
            c
            for c in comments
            if isinstance(c, dict)
            and ((c.get("author") or {}).get("login") or "").lower() != author_lower
        ]
        latest_other_comment = None
        if other_comments:
            latest_raw = max(
                other_comments,
                key=lambda c: str(c.get("createdAt") or ""),
            )
            latest_other_comment = {
                "author": ((latest_raw.get("author") or {}).get("login") or "unknown"),
                "body": _truncate(latest_raw.get("body"), MAX_COMMENT_CHARS),
                "createdAt": latest_raw.get("createdAt"),
                "url": latest_raw.get("url"),
            }

        mergeable = node.get("mergeable") or "UNKNOWN"
        is_draft = bool(node.get("isDraft"))
        review_decision = node.get("reviewDecision")
        has_fail = ci_fail > 0 or (rollup_state or "").upper() in {"FAILURE", "ERROR"}
        has_unresolved = unresolved_threads > 0
        has_conflict_or_behind = behind_nx2 or mergeable == "CONFLICTING"
        is_ready = (
            not is_draft
            and not has_fail
            and not has_unresolved
            and not has_conflict_or_behind
            and review_decision != "CHANGES_REQUESTED"
        )

        prs.append(
            {
                "number": node.get("number"),
                "title": node.get("title") or "",
                "url": node.get("url") or "",
                "isDraft": is_draft,
                "mergeable": mergeable,
                "baseRefName": base_ref_name,
                "baseRefOid": base_ref_oid,
                "headRefName": node.get("headRefName") or "",
                "headRefOid": node.get("headRefOid") or "",
                "updatedAt": node.get("updatedAt"),
                "reviewDecision": review_decision,
                "rollupState": rollup_state,
                "ciPass": ci_pass,
                "ciFail": ci_fail,
                "ciPending": ci_pending,
                "unresolvedThreads": unresolved_threads,
                "behindNx2": behind_nx2,
                "latestOtherComment": latest_other_comment,
                "flags": {
                    "failing": has_fail,
                    "unresolved": has_unresolved,
                    "behindOrConflict": has_conflict_or_behind,
                    "ready": is_ready,
                },
            }
        )

    pr_error = None
    if isinstance(errors, list) and errors and not prs:
        first_msg = errors[0].get("message") if isinstance(errors[0], dict) else str(errors[0])
        pr_error = _truncate(str(first_msg), 300)

    return {"nx2BaseSha": nx2_base_sha, "prs": prs, "prError": pr_error}


def fetch_pr_fleet(repo: str = "zortos293/Lichii", author: str = "Fandry96") -> dict[str, Any]:
    """Fetch open PR fleet status via a single batched `gh api graphql` call."""
    if not _REPO_RE.fullmatch(repo or ""):
        return {"nx2BaseSha": None, "prs": [], "prError": f"Invalid repo format: {repo!r}"}
    if not _AUTHOR_RE.fullmatch(author or ""):
        return {"nx2BaseSha": None, "prs": [], "prError": f"Invalid author format: {author!r}"}

    owner, name = repo.split("/", 1)
    search_query = f"repo:{repo} is:pr is:open author:{author}"
    cmd = [
        "gh",
        "api",
        "graphql",
        "-f",
        f"query={_PR_GRAPHQL_QUERY}",
        "-f",
        f"owner={owner}",
        "-f",
        f"name={name}",
        "-f",
        f"searchQuery={search_query}",
    ]

    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
        )
    except FileNotFoundError:
        return {"nx2BaseSha": None, "prs": [], "prError": "gh CLI not found in PATH."}
    except subprocess.TimeoutExpired:
        return {"nx2BaseSha": None, "prs": [], "prError": "gh api graphql timed out (20s)."}
    except Exception as exc:
        return {"nx2BaseSha": None, "prs": [], "prError": _truncate(str(exc), 300)}

    if proc.returncode != 0:
        err_msg = _truncate(proc.stderr or proc.stdout or f"gh exited with {proc.returncode}", 300)
        return {"nx2BaseSha": None, "prs": [], "prError": err_msg}

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return {
            "nx2BaseSha": None,
            "prs": [],
            "prError": _truncate(f"Invalid JSON from gh: {exc}", 300),
        }

    return parse_pr_graphql_payload(payload, author)


def collect_gpu_telemetry() -> dict[str, Any]:
    """Query local NVIDIA GPU via nvidia-smi and compute WDDM 14.2 GB budget ratio."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.total,temperature.gpu,power.draw,power.limit,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or f"nvidia-smi exited {proc.returncode}")

        first_line = next((line.strip() for line in proc.stdout.splitlines() if line.strip()), "")
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 7:
            raise ValueError(f"Unexpected nvidia-smi CSV output: {first_line!r}")

        def _f(val: str) -> float:
            try:
                return float(val)
            except ValueError:
                return 0.0

        used_mib = _f(parts[1])
        total_mib = _f(parts[2])
        wddm_ratio = round(used_mib / WDDM_VRAM_BUDGET_MIB, 4) if WDDM_VRAM_BUDGET_MIB else 0.0
        return {
            "available": True,
            "name": parts[0],
            "memoryUsedMib": round(used_mib, 1),
            "memoryTotalMib": round(total_mib, 1),
            "memoryUsedGb": round(used_mib / 1024.0, 2),
            "memoryTotalGb": round(total_mib / 1024.0, 2),
            "wddmBudgetMib": WDDM_VRAM_BUDGET_MIB,
            "wddmBudgetGb": WDDM_VRAM_BUDGET_GB,
            "wddmUsedRatio": wddm_ratio,
            "wddmUsedPct": round(wddm_ratio * 100.0, 1),
            "temperatureC": round(_f(parts[3]), 1),
            "powerDrawW": round(_f(parts[4]), 1),
            "powerLimitW": round(_f(parts[5]), 1),
            "utilizationPct": round(_f(parts[6]), 1),
        }
    except Exception as exc:
        return {
            "available": False,
            "wddmBudgetMib": WDDM_VRAM_BUDGET_MIB,
            "wddmBudgetGb": WDDM_VRAM_BUDGET_GB,
            "error": _truncate(str(exc), 200),
        }


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("sullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _FileTime(ctypes.Structure):
    _fields_ = [
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    ]


def _sample_windows_cpu_pct(interval_s: float = 0.15) -> float:
    """Measure total Windows CPU utilization percentage via GetSystemTimes."""
    kernel32 = ctypes.windll.kernel32
    i1, k1, u1 = _FileTime(), _FileTime(), _FileTime()
    i2, k2, u2 = _FileTime(), _FileTime(), _FileTime()
    if not kernel32.GetSystemTimes(ctypes.byref(i1), ctypes.byref(k1), ctypes.byref(u1)):
        return 0.0
    time.sleep(interval_s)
    if not kernel32.GetSystemTimes(ctypes.byref(i2), ctypes.byref(k2), ctypes.byref(u2)):
        return 0.0

    def _to_int(ft: _FileTime) -> int:
        return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

    di = _to_int(i2) - _to_int(i1)
    dk = _to_int(k2) - _to_int(k1)
    du = _to_int(u2) - _to_int(u1)
    total = dk + du
    if total <= 0:
        return 0.0
    return round(max(0.0, min(100.0, ((total - di) / total) * 100.0)), 1)


def collect_host_telemetry() -> dict[str, Any]:
    """Collect Windows CPU %, RAM, C: disk space, and python/node/pwsh process counts."""
    try:
        ms = _MemoryStatusEx()
        ms.dwLength = ctypes.sizeof(ms)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
            raise OSError("GlobalMemoryStatusEx failed")

        gib = 1024.0 ** 3
        total_ram = ms.ullTotalPhys / gib
        free_ram = ms.ullAvailPhys / gib
        used_ram = max(0.0, total_ram - free_ram)
        ram_pct = round((used_ram / total_ram) * 100.0, 1) if total_ram else 0.0

        disk = shutil.disk_usage("C:\\")
        disk_total = disk.total / gib
        disk_free = disk.free / gib
        disk_used = max(0.0, disk_total - disk_free)
        disk_pct = round((disk_used / disk_total) * 100.0, 1) if disk_total else 0.0

        cpu_pct = _sample_windows_cpu_pct()

        py_count = 0
        node_count = 0
        pwsh_count = 0
        ps_cmd = (
            "[PSCustomObject]@{ "
            "  Python_Count = @(Get-Process python -ErrorAction SilentlyContinue).Count; "
            "  Node_Count = @(Get-Process node -ErrorAction SilentlyContinue).Count; "
            "  PowerShell_Count = @(Get-Process pwsh,powershell -ErrorAction SilentlyContinue).Count "
            "} | ConvertTo-Json -Compress"
        )
        raw = _run_powershell(ps_cmd, timeout=5)
        if raw and not raw.startswith("Error"):
            try:
                counts = json.loads(raw)
                py_count = int(counts.get("Python_Count") or 0)
                node_count = int(counts.get("Node_Count") or 0)
                pwsh_count = int(counts.get("PowerShell_Count") or 0)
            except Exception:
                pass

        return {
            "available": True,
            "cpuPct": cpu_pct,
            "ramUsedGb": round(used_ram, 2),
            "ramTotalGb": round(total_ram, 2),
            "ramFreeGb": round(free_ram, 2),
            "ramPct": ram_pct,
            "diskFreeGb": round(disk_free, 1),
            "diskTotalGb": round(disk_total, 1),
            "diskUsedGb": round(disk_used, 1),
            "diskPct": disk_pct,
            "pythonCount": py_count,
            "nodeCount": node_count,
            "pwshCount": pwsh_count,
        }
    except Exception as exc:
        return {
            "available": False,
            "error": _truncate(str(exc), 200),
        }


def _probe_devtools_active_port() -> dict[str, Any]:
    """Check Chrome / Chrome Dev DevToolsActivePort files and TCP-probe line-1 port."""
    local_app_data = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        ("Chrome", Path(local_app_data) / "Google" / "Chrome" / "User Data" / "DevToolsActivePort"),
        (
            "Chrome Dev",
            Path(local_app_data) / "Google" / "Chrome Dev" / "User Data" / "DevToolsActivePort",
        ),
    ]
    if not local_app_data:
        return {
            "id": "devtools",
            "name": "Chrome DevTools",
            "port": None,
            "active": False,
            "freeable": False,
            "source": None,
        }

    stale_source: str | None = None
    stale_port: int | None = None
    for label, path in candidates:
        try:
            if not path.is_file():
                continue
            first_line = path.read_text(encoding="utf-8", errors="replace").splitlines()[0].strip()
            port = int(first_line)
            if 1 <= port <= 65535:
                if _tcp_probe(port, timeout=0.3):
                    return {
                        "id": "devtools",
                        "name": "Chrome DevTools",
                        "port": port,
                        "active": True,
                        "freeable": False,
                        "source": label,
                    }
                stale_source = label
                stale_port = port
        except Exception:
            continue

    return {
        "id": "devtools",
        "name": "Chrome DevTools",
        "port": stale_port,
        "active": False,
        "freeable": False,
        "source": stale_source,
    }


def probe_local_services() -> list[dict[str, Any]]:
    """Probe the 5 fixed local K3 service ports plus Chrome DevToolsActivePort."""
    services: list[dict[str, Any]] = []
    for port, name in _LOCAL_SERVICES:
        services.append(
            {
                "id": f"port-{port}",
                "name": name,
                "port": port,
                "active": _tcp_probe(port, timeout=0.3),
                "freeable": port in ALLOWED_FREE_PORTS,
            }
        )
    services.append(_probe_devtools_active_port())
    return services


def _collect_deck_snapshot(
    repo: str = "zortos293/Lichii",
    author: str = "Fandry96",
    tab: str = "prs",
) -> dict[str, Any]:
    """Collect a full compact snapshot for the K3 Command Deck UI."""
    norm_tab = tab if tab in {"prs", "stack"} else "prs"
    pr_data = fetch_pr_fleet(repo=repo, author=author)
    prs = pr_data["prs"]
    pr_summary = {
        "total": len(prs),
        "failingCi": sum(1 for p in prs if p["flags"]["failing"]),
        "unresolved": sum(1 for p in prs if p["flags"]["unresolved"]),
        "behindOrConflict": sum(1 for p in prs if p["flags"]["behindOrConflict"]),
        "ready": sum(1 for p in prs if p["flags"]["ready"]),
    }
    gpu = collect_gpu_telemetry()
    host = collect_host_telemetry()
    services = probe_local_services()

    return {
        "tab": norm_tab,
        "repo": repo,
        "author": author,
        "fetchedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "nx2BaseSha": pr_data.get("nx2BaseSha"),
        "prError": pr_data.get("prError"),
        "prSummary": pr_summary,
        "prs": prs,
        "gpu": gpu,
        "host": host,
        "services": services,
    }


def _format_snapshot_summary(snapshot: dict[str, Any]) -> str:
    """Render a concise text summary for the model alongside structuredContent."""
    s = snapshot["prSummary"]
    gpu = snapshot["gpu"]
    active_svcs = [svc["name"] for svc in snapshot["services"] if svc["active"]]
    gpu_str = (
        f"{gpu['memoryUsedGb']} / {gpu['wddmBudgetGb']} GB WDDM ({gpu['wddmUsedPct']}%)"
        if gpu.get("available")
        else f"unavailable ({gpu.get('error', 'n/a')})"
    )
    pr_part = (
        f"PRs ({snapshot['repo']} by {snapshot['author']}): {s['total']} open "
        f"[{s['failingCi']} failing CI, {s['unresolved']} unresolved, "
        f"{s['behindOrConflict']} behind/conflict, {s['ready']} ready]"
    )
    if snapshot.get("prError"):
        pr_part += f" | prError: {snapshot['prError']}"
    return (
        f"K3 Command Deck snapshot ({snapshot['fetchedAt']})\n"
        f"- {pr_part}\n"
        f"- GPU: {gpu_str}\n"
        f"- Active services ({len(active_svcs)}): {', '.join(active_svcs) or 'none'}"
    )


@mcp.resource(
    APP_URI,
    name="K3 Command Deck UI",
    mime_type="text/html;profile=mcp-app",
    meta={"ui": {"prefersBorder": False}},
)
def command_deck_ui() -> str:
    """Serve the bundled single-file K3 Command Deck HTML resource."""
    html_path = Path(os.environ.get("K3_DECK_HTML", str(DEFAULT_HTML_PATH)))
    return html_path.read_text(encoding="utf-8")


@mcp.tool(
    name="open_command_deck",
    title="K3 Command Deck",
    meta=_OPEN_META,
)
def open_command_deck(
    repo: str = "zortos293/Lichii",
    author: str = "Fandry96",
    tab: str = "prs",
) -> CallToolResult:
    """Open K3 Command Deck for PR Fleet Radar and RTX 5080 / local stack telemetry."""
    snapshot = _collect_deck_snapshot(repo=repo, author=author, tab=tab)
    return CallToolResult(
        content=[TextContent(type="text", text=_format_snapshot_summary(snapshot))],
        structuredContent=snapshot,
    )


@mcp.tool(name="app_refresh_deck", meta=_APP_ONLY_META)
def app_refresh_deck(
    repo: str = "zortos293/Lichii",
    author: str = "Fandry96",
    tab: str = "prs",
) -> CallToolResult:
    """Refresh PR Fleet Radar and local RTX 5080 / service telemetry for the UI."""
    snapshot = _collect_deck_snapshot(repo=repo, author=author, tab=tab)
    return CallToolResult(
        content=[TextContent(type="text", text=_format_snapshot_summary(snapshot))],
        structuredContent=snapshot,
    )


@mcp.tool(name="app_reap_zombies", meta=_APP_ONLY_META)
def app_reap_zombies() -> CallToolResult:
    """Reap orphaned chromedriver, msedgedriver, and headless/test-type browser processes."""
    safe_pids = {CURRENT_PID, os.getppid()}
    cmd = (
        "Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | "
        "Where-Object { "
        "  ($_.ProcessName -in 'chromedriver.exe','msedgedriver.exe') -or "
        "  (($_.ProcessName -in 'chrome.exe','msedge.exe') -and ($_.CommandLine -match '(--headless|--test-type|--remote-debugging-port)')) "
        "} | "
        "Select-Object @{Name='Id';Expression={$_.ProcessId}}, ProcessName, @{Name='WorkingSet64';Expression={$_.WorkingSetSize}} | "
        "ConvertTo-Json -Compress"
    )
    raw = _run_powershell(cmd, timeout=15)
    if not raw or raw == "null":
        msg = "Clean: No zombie browser or driver processes detected."
        return CallToolResult(
            content=[TextContent(type="text", text=msg)],
            structuredContent={"reaped": [], "skipped": [], "summary": msg},
        )

    if raw.startswith("Error"):
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=raw)],
            structuredContent={"reaped": [], "skipped": [], "summary": raw},
        )

    try:
        data = json.loads(raw)
        procs = [data] if isinstance(data, dict) else data
    except Exception as exc:
        msg = f"Failed to parse process list: {exc}"
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=msg)],
            structuredContent={"reaped": [], "skipped": [], "summary": msg},
        )

    reaped: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for proc in procs:
        pid = proc.get("Id")
        name = proc.get("ProcessName", "unknown")
        ram_mb = round((proc.get("WorkingSet64") or 0) / (1024 * 1024), 1)
        if pid in safe_pids:
            skipped.append({"pid": pid, "name": name, "reason": "self_or_parent_protected"})
            continue
        try:
            res = subprocess.run(
                ["taskkill", "/F", "/PID", str(pid)],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0:
                reaped.append({"pid": pid, "name": name, "ramMb": ram_mb})
            else:
                skipped.append(
                    {"pid": pid, "name": name, "reason": _truncate(res.stderr or "taskkill failed", 150)}
                )
        except Exception as exc:
            skipped.append({"pid": pid, "name": name, "reason": str(exc)})

    summary = f"Reaped {len(reaped)} zombie process(es), skipped {len(skipped)}."
    return CallToolResult(
        content=[TextContent(type="text", text=summary)],
        structuredContent={"reaped": reaped, "skipped": skipped, "summary": summary},
    )


@mcp.tool(name="app_free_port", meta=_APP_ONLY_META)
def app_free_port(port: int) -> CallToolResult:
    """Terminate the process holding an allowlisted local TCP port, protecting self/parent PIDs."""
    if isinstance(port, bool) or not isinstance(port, int) or port not in ALLOWED_FREE_PORTS:
        allowed_list = sorted(ALLOWED_FREE_PORTS)
        msg = (
            f"Port {port!r} is not allowlisted. "
            f"Allowed ports: {', '.join(str(p) for p in allowed_list)}."
        )
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=msg)],
            structuredContent={
                "ok": False,
                "port": port,
                "allowedPorts": allowed_list,
                "error": msg,
            },
        )

    cmd = (
        f"Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue | "
        "Select-Object -ExpandProperty OwningProcess -First 1"
    )
    raw = _run_powershell(cmd, timeout=8)
    if not raw or not raw.strip().isdigit():
        msg = f"Port {port} is not in LISTEN state (already free)."
        return CallToolResult(
            content=[TextContent(type="text", text=msg)],
            structuredContent={"ok": True, "port": port, "status": "already_free", "message": msg},
        )

    target_pid = int(raw.strip())
    if target_pid in {CURRENT_PID, os.getppid()}:
        msg = f"BLOCKED: Port {port} is held by current/parent process (PID {target_pid})."
        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=msg)],
            structuredContent={
                "ok": False,
                "port": port,
                "pid": target_pid,
                "error": "self_or_parent_protected",
                "message": msg,
            },
        )

    proc_name = (
        _run_powershell(
            f"(Get-Process -Id {target_pid} -ErrorAction SilentlyContinue).ProcessName",
            timeout=5,
        )
        or "Unknown"
    )
    kill_res = subprocess.run(
        ["taskkill", "/F", "/PID", str(target_pid)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=5,
    )
    if kill_res.returncode == 0:
        msg = f"Freed port {port}: terminated '{proc_name}' (PID {target_pid})."
        return CallToolResult(
            content=[TextContent(type="text", text=msg)],
            structuredContent={
                "ok": True,
                "port": port,
                "pid": target_pid,
                "process": proc_name,
                "status": "freed",
                "message": msg,
            },
        )

    err_msg = _truncate(kill_res.stderr or f"taskkill exited {kill_res.returncode}", 200)
    return CallToolResult(
        isError=True,
        content=[TextContent(type="text", text=f"Failed to kill PID {target_pid}: {err_msg}")],
        structuredContent={
            "ok": False,
            "port": port,
            "pid": target_pid,
            "process": proc_name,
            "error": err_msg,
        },
    )


if __name__ == "__main__":
    mcp.run()

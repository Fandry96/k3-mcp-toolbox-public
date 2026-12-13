#!/usr/bin/env python3
"""Tests for K3 Command Deck MCP App server, bundled UI, and plugin manifest."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import re
import sys

import pytest

TOOLBOX_ROOT = Path(__file__).resolve().parent
if str(TOOLBOX_ROOT) not in sys.path:
    sys.path.insert(0, str(TOOLBOX_ROOT))

from servers import k3_command_deck as deck  # noqa: E402

PLUGIN_DIR = Path(r"C:\Users\fandr\.gemini\config\plugins\k3-command-deck")


def _run(coro):
    return asyncio.run(coro)


def test_ui_resource_metadata_and_live_override(tmp_path, monkeypatch):
    resources = _run(deck.mcp.list_resources())
    by_uri = {str(r.uri): r.model_dump(by_alias=True) for r in resources}
    assert deck.APP_URI in by_uri
    res_meta = by_uri[deck.APP_URI]
    assert res_meta["mimeType"] == "text/html;profile=mcp-app"
    assert res_meta["_meta"] == {"ui": {"prefersBorder": False}}

    override_html = tmp_path / "override.html"
    override_html.write_text("<html><body>override-check-✓</body></html>", encoding="utf-8")
    monkeypatch.setenv("K3_DECK_HTML", str(override_html))

    contents = _run(deck.mcp.read_resource(deck.APP_URI))
    assert len(contents) == 1
    assert "override-check-✓" in contents[0].content


def test_bundled_html_exists_and_csp_clean():
    html_path = deck.DEFAULT_HTML_PATH
    assert html_path.is_file(), f"Missing bundled HTML at {html_path}"
    raw_bytes = html_path.read_bytes()
    assert 0 < len(raw_bytes) < 10 * 1024 * 1024

    html = raw_bytes.decode("utf-8")
    assert "K3 Command Deck" in html
    assert "app_refresh_deck" in html
    assert "<script>" in html and "</script>" in html

    # CSP default-src 'none' hygiene: no external scripts, external stylesheets, or fetch()
    assert not re.search(r"<script\b[^>]*\bsrc\s*=", html, re.IGNORECASE)
    assert not re.search(
        r'<link\b[^>]*\brel\s*=\s*["\']?stylesheet["\']?[^>]*\bhref\s*=\s*["\']?https?://',
        html,
        re.IGNORECASE,
    )
    assert "fetch(" not in html


def test_tool_metadata_and_prefix_budget():
    tools = {t.name: t.model_dump(by_alias=True) for t in _run(deck.mcp.list_tools())}
    expected = {"open_command_deck", "app_refresh_deck", "app_reap_zombies", "app_free_port"}
    assert expected.issubset(tools.keys())

    open_meta = tools["open_command_deck"]["_meta"]
    assert open_meta["ui"]["resourceUri"] == deck.APP_URI
    entrypoints = open_meta["com.google.antigravity/ui"]["entrypoints"]
    assert {"type": "aux_pane", "title": "K3 Command Deck"} in entrypoints
    assert {"type": "global", "title": "K3 Command Deck"} in entrypoints

    for app_tool in ("app_refresh_deck", "app_reap_zombies", "app_free_port"):
        assert tools[app_tool]["_meta"]["ui"]["visibility"] == ["app"]

    for tool_name in tools:
        prefixed = f"mcp_k3-command-deck_deck_{tool_name}"
        assert len(prefixed) <= 64, f"Prefixed tool name too long ({len(prefixed)}): {prefixed}"
    assert len("mcp_k3-command-deck_deck_app_refresh_deck") == 41


def test_open_command_deck_empty_args_via_fastmcp(monkeypatch):
    monkeypatch.setattr(
        deck,
        "fetch_pr_fleet",
        lambda repo, author: {
            "nx2BaseSha": "abc123",
            "prs": [],
            "prError": None,
        },
    )
    monkeypatch.setattr(
        deck,
        "collect_gpu_telemetry",
        lambda: {
            "available": True,
            "name": "NVIDIA GeForce RTX 5080",
            "memoryUsedMib": 4096.0,
            "memoryTotalMib": 16303.0,
            "memoryUsedGb": 4.0,
            "memoryTotalGb": 15.92,
            "wddmBudgetMib": 14540.8,
            "wddmBudgetGb": 14.2,
            "wddmUsedRatio": 0.2817,
            "wddmUsedPct": 28.2,
            "temperatureC": 44.0,
            "powerDrawW": 25.0,
            "powerLimitW": 360.0,
            "utilizationPct": 2.0,
        },
    )
    monkeypatch.setattr(
        deck,
        "collect_host_telemetry",
        lambda: {
            "available": True,
            "cpuPct": 12.5,
            "ramUsedGb": 14.0,
            "ramTotalGb": 32.0,
            "ramFreeGb": 18.0,
            "ramPct": 43.8,
            "diskFreeGb": 210.0,
            "diskTotalGb": 930.0,
            "diskUsedGb": 720.0,
            "diskPct": 77.4,
            "pythonCount": 2,
            "nodeCount": 1,
            "pwshCount": 1,
        },
    )
    monkeypatch.setattr(
        deck,
        "probe_local_services",
        lambda: [
            {"id": "port-8080", "name": "llama-server", "port": 8080, "active": False, "freeable": True},
        ],
    )

    result = _run(deck.mcp.call_tool("open_command_deck", {}))
    assert not result.isError
    assert result.content and result.content[0].type == "text"
    assert "K3 Command Deck snapshot" in result.content[0].text
    sc = result.structuredContent
    assert isinstance(sc, dict)
    for key in ("prs", "gpu", "host", "services", "tab"):
        assert key in sc
    assert sc["tab"] == "prs"


def test_parse_pr_graphql_payload():
    long_body = "Reviewer note: " + ("x" * 450)
    payload = {
        "data": {
            "repository": {"ref": {"target": {"oid": "sha_nx2_head"}}},
            "search": {
                "nodes": [
                    {
                        "number": 101,
                        "title": "Fix vulkan swapchain resize",
                        "url": "https://github.com/zortos293/Lichii/pull/101",
                        "isDraft": False,
                        "mergeable": "MERGEABLE",
                        "baseRefName": "nx2",
                        "baseRefOid": "sha_nx2_stale",
                        "headRefName": "feat/swapchain",
                        "headRefOid": "sha_head_101",
                        "updatedAt": "2026-12-11T20:00:00Z",
                        "reviewDecision": "REVIEW_REQUIRED",
                        "commits": {
                            "nodes": [
                                {
                                    "commit": {
                                        "statusCheckRollup": {
                                            "state": "FAILURE",
                                            "contexts": {
                                                "nodes": [
                                                    {
                                                        "name": "build-linux",
                                                        "status": "COMPLETED",
                                                        "conclusion": "SUCCESS",
                                                    },
                                                    {
                                                        "name": "build-win",
                                                        "status": "COMPLETED",
                                                        "conclusion": "FAILURE",
                                                    },
                                                    {
                                                        "name": "lint",
                                                        "status": "IN_PROGRESS",
                                                        "conclusion": None,
                                                    },
                                                    {
                                                        "context": "ci/legacy",
                                                        "state": "ERROR",
                                                    },
                                                ]
                                            },
                                        }
                                    }
                                }
                            ]
                        },
                        "reviewThreads": {
                            "nodes": [
                                {"isResolved": True},
                                {"isResolved": False},
                                {"isResolved": False},
                            ]
                        },
                        "comments": {
                            "nodes": [
                                {
                                    "author": {"login": "coderabbitai"},
                                    "body": "Earlier comment",
                                    "createdAt": "2026-12-11T10:00:00Z",
                                    "url": "https://github.com/zortos293/Lichii/pull/101#issuecomment-1",
                                },
                                {
                                    "author": {"login": "coderabbitai"},
                                    "body": long_body,
                                    "createdAt": "2026-12-11T12:00:00Z",
                                    "url": "https://github.com/zortos293/Lichii/pull/101#issuecomment-2",
                                },
                                {
                                    "author": {"login": "fandry96"},
                                    "body": "Author self-reply should be ignored",
                                    "createdAt": "2026-12-11T15:00:00Z",
                                    "url": "https://github.com/zortos293/Lichii/pull/101#issuecomment-3",
                                },
                            ]
                        },
                    },
                    {
                        "number": 102,
                        "title": "Clean PR on current nx2",
                        "url": "https://github.com/zortos293/Lichii/pull/102",
                        "isDraft": False,
                        "mergeable": "MERGEABLE",
                        "baseRefName": "nx2",
                        "baseRefOid": "sha_nx2_head",
                        "headRefName": "feat/clean",
                        "headRefOid": "sha_head_102",
                        "updatedAt": "2026-12-11T21:00:00Z",
                        "reviewDecision": "APPROVED",
                        "commits": {
                            "nodes": [
                                {
                                    "commit": {
                                        "statusCheckRollup": {
                                            "state": "SUCCESS",
                                            "contexts": {
                                                "nodes": [
                                                    {
                                                        "name": "ci",
                                                        "status": "COMPLETED",
                                                        "conclusion": "SUCCESS",
                                                    }
                                                ]
                                            },
                                        }
                                    }
                                }
                            ]
                        },
                        "reviewThreads": {"nodes": []},
                        "comments": {"nodes": []},
                    },
                ]
            },
        }
    }

    parsed = deck.parse_pr_graphql_payload(payload, author="Fandry96")
    assert parsed["nx2BaseSha"] == "sha_nx2_head"
    assert parsed["prError"] is None
    assert len(parsed["prs"]) == 2

    pr1 = parsed["prs"][0]
    assert pr1["number"] == 101
    assert pr1["ciPass"] == 1
    assert pr1["ciFail"] == 2
    assert pr1["ciPending"] == 1
    assert pr1["unresolvedThreads"] == 2
    assert pr1["behindNx2"] is True
    assert pr1["flags"]["failing"] is True
    assert pr1["flags"]["unresolved"] is True
    assert pr1["flags"]["behindOrConflict"] is True
    assert pr1["flags"]["ready"] is False
    assert pr1["latestOtherComment"] is not None
    assert pr1["latestOtherComment"]["author"] == "coderabbitai"
    assert len(pr1["latestOtherComment"]["body"]) <= 400
    assert pr1["latestOtherComment"]["body"].endswith("...")

    pr2 = parsed["prs"][1]
    assert pr2["behindNx2"] is False
    assert pr2["flags"]["ready"] is True
    assert pr2["latestOtherComment"] is None


def test_fetch_pr_fleet_validates_inputs_and_degrades_gracefully(monkeypatch):
    bad = deck.fetch_pr_fleet(repo="bad repo", author="Fandry96")
    assert bad["prs"] == []
    assert "Invalid repo" in bad["prError"]

    bad_author = deck.fetch_pr_fleet(repo="zortos293/Lichii", author="bad author!")
    assert bad_author["prs"] == []
    assert "Invalid author" in bad_author["prError"]

    def fake_run(*_args, **_kwargs):
        raise FileNotFoundError("gh missing")

    monkeypatch.setattr(deck.subprocess, "run", fake_run)
    offline = deck.fetch_pr_fleet(repo="zortos293/Lichii", author="Fandry96")
    assert offline["prs"] == []
    assert "gh CLI not found" in offline["prError"]


def test_fetch_pr_fleet_uses_devnull_stdin(monkeypatch):
    import subprocess
    from types import SimpleNamespace

    captured = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return SimpleNamespace(
            returncode=0,
            stdout='{"data":{"repository":{"ref":null},"search":{"nodes":[]}}}',
            stderr="",
        )

    monkeypatch.setattr(deck.subprocess, "run", fake_run)
    res = deck.fetch_pr_fleet(repo="zortos293/Lichii", author="Fandry96")
    assert res["prError"] is None
    assert captured["kwargs"].get("stdin") is subprocess.DEVNULL


def test_app_free_port_allowlist_and_pid_protection(monkeypatch):
    for disallowed in (22, 80, 9999, 18789):
        res = deck.app_free_port(disallowed)
        assert res.isError is True
        assert "not allowlisted" in res.content[0].text

    kill_called = []
    monkeypatch.setattr(deck.subprocess, "run", lambda *a, **kw: kill_called.append(a))

    # Protect CURRENT_PID
    monkeypatch.setattr(deck, "_run_powershell", lambda _cmd, timeout=8: str(deck.CURRENT_PID))
    res_self = deck.app_free_port(8080)
    assert res_self.isError is True
    assert res_self.structuredContent["error"] == "self_or_parent_protected"
    assert kill_called == []

    # Protect parent PID
    monkeypatch.setattr(deck, "_run_powershell", lambda _cmd, timeout=8: str(os.getppid()))
    res_parent = deck.app_free_port(5173)
    assert res_parent.isError is True
    assert res_parent.structuredContent["error"] == "self_or_parent_protected"
    assert kill_called == []


def test_plugin_bundle_valid():
    plugin_json_path = PLUGIN_DIR / "plugin.json"
    mcp_config_path = PLUGIN_DIR / "mcp_config.json"
    logo_path = PLUGIN_DIR / "assets" / "logo.svg"

    assert plugin_json_path.is_file()
    assert mcp_config_path.is_file()
    assert logo_path.is_file()

    manifest = json.loads(plugin_json_path.read_text(encoding="utf-8"))
    allowed_keys = {
        "name",
        "displayName",
        "version",
        "description",
        "logo",
        "suggestedPrompts",
        "author",
        "homepage",
        "repository",
        "disabled",
    }
    assert set(manifest.keys()).issubset(allowed_keys)
    assert manifest["name"] == "k3-command-deck"
    assert manifest["logo"] == "assets/logo.svg"
    assert len(manifest["suggestedPrompts"]) == 3

    mcp_cfg = json.loads(mcp_config_path.read_text(encoding="utf-8"))
    deck_srv = mcp_cfg["mcpServers"]["deck"]
    assert deck_srv["command"] == "C:/Users/fandr/AppData/Local/Programs/Python/Python312/python.exe"
    assert deck_srv["args"] == [
        "C:/K3_Firehose/k3-mcp-toolbox-public/k3-mcp-toolbox/servers/k3_command_deck.py"
    ]
    assert deck_srv["env"] == {"PYTHONUTF8": "1"}

    svg = logo_path.read_text(encoding="utf-8")
    assert 'viewBox="0 0 128 128"' in svg

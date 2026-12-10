#!/usr/bin/env python3
"""
Portable Nightly Local Sync Example: EmbeddingGemma 2 MRL + Split/Merged Graphify AST.

Demonstrates how to keep a hot local MRL vector index and a multi-repo Graphify
code knowledge graph synchronized without relying on cloud embedding endpoints.
Configure WORKSPACE_ROOT via env var K3_ROOT (defaults to repository root).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

WORKSPACE_ROOT = Path(os.environ.get("K3_ROOT", Path.cwd())).resolve()
TOOLBOX_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = TOOLBOX_DIR / "scripts"
GRAPH_OUT = WORKSPACE_ROOT / "graphify-out" / "graph.json"
STAGE_BASE = WORKSPACE_ROOT / ".agents" / "scratch" / "_graph_sync_stage"


def ensure_local_embedder() -> str:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import ensure_embed_server  # noqa: E402

    return ensure_embed_server.ensure_running()


def build_clean_graph(scan_root: Path, stage_out: Path) -> Path:
    if stage_out.exists():
        shutil.rmtree(stage_out)
    stage_out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "GRAPHIFY_OUT": str(stage_out)}
    subprocess.run(
        [
            sys.executable, "-c",
            "import sys; from pathlib import Path; from graphify.watch import _rebuild_code; "
            "ok = _rebuild_code(Path(sys.argv[1]), force=True, block_on_lock=True); sys.exit(0 if ok else 1)",
            str(scan_root),
        ],
        cwd=str(scan_root),
        env=env,
        check=True,
    )
    return stage_out / "graph.json"


def sync_split_graph(extra_repo: Path | None = None) -> int:
    if STAGE_BASE.exists():
        shutil.rmtree(STAGE_BASE)
    try:
        main_out = STAGE_BASE / WORKSPACE_ROOT.name / "graphify-out"
        main_graph = build_clean_graph(WORKSPACE_ROOT, main_out)
        graphs = [main_graph]

        if extra_repo and extra_repo.is_dir():
            sub_out = STAGE_BASE / extra_repo.name / "graphify-out"
            sub_graph = build_clean_graph(extra_repo, sub_out)
            graphs.append(sub_graph)

        GRAPH_OUT.parent.mkdir(parents=True, exist_ok=True)
        if len(graphs) == 1:
            shutil.copy2(main_graph, GRAPH_OUT)
        else:
            merged_tmp = STAGE_BASE / "merged-graph.json"
            subprocess.run(
                [
                    sys.executable, "-c",
                    "import sys; sys.argv = ['graphify', 'merge-graphs', *sys.argv[1:]]; "
                    "from graphify.cli import dispatch_command; dispatch_command('merge-graphs')",
                    *(str(g) for g in graphs), "--out", str(merged_tmp),
                ],
                cwd=str(WORKSPACE_ROOT),
                check=True,
            )
            merged_tmp.replace(GRAPH_OUT)
        data = json.loads(GRAPH_OUT.read_text(encoding="utf-8"))
        return len(data.get("nodes", []))
    finally:
        shutil.rmtree(STAGE_BASE, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Portable local GPU embedder + Graphify sync example.")
    parser.add_argument("--extra-repo", type=Path, default=None, help="Optional git-ignored sub-repo to merge")
    parser.add_argument("--skip-graph", action="store_true")
    args = parser.parse_args()

    url = ensure_local_embedder()
    print(f"[{datetime.datetime.now():%H:%M}] Embedder online at {url}")
    if not args.skip_graph:
        n_nodes = sync_split_graph(args.extra_repo)
        print(f"[{datetime.datetime.now():%H:%M}] Graphify rebuilt cleanly ({n_nodes} nodes) -> {GRAPH_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

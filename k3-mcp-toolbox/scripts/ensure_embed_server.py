#!/usr/bin/env python3
"""Ensure the RTX 5080 CUDA EmbeddingGemma 2 llama-server daemon is running on 127.0.0.1:8082."""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

TOOLBOX_DIR = Path(os.environ.get("K3_TOOLBOX_DIR", Path(__file__).resolve().parent.parent)).resolve()
LLAMA_EXE = TOOLBOX_DIR / "src" / "llama_cpp_server" / "llama-server.exe"
MODEL_DIR = TOOLBOX_DIR / "src" / "models" / "embeddinggemma-2"
LOG_PATH = Path(os.environ.get("K3_EMBED_LOG_PATH", TOOLBOX_DIR / "embed_server.log"))
DEFAULT_PORT = 8082


def find_model_path() -> Path:
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"EmbeddingGemma 2 model directory missing: {MODEL_DIR}")
    candidates = [
        p for p in sorted(MODEL_DIR.glob("*.gguf"))
        if "mmproj" not in p.name.lower() and "f16" not in p.name.lower() and "fp16" not in p.name.lower()
    ]
    if not candidates:
        raise FileNotFoundError(f"No non-FP16 EmbeddingGemma 2 .gguf found in {MODEL_DIR}")
    q8 = [p for p in candidates if "q8_0" in p.name.lower()]
    return q8[0] if q8 else candidates[0]


def is_healthy(port: int = DEFAULT_PORT, host: str = "127.0.0.1") -> bool:
    try:
        r = requests.get(f"http://{host}:{port}/health", timeout=0.5)
        return r.status_code == 200
    except Exception:
        return False


def probe_embeddings(port: int = DEFAULT_PORT, host: str = "127.0.0.1") -> list[float]:
    r = requests.post(
        f"http://{host}:{port}/v1/embeddings",
        json={"input": ["task: search result | query: hello world"]},
        timeout=25.0,
    )
    r.raise_for_status()
    data = r.json().get("data") or []
    if not data:
        raise RuntimeError(f"Empty embedding response: {r.text[:200]}")
    vec = data[0].get("embedding") or []
    if len(vec) != 768:
        raise RuntimeError(f"Expected 768-dim vector, got {len(vec)}")
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vec):
        raise RuntimeError("Non-finite NaN/Inf values in embedding output")
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0:
        raise RuntimeError("Zero-norm embedding vector returned")
    return vec


def ensure_running(port: int = DEFAULT_PORT, timeout: float = 20.0, host: str = "127.0.0.1") -> str:
    url = f"http://{host}:{port}/v1/embeddings"
    if is_healthy(port=port, host=host):
        return url

    if not LLAMA_EXE.is_file():
        raise FileNotFoundError(f"Bundled CUDA llama-server.exe not found: {LLAMA_EXE}")
    model_path = find_model_path()

    log_target = LOG_PATH if LOG_PATH.parent.exists() else (TOOLBOX_DIR / "embed_server.log")
    try:
        log_target.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        log_target = TOOLBOX_DIR / "embed_server.log"

    cmd = [
        str(LLAMA_EXE),
        "--model", str(model_path),
        "--host", host,
        "--port", str(port),
        "--embeddings",
        "--pooling", "mean",
        "-ngl", "99",
        "--ctx-size", "8192",
        "--batch-size", "4096",
        "--ubatch-size", "4096",
        "--parallel", "2",
    ]
    base_flags = 0
    if sys.platform == "win32":
        base_flags = (
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
    breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000) if sys.platform == "win32" else 0

    log_fp = open(log_target, "ab")
    try:
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(LLAMA_EXE.parent),
                stdin=subprocess.DEVNULL,
                stdout=log_fp,
                stderr=log_fp,
                creationflags=base_flags | breakaway,
                close_fds=True,
            )
        except OSError:
            proc = subprocess.Popen(
                cmd,
                cwd=str(LLAMA_EXE.parent),
                stdin=subprocess.DEVNULL,
                stdout=log_fp,
                stderr=log_fp,
                creationflags=base_flags,
                close_fds=True,
            )
    finally:
        log_fp.close()

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if is_healthy(port=port, host=host):
            probe_embeddings(port=port, host=host)
            return url
        if proc.poll() is not None:
            tail = log_target.read_text(encoding="utf-8", errors="replace")[-1200:] if log_target.is_file() else ""
            raise RuntimeError(f"llama-server exited early (rc={proc.returncode}):\n{tail}")
        time.sleep(0.25)

    tail = log_target.read_text(encoding="utf-8", errors="replace")[-1200:] if log_target.is_file() else ""
    raise TimeoutError(f"Timed out waiting {timeout}s for {host}:{port}/health:\n{tail}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Ensure local RTX 5080 EmbeddingGemma 2 server is healthy.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()

    url = ensure_running(port=args.port, timeout=args.timeout)
    vec = probe_embeddings(port=args.port)
    print(f"[OK] EmbeddingGemma 2 healthy at {url} ({len(vec)}d finite vector verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

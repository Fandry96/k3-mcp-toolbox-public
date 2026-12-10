#!/usr/bin/env python3
"""
Download EmbeddingGemma 2 (Q8_0 GGUF) and check/guide llama.cpp server setup.

Rejects FP16 EmbeddingGemma 2 checkpoints because llama.cpp FP16 normalization
can emit NaN embeddings on CUDA/Vulkan backends; Q8_0 gives full-precision safety
at ~310 MB VRAM.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path

TOOLBOX_DIR = Path(__file__).resolve().parent.parent
SERVER_DIR = TOOLBOX_DIR / "src" / "llama_cpp_server"
MODEL_DIR = TOOLBOX_DIR / "src" / "models" / "embeddinggemma-2"
HF_REPO = "ggml-org/embeddinggemma-2-GGUF"
DEFAULT_GGUF = "embeddinggemma-2-Q8_0.gguf"


def download_embeddinggemma2(filename: str = DEFAULT_GGUF) -> Path:
    if "f16" in filename.lower() or "fp16" in filename.lower():
        raise ValueError(f"Refusing FP16 EmbeddingGemma 2 checkpoint ({filename}); use Q8_0 or Q4_K_M.")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("Install huggingface_hub first: pip install huggingface_hub") from exc

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    local_path = hf_hub_download(
        repo_id=HF_REPO,
        filename=filename,
        local_dir=str(MODEL_DIR),
    )
    return Path(local_path).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="Setup local EmbeddingGemma 2 GGUF + llama-server check.")
    parser.add_argument("--filename", default=DEFAULT_GGUF, help="GGUF filename in ggml-org/embeddinggemma-2-GGUF (never FP16)")
    parser.add_argument("--check-only", action="store_true", help="Only inspect local paths without downloading")
    args = parser.parse_args()

    exe_name = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
    bin_path = SERVER_DIR / exe_name

    if not args.check_only:
        gguf = download_embeddinggemma2(args.filename)
        print(f"[OK] Model ready: {gguf} ({gguf.stat().st_size:,} bytes)")
    else:
        existing = list(MODEL_DIR.glob("*.gguf")) if MODEL_DIR.is_dir() else []
        print(f"[CHECK] Models in {MODEL_DIR}: {[p.name for p in existing]}")

    if bin_path.is_file():
        print(f"[OK] llama-server found at {bin_path}")
    else:
        print(
            f"[INFO] Download official llama.cpp CUDA/Vulkan release from https://github.com/ggml-org/llama.cpp/releases\n"
            f"       and extract `{exe_name}` + runtime shared libraries into:\n"
            f"       {SERVER_DIR}\n"
            f"       Then boot via: python {TOOLBOX_DIR / 'scripts' / 'ensure_embed_server.py'}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

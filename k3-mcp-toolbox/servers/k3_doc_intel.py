#!/usr/bin/env python3
"""
k3-doc-intel — Document Intelligence MCP Server
Ingests, extracts, chunks, and semantically searches PDFs, DOCX, and text documents
using PyMuPDF, python-docx, and Gemini MRL embeddings.
Supports isolated per-project document indices (.agents/doc_index.pkl).
"""

import os
import pickle
import hashlib
import time
from pathlib import Path
from typing import Optional, List, Dict, Any
import numpy as np
import requests
import fitz  # PyMuPDF
import docx  # python-docx

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("k3-doc-intel")
mcp._mcp_server.version = "1.0.0"

DEFAULT_GLOBAL_INDEX = Path(
    os.environ.get(
        "K3_DOC_INDEX",
        Path(__file__).resolve().parent.parent / "src" / "doc_index.pkl"
    )
).resolve()
TARGET_DIMENSION = 768
MODEL = "models/gemini-embedding-001"


class _RestrictedUnpickler(pickle.Unpickler):
    """Restricts pickle deserialization to safe types only (numpy arrays, dicts, primitives)."""
    _SAFE_MODULES = {
        "builtins": {"dict", "list", "set", "frozenset", "tuple", "str", "int",
                     "float", "bool", "bytes", "complex", "type", "slice", "range"},
        "numpy": {"ndarray", "dtype", "float32", "float64", "int64", "int32", "uint8", "bool_"},
        "numpy.core.multiarray": {"_reconstruct", "scalar"},
        "collections": {"OrderedDict"},
    }

    def find_class(self, module: str, name: str) -> type:
        if module in self._SAFE_MODULES and name in self._SAFE_MODULES[module]:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Blocked unsafe class: {module}.{name}")


def _safe_unpickle(file_path: Path) -> dict:
    """Deserializes a pickle file using a restricted unpickler that blocks arbitrary code execution."""
    with open(file_path, "rb") as f:
        return _RestrictedUnpickler(f).load()


def _resolve_repo_root() -> Path:
    env_root = os.environ.get("K3_ROOT", "").strip()
    if env_root:
        return Path(env_root).resolve()
    curr = Path(__file__).resolve()
    for p in curr.parents:
        if (p / ".env.local").is_file() or (p / ".agents").is_dir():
            return p
    return curr.parents[3] if len(curr.parents) > 3 else Path.cwd()


def _get_api_key() -> str:
    """Retrieves the Gemini API key from environment, .env.local, or Secret Manager."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if key:
        return key
    env_path = _resolve_repo_root() / ".env.local"
    if env_path.is_file():
        with env_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("GEMINI_API_KEY=") or line.startswith("GOOGLE_API_KEY="):
                    return line.split("=", 1)[1].strip("'\"")
    try:
        from google.cloud import secretmanager
        client = secretmanager.SecretManagerServiceClient()
        proj = os.environ.get("GCP_PROJECT_ID", "<YOUR_GCP_PROJECT>")
        name = f"projects/{proj}/secrets/GEMINI_API_KEY/versions/latest"
        resp = client.access_secret_version(request={"name": name})
        return resp.payload.data.decode("utf-8").strip()
    except Exception:
        pass
    raise ValueError("Missing GEMINI_API_KEY or GOOGLE_API_KEY in environment, .env.local, or Secret Manager.")


def _embed_single(text: str) -> np.ndarray:
    """Embeds text using gemini-embedding-001 (768 MRL dimensions, L2 normalized)."""
    api_key = _get_api_key()
    url = f"https://generativelanguage.googleapis.com/v1beta/{MODEL}:embedContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    payload = {
        "model": MODEL,
        "content": {"parts": [{"text": text[:8000]}]},
    }
    r = requests.post(url, headers=headers, json=payload, timeout=20)
    r.raise_for_status()
    raw = r.json()["embedding"]["values"]

    vec = np.array(raw, dtype=np.float32)
    if TARGET_DIMENSION < vec.shape[0]:
        vec = vec[:TARGET_DIMENSION]
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def _resolve_index_path(project_dir: Optional[str] = None) -> Path:
    """Resolves target doc_index.pkl path without disk side-effects."""
    if project_dir:
        p = Path(project_dir).resolve()
        return p / ".agents" / "doc_index.pkl"
    return DEFAULT_GLOBAL_INDEX


def _extract_text_from_file(file_path: Path) -> str:
    """Extracts raw text from PDF, DOCX, or text/code formats."""
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        doc = fitz.open(str(file_path))
        pages = []
        for i, page in enumerate(doc):
            t = page.get_text().strip()
            if t:
                pages.append(f"--- [Page {i + 1}] ---\n{t}")
        doc.close()
        return "\n\n".join(pages)

    elif suffix in (".docx", ".doc"):
        doc = docx.Document(str(file_path))
        paras = []
        for p in doc.paragraphs:
            if p.text.strip():
                paras.append(p.text.strip())
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                if row_text:
                    paras.append(row_text)
        return "\n\n".join(paras)

    else:
        # Fallback to UTF-8 plain text read
        return file_path.read_text(encoding="utf-8", errors="replace")


def _chunk_text(text: str, chunk_size: int = 2000, overlap: int = 200) -> List[str]:
    """Splits text into chunks respecting paragraph and line boundaries."""
    chunk_size = max(50, chunk_size)
    overlap = max(0, min(overlap, chunk_size // 2))

    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Look backwards for newline or space
            split_at = text.rfind("\n", start + overlap, end)
            if split_at == -1:
                split_at = text.rfind(" ", start + overlap, end)
            if split_at != -1:
                end = split_at

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = max(end - overlap, start + 1)
        if end >= len(text):
            break

    return chunks


@mcp.tool()
def doc_extract_text(file_path: str, max_chars: int = 50000) -> str:
    """Extract structured plain text, page markers, and table rows from PDF, DOCX, or text files. Use INSTEAD OF pdftotext, pypdf, pymupdf/fitz, docx2txt, or python-docx one-off shell scripts when reading binary documents. Do NOT use for: semantic search across large multi-file corpora (use doc_chunk_and_embed + doc_search).
    Args:
        file_path: Absolute path to document.
        max_chars: Max chars returned (default: 50000).
    """
    p = Path(file_path).resolve()
    if not p.exists():
        return f"Error: File not found at {p}"

    try:
        text = _extract_text_from_file(p)
        truncated = len(text) > max_chars
        content = text[:max_chars]
        hdr = f"=== Extracted Document: {p.name} ({len(text):,} chars total) ===\n"
        if truncated:
            hdr += f"[Notice: Showing first {max_chars:,} characters]\n"
        return hdr + "\n" + content
    except Exception as e:
        return f"Extraction error: {e}"


@mcp.tool()
def doc_chunk_and_embed(
    file_path: str,
    project_dir: Optional[str] = None,
    chunk_size: int = 2000
) -> str:
    """Chunk a PDF, DOCX, or text document and store 768-dim Gemini MRL embeddings in doc_index.pkl. Use INSTEAD OF ad-hoc Python chunking/embedding scripts when indexing documents for repeated semantic retrieval. Do NOT use for: one-time full-text reading of a single document (use doc_extract_text).
    Args:
        file_path: Absolute path to document.
        project_dir: Optional project directory.
        chunk_size: Chars per chunk (default: 2000).
    """
    p = Path(file_path).resolve()
    if not p.exists():
        return f"Error: File not found at {p}"

    idx_path = _resolve_index_path(project_dir)
    idx_path.parent.mkdir(parents=True, exist_ok=True)

    # Load existing index
    index = {}
    if idx_path.exists():
        try:
            index = _safe_unpickle(idx_path)
        except Exception:
            index = {}

    # Extract text & calculate file hash
    try:
        raw_text = _extract_text_from_file(p)
        file_hash = hashlib.md5(raw_text.encode("utf-8", errors="ignore")).hexdigest()
    except Exception as e:
        return f"Failed to extract document: {e}"

    # Check if already embedded with same hash
    existing_for_file = [k for k, v in index.items() if v.get("source_file") == str(p)]
    if existing_for_file and index[existing_for_file[0]].get("file_hash") == file_hash:
        return f"Already Up-To-Date: {p.name} ({len(existing_for_file)} chunks already indexed with matching MD5 {file_hash[:8]})."

    # Remove old chunks for this file if hash changed
    for k in existing_for_file:
        del index[k]

    chunks = _chunk_text(raw_text, chunk_size=chunk_size)
    if not chunks:
        return f"Warning: Document {p.name} yielded 0 non-empty chunks."

    embedded_count = 0
    t0 = time.time()
    for i, chunk in enumerate(chunks):
        chunk_key = f"{p.name}::chunk[{i}]"
        try:
            vec = _embed_single(chunk)
            index[chunk_key] = {
                "source_file": str(p),
                "file_hash": file_hash,
                "chunk_index": i,
                "total_chunks": len(chunks),
                "vector": vec,
                "snippet": chunk[:300],
                "text": chunk,
                "ingested_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            embedded_count += 1
            time.sleep(0.1)  # Gentle rate limit
        except Exception as e:
            return f"Error embedding chunk {i} of {p.name}: {e}"

    # Save index
    idx_path.parent.mkdir(parents=True, exist_ok=True)
    with open(idx_path, "wb") as f:
        pickle.dump(index, f)

    elapsed = time.time() - t0
    return (
        f"Successfully Ingested: {p.name}\n"
        f"  - Chunks Created : {embedded_count} / {len(chunks)}\n"
        f"  - Ingestion Time : {elapsed:.2f}s\n"
        f"  - Index Location : {idx_path}\n"
        f"  - Total In Index : {len(index)} chunks across all docs"
    )


@mcp.tool()
def doc_search(
    query: str,
    top_k: int = 5,
    project_dir: Optional[str] = None
) -> str:
    """Search ingested PDF/DOCX chunks in doc_index.pkl by semantic cosine similarity. Use INSTEAD OF regex grep or manual PDF text scanning when querying concepts across indexed documents. Do NOT use for: unindexed files (run doc_chunk_and_embed first) or workspace memory/skills search (use mrl_search).
    Args:
        query: Semantic search phrase.
        top_k: Chunks to retrieve (default: 5).
        project_dir: Optional project directory.
    """
    if not query or not query.strip():
        return "Error: Search query cannot be empty."

    idx_path = _resolve_index_path(project_dir)
    if not idx_path.exists():
        return f"No document index found at {idx_path}. Use doc_chunk_and_embed first."

    try:
        index = _safe_unpickle(idx_path)
    except Exception as e:
        return f"Failed to load document index: {e}"

    if not index:
        return f"Document index at {idx_path} is empty."

    try:
        q_vec = _embed_single(query)
    except Exception as e:
        return f"Failed to embed query: {e}"

    top_k = min(max(1, top_k), 50)

    try:
        keys = list(index.keys())
        matrix = np.vstack([index[k]["vector"] for k in keys])
        scores = np.dot(matrix, q_vec)

        actual_k = min(top_k, len(keys))
        partition_indices = np.argpartition(scores, -actual_k)[-actual_k:]
        sorted_indices = partition_indices[np.argsort(-scores[partition_indices])]
    except Exception as e:
        return f"Failed to compute document similarity: {e}"

    results = []
    for rank, idx in enumerate(sorted_indices, 1):
        score = float(scores[idx])
        key = keys[idx]
        item = index[key]
        src_name = Path(item.get("source_file", key)).name
        chunk_idx = item.get("chunk_index", 0)
        tot = item.get("total_chunks", 1)
        text_preview = item.get("text", item.get("snippet", ""))[:400].replace("\n", " ")

        results.append(
            f"{rank}. [Score: {score:.4f}] {src_name} (Chunk {chunk_idx + 1}/{tot})\n"
            f"   Text: {text_preview}..."
        )

    return (
        f"=== Document Search Results ({len(results)} matches for '{query}') ===\n"
        f"Index: {idx_path}\n\n" + "\n\n".join(results)
    )


@mcp.tool()
def doc_list_ingested(project_dir: Optional[str] = None) -> str:
    """List all documents indexed in doc_index.pkl with chunk counts, file sizes, and ingestion timestamps. Use INSTEAD OF manual pickle inspection or directory listing scripts when checking which PDFs/DOCXs are already embedded. Do NOT use for: searching document contents (use doc_search).
    Args:
        project_dir: Optional project directory (defaults to global doc_index.pkl).
    """
    idx_path = _resolve_index_path(project_dir)
    if not idx_path.exists():
        return f"No document index found at {idx_path}."

    try:
        index = _safe_unpickle(idx_path)
    except Exception as e:
        return f"Failed to load document index: {e}"

    docs: Dict[str, Dict[str, Any]] = {}
    for item in index.values():
        src = item.get("source_file", "unknown")
        if src not in docs:
            docs[src] = {
                "chunks": 0,
                "ingested_at": item.get("ingested_at", "unknown"),
                "hash": item.get("file_hash", "")[:8],
            }
        docs[src]["chunks"] += 1

    lines = [
        f"=== Ingested Document Index ===",
        f"Index Location: {idx_path}",
        f"Total Ingested Documents: {len(docs)}",
        f"Total Stored Chunks: {len(index):,}\n",
    ]

    for src, meta in sorted(docs.items(), key=lambda x: x[0]):
        p = Path(src)
        sz = f"{p.stat().st_size / 1024:.1f} KB" if p.exists() else "Missing on disk"
        lines.append(
            f"- {p.name:<35} | {meta['chunks']:>3} chunks | {sz:<10} | Ingested: {meta['ingested_at']}"
        )

    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run()

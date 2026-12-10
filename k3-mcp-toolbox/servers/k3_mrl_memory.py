#!/usr/bin/env python3
"""
# K3 MRL Memory Search MCP Server (`k3-mrl-memory`)
Active K3 semantic index + lazy Books archive backed by local RTX 5080 EmbeddingGemma 2 (768-dim MRL).
Supports past-work memory search, skill discovery, book archive search, and index telemetry.
"""

import datetime
import json
import math
import os
import re
import sys
import pickle
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional, List, Dict, Any
import numpy as np
import requests

from mcp.server.fastmcp import FastMCP

# Initialize FastMCP Server
mcp = FastMCP("k3-mrl-memory")
mcp._mcp_server.version = "1.0.0"

# Paths
DEFAULT_INDEX_PATH = Path(
    os.environ.get(
        "K3_MRL_INDEX_PATH",
        Path(__file__).resolve().parent.parent / "src" / "mrl_index.pkl"
    )
).resolve()
BOOKS_INDEX_PATH = Path(
    os.environ.get(
        "K3_MRL_BOOKS_INDEX_PATH",
        DEFAULT_INDEX_PATH.with_name("mrl_books_index.pkl"),
    )
).resolve()
EMBED_URL = os.environ.get("K3_EMBED_URL", "http://127.0.0.1:8082/v1/embeddings")
TARGET_DIMENSION = 768
MODEL = os.environ.get("K3_EMBED_MODEL", "embeddinggemma-2-270m")
DEFAULT_EXCLUDED_TYPES = {"tool", "skill", "rules", "book"}

# In-memory index cache
_INDEX_CACHE: Optional[Dict[str, Any]] = None
_MATRIX_CACHE: Optional[np.ndarray] = None
_KEYS_CACHE: Optional[List[str]] = None
_LAST_LOAD_TIME: float = 0.0
_LAST_MTIME: float = 0.0
_BOOKS_INDEX_CACHE: Optional[Dict[str, Any]] = None
_BOOKS_MATRIX_CACHE: Optional[np.ndarray] = None
_BOOKS_KEYS_CACHE: Optional[List[str]] = None
_BOOKS_LAST_LOAD_TIME: float = 0.0
_BOOKS_LAST_MTIME: float = 0.0
_BM25_CACHE: Optional[tuple] = None
_BM25_SIG: Optional[tuple] = None

_TOKEN_CHUNK_RE = re.compile(r"[a-z0-9]+(?:[._:-][a-z0-9]+)*", re.I)
_SUBTOKEN_RE = re.compile(r"[a-z0-9]+", re.I)


def _tokenize(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric tokens, keeping compound identifiers plus split subtokens."""
    tokens: List[str] = []
    for raw in _TOKEN_CHUNK_RE.findall(text.lower()):
        parts = _SUBTOKEN_RE.findall(raw)
        if len(parts) > 1:
            tokens.append(raw)
        tokens.extend(parts)
    return tokens


def _ensure_bm25(index: Dict[str, Any], keys: List[str]) -> tuple:
    """Build or reuse an in-process inverted BM25 index over key, source_path, and snippet."""
    global _BM25_CACHE, _BM25_SIG
    n = len(keys)
    first_k = keys[0] if n else ""
    last_k = keys[-1] if n else ""
    sig = (
        n,
        first_k,
        last_k,
        (index.get(first_k, {}).get("snippet", "")[:40] if n else ""),
        (index.get(last_k, {}).get("snippet", "")[:40] if n else ""),
    )
    if _BM25_CACHE is not None and _BM25_SIG == sig:
        return _BM25_CACHE

    postings: Dict[str, List[tuple]] = defaultdict(list)
    doc_lens = np.zeros(n, dtype=np.float32)
    for i, k in enumerate(keys):
        item = index.get(k, {})
        doc_text = f"{k} {item.get('source_path', '')} {item.get('snippet', '')}"
        toks = _tokenize(doc_text)
        doc_lens[i] = float(len(toks))
        if not toks:
            continue
        for term, tf in Counter(toks).items():
            postings[term].append((i, tf))

    avgdl = float(np.mean(doc_lens)) if n and float(np.sum(doc_lens)) > 0 else 1.0
    idf: Dict[str, float] = {}
    for term, plist in postings.items():
        df = len(plist)
        idf[term] = math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    _BM25_CACHE = (dict(postings), idf, doc_lens, avgdl)
    _BM25_SIG = sig
    return _BM25_CACHE


def _bm25_scores(query: str, bm25_state: tuple, mask: np.ndarray, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Compute Okapi BM25 lexical scores restricted to mask."""
    postings, idf, doc_lens, avgdl = bm25_state
    scores = np.zeros(len(doc_lens), dtype=np.float32)
    q_terms = set(_tokenize(query))
    if not q_terms or len(doc_lens) == 0:
        return scores

    denom_norm = k1 * (1.0 - b + b * (doc_lens / max(avgdl, 1.0)))
    for term in q_terms:
        plist = postings.get(term)
        if not plist:
            continue
        term_idf = idf[term]
        for doc_idx, tf in plist:
            if mask[doc_idx]:
                scores[doc_idx] += term_idf * ((tf * (k1 + 1.0)) / (tf + float(denom_norm[doc_idx])))
    return scores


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


def _ensure_local_embed_server() -> None:
    """Start local RTX 5080 EmbeddingGemma 2 server if it is not yet listening."""
    scripts_dir = DEFAULT_INDEX_PATH.resolve().parent.parent / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import ensure_embed_server  # noqa: E402
    ensure_embed_server.ensure_running()


def _embed_query(query: str) -> np.ndarray:
    """Embeds a query via local RTX 5080 EmbeddingGemma 2 with MRL 768 truncation and L2 normalization."""
    payload = {"input": [f"task: search result | query: {query[:4000]}"]}
    try:
        r = requests.post(EMBED_URL, json=payload, timeout=5.0)
        r.raise_for_status()
    except Exception:
        _ensure_local_embed_server()
        r = requests.post(EMBED_URL, json=payload, timeout=15.0)
        r.raise_for_status()

    raw_vec = r.json()["data"][0]["embedding"]
    vec = np.array(raw_vec, dtype=np.float32)
    if TARGET_DIMENSION < vec.shape[0]:
        vec = vec[:TARGET_DIMENSION]
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def _load_pkl_matrix(path: Path) -> tuple:
    """Load an MRL pickle file and return (index_dict, normalized_matrix, keys, load_secs, mtime)."""
    if not path.exists():
        raise FileNotFoundError(f"MRL index not found at {path}")

    current_mtime = path.stat().st_mtime
    t0 = time.time()
    with open(path, "rb") as f:
        index_dict = pickle.load(f)

    keys = list(index_dict.keys())
    vectors = [
        index_dict[k]["vector"] if isinstance(index_dict[k]["vector"], np.ndarray)
        else np.array(index_dict[k]["vector"], dtype=np.float32)
        for k in keys
    ]
    matrix = np.vstack(vectors)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    norm_matrix = (matrix / norms).astype(np.float32)
    load_secs = time.time() - t0
    sys.stderr.write(f"[k3-mrl-memory] Loaded {len(keys):,} vectors from {path.name} in {load_secs:.2f}s\n")
    return index_dict, norm_matrix, keys, load_secs, current_mtime


def _ensure_index() -> tuple:
    """Loads and caches the active K3 MRL index into memory with precomputed matrix for O(N) top-k."""
    global _INDEX_CACHE, _MATRIX_CACHE, _KEYS_CACHE, _LAST_LOAD_TIME, _LAST_MTIME

    if not DEFAULT_INDEX_PATH.exists():
        raise FileNotFoundError(f"MRL index not found at {DEFAULT_INDEX_PATH}")
    if _INDEX_CACHE is not None and DEFAULT_INDEX_PATH.stat().st_mtime == _LAST_MTIME:
        return _INDEX_CACHE, _MATRIX_CACHE, _KEYS_CACHE

    _INDEX_CACHE, _MATRIX_CACHE, _KEYS_CACHE, _LAST_LOAD_TIME, _LAST_MTIME = _load_pkl_matrix(DEFAULT_INDEX_PATH)
    return _INDEX_CACHE, _MATRIX_CACHE, _KEYS_CACHE


def _ensure_books_index() -> tuple:
    """Lazily loads and caches the static secondary archive MRL index only when books/archive search is invoked."""
    global _BOOKS_INDEX_CACHE, _BOOKS_MATRIX_CACHE, _BOOKS_KEYS_CACHE, _BOOKS_LAST_LOAD_TIME, _BOOKS_LAST_MTIME

    if not BOOKS_INDEX_PATH.exists():
        raise FileNotFoundError(f"Books MRL index not found at {BOOKS_INDEX_PATH}")
    if _BOOKS_INDEX_CACHE is not None and BOOKS_INDEX_PATH.stat().st_mtime == _BOOKS_LAST_MTIME:
        return _BOOKS_INDEX_CACHE, _BOOKS_MATRIX_CACHE, _BOOKS_KEYS_CACHE

    _BOOKS_INDEX_CACHE, _BOOKS_MATRIX_CACHE, _BOOKS_KEYS_CACHE, _BOOKS_LAST_LOAD_TIME, _BOOKS_LAST_MTIME = _load_pkl_matrix(BOOKS_INDEX_PATH)
    return _BOOKS_INDEX_CACHE, _BOOKS_MATRIX_CACHE, _BOOKS_KEYS_CACHE


def _classify_key(key: str) -> str:
    """Determines category from explicit key prefix first, then stripped file extension / path segments."""
    base = key.split("::", 1)[0].strip().lower().replace("\\", "/")

    # 1. Explicit prefixes first
    if base.startswith("mcp:"):
        return "tool"
    if base.startswith("skill:") or "/.agent/skills/" in base or "/skills/" in base:
        return "skill"
    if base.startswith("brain:"):
        return "brain"
    if base.startswith(("deep-research:", "deep-result:", "domain-research:", "night3:", "nlm:")):
        return "research"
    if (
        base.startswith("ki:k3-root/")
        or base.startswith("governance:")
        or ".agents/rules/" in base
        or base.startswith("agent:rules/")
    ):
        if any(seg in base for seg in ("/memory.md", "/pitfalls.md", "/blueprints/", "/docs/")):
            return "knowledge"
        return "rules"
    if base.startswith("ki:"):
        return "knowledge"
    if base.startswith((
        "book:",
        "books:",
        "archive:",
        "forge-ref:",
        "extraction:",
        "vault:",
        "template:",
    )):
        return "book"

    # 2. Stripped file extension check (after ::main / ::chunk[n] removal)
    if base.endswith(".docx"):
        return "research"

    # 3. Path-segment / substring fallbacks for unprefixed keys
    if "/knowledge/" in base or "/ki/" in base:
        return "knowledge"
    if "/brain/" in base:
        return "brain"
    if "/books/" in base or "/book/" in base or "/manuscripts/" in base:
        return "book"
    if "research" in base or "night" in base or "deep" in base:
        return "research"
    return "general"


def _parse_mtime_date(mtime_val: Any) -> Optional[datetime.date]:
    """Parses an entry's mtime value (ISO date/datetime string, epoch float/int, or date) into a datetime.date."""
    if mtime_val is None:
        return None
    if isinstance(mtime_val, datetime.datetime):
        return mtime_val.date()
    if isinstance(mtime_val, datetime.date):
        return mtime_val
    if isinstance(mtime_val, (int, float)):
        try:
            return datetime.date.fromtimestamp(float(mtime_val))
        except Exception:
            return None
    if isinstance(mtime_val, str):
        s = mtime_val.strip()
        if len(s) >= 10:
            try:
                return datetime.date.fromisoformat(s[:10])
            except ValueError:
                return None
    return None


def _format_mtime(mtime_val: Any) -> Optional[str]:
    """Formats an entry's mtime value as YYYY-MM-DD if valid."""
    d = _parse_mtime_date(mtime_val)
    return d.isoformat() if d is not None else None


def _run_search(
    index: Dict[str, Any],
    matrix: np.ndarray,
    keys: List[str],
    query: str,
    top_k: int = 10,
    filter_type: Optional[str] = None,
    max_age_days: Optional[int] = None,
    include_all: bool = False,
    use_hybrid: bool = True,
) -> str:
    try:
        q_vec = _embed_query(query)
    except Exception as e:
        return f"Error embedding query: {e}"

    top_k = min(max(1, top_k), 50)
    scores = np.dot(matrix, q_vec)

    filter_norm = filter_type.strip().lower() if filter_type else None
    if filter_norm and filter_norm not in ("all", "*"):
        mask = np.array([_classify_key(k) == filter_norm for k in keys], dtype=bool)
        if not np.any(mask):
            return f"No records found matching filter '{filter_type}'."
    elif not include_all and filter_norm not in ("all", "*"):
        mask = np.array([_classify_key(k) not in DEFAULT_EXCLUDED_TYPES for k in keys], dtype=bool)
    else:
        mask = np.ones(len(keys), dtype=bool)

    if max_age_days is not None:
        cutoff = datetime.date.today() - datetime.timedelta(days=max(0, int(max_age_days)))
        age_mask = np.array(
            [
                (_d := _parse_mtime_date(index[k].get("mtime"))) is not None and _d >= cutoff
                for k in keys
            ],
            dtype=bool,
        )
        mask = mask & age_mask
        if not np.any(mask):
            return f"No results found for query: '{query}' within max_age_days={max_age_days}."

    scores = np.where(mask, scores, -np.inf)
    valid_count = int(np.sum(mask))
    actual_k = min(top_k, valid_count)
    if actual_k <= 0:
        return "Index is empty."

    pool_k = min(valid_count, max(actual_k * 5, 50))
    dense_part = np.argpartition(scores, -pool_k)[-pool_k:]
    dense_order = dense_part[np.argsort(-scores[dense_part])]

    bm25_matched: set[int] = set()
    if use_hybrid:
        bm25_state = _ensure_bm25(index, keys)
        lex_scores = _bm25_scores(query, bm25_state, mask)
        pos_lex = np.flatnonzero(lex_scores > 0)
        if len(pos_lex) > 0:
            if len(pos_lex) > pool_k:
                top_lex = pos_lex[np.argpartition(lex_scores[pos_lex], -pool_k)[-pool_k:]]
            else:
                top_lex = pos_lex
            lex_order = top_lex[np.argsort(-lex_scores[top_lex])]
            dense_ranks = {int(idx): r for r, idx in enumerate(dense_order, 1) if scores[idx] != -np.inf}
            lex_ranks = {int(idx): r for r, idx in enumerate(lex_order, 1)}
            bm25_matched = set(lex_ranks.keys())
            candidates = set(dense_ranks.keys()) | bm25_matched
            rrf_scored = []
            for idx in candidates:
                rrf = (0.65 / (60.0 + dense_ranks[idx]) if idx in dense_ranks else 0.0) + (
                    0.35 / (60.0 + lex_ranks[idx]) if idx in lex_ranks else 0.0
                )
                rrf_scored.append((rrf, float(scores[idx]), idx))
            rrf_scored.sort(key=lambda t: (-t[0], -t[1]))
            sorted_indices = [idx for _, _, idx in rrf_scored[:actual_k]]
        else:
            sorted_indices = [int(idx) for idx in dense_order[:actual_k]]
    else:
        sorted_indices = [int(idx) for idx in dense_order[:actual_k]]

    results = []
    for rank, idx in enumerate(sorted_indices, 1):
        score = float(scores[idx])
        if score == -np.inf:
            continue
        key = keys[idx]
        item = index[key]
        snippet = item.get("snippet", "").strip().replace("\n", " ")[:250]
        cat = _classify_key(key)
        mtime_str = _format_mtime(item.get("mtime"))
        mtime_tag = f" [mtime: {mtime_str}]" if mtime_str else ""
        bm25_tag = " [+BM25]" if idx in bm25_matched else ""
        line = (
            f"{rank}. [{cat.upper()}]{mtime_tag}{bm25_tag} (Score: {score:.4f}) {key}\n"
            f"   Snippet: {snippet}..."
        )
        src_path = item.get("source_path")
        if src_path:
            line += f"\n   Path: {src_path}"
        results.append(line)

    if not results:
        return f"No results found for query: '{query}'"

    header = f"=== MRL Search Results ({len(results)} matches for: '{query}') ==="
    if filter_type:
        header += f" [Filter: {filter_type}]"
    if max_age_days is not None:
        header += f" [MaxAge: {max_age_days}d]"
    return header + "\n\n" + "\n\n".join(results)


@mcp.tool()
def mrl_search(
    query: str,
    top_k: int = 10,
    filter_type: Optional[str] = None,
    max_age_days: Optional[int] = None,
    include_all: bool = False,
    use_hybrid: bool = True,
) -> str:
    """
    Search active workspace semantic memory (hybrid dense cosine + BM25 RRF) for past work, decisions, pitfalls, and research. Use INSTEAD OF grep over brain/ and knowledge/. Do NOT use for: call graphs (use graphify), skills (use mrl_search_skills), or the static books/archive corpus (use mrl_search_books).
    Args:
        query: Search text.
        top_k: Results (default 10, max 50).
        filter_type: Category, e.g. brain, knowledge, research, book, or all.
        max_age_days: Max source age in days.
        include_all: Also search tool/skill/rules/book.
        use_hybrid: Fuse dense cosine similarity with BM25 lexical matching via Reciprocal Rank Fusion (default True).
    """
    if not query or not query.strip():
        return "Error: Search query cannot be empty."

    filter_norm = filter_type.strip().lower() if filter_type else None
    try:
        if filter_norm == "book" and BOOKS_INDEX_PATH.is_file():
            index, matrix, keys = _ensure_books_index()
        else:
            index, matrix, keys = _ensure_index()
    except Exception as e:
        return f"Error loading index: {e}"

    return _run_search(
        index, matrix, keys,
        query=query, top_k=top_k, filter_type=filter_type,
        max_age_days=max_age_days, include_all=include_all, use_hybrid=use_hybrid,
    )


@mcp.tool()
def mrl_search_books(query: str, top_k: int = 10, use_hybrid: bool = True) -> str:
    """
    Search the lazily loaded static books/reference archive corpus (mrl_books_index.pkl). Use INSTEAD OF mrl_search or raw grep over archived fiction craft or large static corpora. Do NOT use for: active engineering memory, pitfalls, skills, or codebase structure (use mrl_search or graphify).
    """
    if not query or not query.strip():
        return "Error: Search query cannot be empty."
    try:
        index, matrix, keys = _ensure_books_index()
    except Exception as e:
        return f"Error loading books index: {e}"
    return _run_search(
        index, matrix, keys,
        query=query, top_k=top_k, filter_type=None,
        include_all=True, use_hybrid=use_hybrid,
    )


@mcp.tool()
def mrl_search_skills(query: str, top_k: int = 5) -> str:
    """
    Search exclusively across active and archived SKILL.md cards in the MRL index to discover the right K3 skill for a task.
    Use INSTEAD OF manually browsing .agent/skills/ when looking up workflow or domain skills.
    Do NOT use for: past conversation recall (use mrl_search) or current code structure (use graphify).
    """
    return mrl_search(query=query, top_k=top_k, filter_type="skill")


@mcp.tool()
def mrl_index_stats() -> str:
    """
    Return telemetry and category breakdown for the active K3 MRL index (and static Books archive metadata).
    Use INSTEAD OF manually inspecting mrl_index.pkl when checking index health or corpus distribution.
    Do NOT use for: searching memory content (use mrl_search) or code graph stats (use graphify.graph_stats).
    """
    try:
        index, matrix, keys = _ensure_index()
    except Exception as e:
        return f"Index unavailable: {e}"

    categories = {}
    for k in keys:
        cat = _classify_key(k)
        categories[cat] = categories.get(cat, 0) + 1

    file_size_mb = DEFAULT_INDEX_PATH.stat().st_size / (1024 * 1024)
    matrix_mb = matrix.nbytes / (1024 * 1024)

    lines = [
        "=== K3 MRL Memory Index Telemetry ===",
        f"Path: {DEFAULT_INDEX_PATH}",
        f"File Size: {file_size_mb:.1f} MB",
        f"Total Vectors: {len(keys):,}",
        f"Vector Dimension: {TARGET_DIMENSION} (MRL normalized)",
        f"Matrix RAM Cache: {matrix_mb:.1f} MB",
        f"Initial Load Time: {_LAST_LOAD_TIME:.2f}s",
    ]
    meta_file = DEFAULT_INDEX_PATH.with_name("mrl_index.meta.json")
    if meta_file.is_file():
        try:
            meta_info = json.loads(meta_file.read_text(encoding="utf-8-sig"))
            if meta_info.get("model"):
                lines.append(f"Embedding Model: {meta_info['model']} (updated: {meta_info.get('updated', 'unknown')})")
        except Exception:
            pass
    if BOOKS_INDEX_PATH.is_file():
        books_mb = BOOKS_INDEX_PATH.stat().st_size / (1024 * 1024)
        books_vecs = "unloaded"
        books_meta = BOOKS_INDEX_PATH.with_name("mrl_books_index.meta.json")
        if books_meta.is_file():
            try:
                bm = json.loads(books_meta.read_text(encoding="utf-8-sig"))
                books_vecs = f"{bm.get('vectors', '?'):,} vectors ({bm.get('model', '')})"
            except Exception:
                pass
        lines.append(f"Books Archive (lazy): {BOOKS_INDEX_PATH.name} ({books_mb:.1f} MB, {books_vecs})")
    lines.append("\nCorpus Breakdown:")
    for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
        pct = (count / len(keys)) * 100
        lines.append(f"  - {cat.capitalize():<12}: {count:>6,} chunks ({pct:.1f}%)")

    return "\n".join(lines)


def _warmup_embed_server_bg() -> None:
    """Warm local RTX 5080 EmbeddingGemma 2 daemon on MCP startup without blocking or failing server boot."""
    try:
        _ensure_local_embed_server()
    except Exception as exc:
        print(f"[k3-mrl-memory] background embed warmup skipped: {exc}", file=sys.stderr)


if __name__ == "__main__":
    import threading

    threading.Thread(target=_warmup_embed_server_bg, daemon=True).start()
    mcp.run()


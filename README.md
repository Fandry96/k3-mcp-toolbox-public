# K3 MCP Toolbox & Antigravity Logicware

> **"Production Middleware for the Agentic Era."**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![MCP Ready](https://img.shields.io/badge/MCP-Ready-green.svg)](https://modelcontextprotocol.io)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests Passing](https://img.shields.io/badge/tests-49%2F49%20fleet%20%7C%209%2F9%20MRL%20%7C%208%2F8%20SDK-brightgreen.svg)]()

Production-tested MCP servers, local GPU embedding daemons, and agentic primitives for coding agents on Windows and Linux.

---

## ⚡ v2 Architecture Highlights

1. **Local GPU Semantic Memory (`k3-mrl-memory` + `ensure_embed_server.py`)**:
   - Powered by **EmbeddingGemma 2 (`embeddinggemma-2-Q8_0.gguf`, 768-dim MRL)** via `llama-server` on `http://127.0.0.1:8082/v1/embeddings` (`--batch-size 4096 --ubatch-size 4096 --parallel 2`, avoiding non-causal ubatch overflow and FP16 NaN traps).
   - **Hot / Cold Index Split**: Active workspace memory (`mrl_index.pkl`, ~3.7K vectors, `0.02s–0.10s` load) stays memory-hot while large static reference archives (`mrl_books_index.pkl`, 26K+ vectors) load lazily only on `mrl_search_books()`.
   - **Hybrid Dense + Okapi BM25 RRF** with non-blocking daemon warmup on MCP startup (`_warmup_embed_server_bg`) so Windows Job Object restarts auto-recover cleanly.
2. **OS & Runtime Sentinel (`k3-agent-ops`)**: Surgically reaps orphaned test browsers and frees locked dev ports without killing active IDE sessions.
3. **Subagent Git Worktree Isolation (`k3-worktree-ops`)**: Spins up and merges isolated `.worktrees/<branch>` worktrees with strict binary allowlists and conflict rollbacks.
4. **Secure Document Intelligence (`k3-doc-intel`)**: Ingests PDFs and DOCX files with a custom `_RestrictedUnpickler` whitelist blocking arbitrary pickle execution.
5. **Local LLM Lifecycle (`k3-local-llm`)**: Manages local `llama-server` daemons and GGUF models with VRAM envelope guards.
6. **Clean Multi-Repo Sync (`scripts/index_sync_example.py`)**: Reference pattern pairing local GPU MRL incremental indexing with Graphify AST split/merge sync.

---

## 🛠️ Setup & Offline Verification

### 1. Install Python Dependencies
```bash
pip install -r k3-mcp-toolbox/requirements.txt
pip install -e antigravity-logicware
```

### 2. Download EmbeddingGemma 2 (`Q8_0`) & Check `llama-server`
```bash
# Downloads ggml-org/embeddinggemma-2-GGUF (Q8_0, never FP16) and prints binary install path
python k3-mcp-toolbox/scripts/setup_llama_server.py

# Boot & verify 768-dim finite output on 127.0.0.1:8082
python k3-mcp-toolbox/scripts/ensure_embed_server.py
```

### 3. Run All Offline Verification Suites
```bash
python k3-mcp-toolbox/test_mcp_fleet.py
python k3-mcp-toolbox/test_mrl_memory.py
python antigravity-logicware/test_flash38.py
```

---

## 📦 Repository Contents

### `k3-mcp-toolbox/servers/`
| Server | Tools Exposed | Description |
|---|---|---|
| **`k3_mrl_memory.py`** | `mrl_search`, `mrl_search_books`, `mrl_search_skills`, `mrl_index_stats` | Local EmbeddingGemma 2 + Okapi BM25 RRF vector search with hot active index and lazy static archive loading. |
| **`k3_agent_ops.py`** | `ops_kill_zombies`, `ops_check_ports`, `ops_free_port`, `ops_system_health` | Windows process watchdog (PowerShell/CIM), port conflict scanner, and resource telemetry. |
| **`k3_worktree_ops.py`** | `worktree_list`, `worktree_create`, `worktree_diff`, `worktree_cleanup`, `worktree_merge_and_cleanup` | Isolated git worktree manager with strict verify-command allowlists. |
| **`k3_doc_intel.py`** | `doc_extract_text`, `doc_chunk_and_embed`, `doc_search`, `doc_list_ingested` | PDF/DOCX extraction, boundary chunking, and `_RestrictedUnpickler` safety. |
| **`k3_local_llm.py`** | `local_models_list`, `local_server_status`, `local_server_start`, `local_server_stop`, `local_embed`, `local_complete`, `local_model_download` | Local GGUF discovery and `llama-server` daemon lifecycle with VRAM guardrails. |
| **`k3_forge.py`** | `forge_status`, `forge_choreograph`, `forge_draft`, `forge_lint`, `forge_revise`, `forge_critique`, `forge_describe`, `forge_scan_repetitions` | Optional StoryForge narrative drafting & deterministic prose linter integration. |

### `k3-mcp-toolbox/scripts/`
- `ensure_embed_server.py` — Health probe + detached CUDA/Vulkan `llama-server` launcher with finite 768-dim verification.
- `setup_llama_server.py` — Fetches `embeddinggemma-2-Q8_0.gguf` and guides `llama.cpp` server binary placement.
- `index_sync_example.py` — Portable MRL + split Graphify multi-repo sync template.

---

## 📄 License

MIT License — see [LICENSE](./LICENSE) for details.

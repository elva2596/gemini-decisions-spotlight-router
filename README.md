# WorkSpace Hub Spotlight · Gemini Decisions API Router MVP (250 CTAs)

A bilingual (`中 / EN`) Spotlight-style Deep Link router demo over **250 enterprise CTAs across 10 domains**, built to evaluate **Gemini Decisions API** (`gemini-decision-1`, `0` output tokens, calibrated probability distributions) alongside local BM25/Embedding recall and schema-driven parameter extraction (`gemini-3.5-flash-lite`).

## Architecture Overview

| Stage | Component | Responsibility |
|---|---|---|
| **Layer 0** | [recall.py](recall.py) & [router.py](router.py) | Exact-match shortcut cache (`title_zh` / `title_en` for no-param CTAs) + per-mode LRU result cache |
| **Layer 1** | [recall.py](recall.py) | In-memory bilingual BM25 Top-10 recall + optional resumable disk-cached `gemini-embedding-001` hybrid search (graceful BM25 fallback under rate limits) |
| **Layer 2** | [router.py](router.py) | `decisions.create` (`gemini-decision-1`) evaluating `in_scope` (`noul`) + `target_cta` (`choice`) with **0 output tokens** and calibrated threshold gating (`>= 0.72` navigate vs Top-3 disambiguation vs out-of-scope rejection) |
| **Layer 3** | [router.py](router.py) | Stratified parameter extraction: skipped for no-param CTAs, folded inline for pure enums, `<1ms` regex for structured IDs/links/phones, and speculative parallel JSON-schema extraction for open text |
| **Guardrails** | [cta_catalog.py](cta_catalog.py) & [router.py](router.py) | Backend-only URL template assembly & URL encoding, `null` on missing required params (inline completion form / `fallback_url`), and mandatory confirmation (`auto_navigate = false`) on sensitive actions |

## Project Files

- [app.py](app.py) — FastAPI server (`/api/config`, `/api/catalog`, `/api/route`, `/api/assemble`, `/api/embeddings/*`)
- [router.py](router.py) — Routing engine (Mode A: BM25 + Decisions, Mode B: Hybrid + Decisions, Mode C: 1-call 12-question parallel scan across all 250 CTAs)
- [recall.py](recall.py) — Bilingual tokenizer, BM25 index, resumable disk-cached embeddings, and exact-match cache
- [client_pool.py](client_pool.py) — Thread-safe `genai.Client` connection pooling
- [cta_catalog.py](cta_catalog.py) & [cta_i18n.py](cta_i18n.py) — 250 bilingual CTAs across 10 domains (63 parameter schemas, 14 guarded actions)
- [static/index.html](static/index.html) — Dual-pane bilingual UI (Simulated Client Webview + Dark X-Ray Decision Inspector + 250-CTA Catalog drawer)

## Quick Start

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-api-key"   # optional: or paste into the UI topbar input (browser memory only)
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open:
- Chinese UI: `http://127.0.0.1:8000/`
- English UI: `http://127.0.0.1:8000/?lang=en`
- 250-CTA Registry Drawer: `http://127.0.0.1:8000/?lang=en#catalog`

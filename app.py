"""FastAPI server for the WorkSpace Hub Spotlight Deep Link Router MVP."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cta_catalog import CTA_BY_ID, CTA_CATALOG, DOMAINS
from recall import recall_engine
from router import DECISION_MODEL, PARAM_EXTRACT_MODEL, _resolve_api_key, assemble_deep_link, route_spotlight_query

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="WorkSpace Hub Spotlight Deep Link Router (Gemini Decisions API MVP)")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class RouteRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    mode: str = Field(
        default="recall_decision",
        pattern="^(recall_decision|hybrid_decision|parallel_2level)$",
    )
    use_cache: bool = True
    api_key: str | None = None
    confidence_threshold: float = Field(default=0.72, ge=0.1, le=0.98)


class AssembleRequest(BaseModel):
    cta_id: str
    params: dict[str, Any] = Field(default_factory=dict)


class WarmupRequest(BaseModel):
    api_key: str | None = None


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
def get_config() -> dict[str, Any]:
    with_params = sum(1 for c in CTA_CATALOG if c["params"])
    sensitive = sum(1 for c in CTA_CATALOG if not c["auto_navigate"])
    return {
        "has_env_api_key": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "decision_model": DECISION_MODEL,
        "param_model": PARAM_EXTRACT_MODEL,
        "total_ctas": len(CTA_CATALOG),
        "total_domains": len(DOMAINS),
        "parameterized_ctas": with_params,
        "sensitive_ctas": sensitive,
        "domains": DOMAINS,
        "embedding_status": recall_engine.get_embedding_status(),
    }


@app.get("/api/embeddings/status")
def get_embedding_status() -> dict[str, Any]:
    return recall_engine.get_embedding_status()


@app.post("/api/embeddings/warmup")
def warmup_embeddings(req: WarmupRequest) -> dict[str, Any]:
    try:
        key = _resolve_api_key(req.api_key)
        return recall_engine.start_background_embedding_build(key)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/catalog")
def get_catalog(domain: str | None = None, q: str | None = None) -> dict[str, Any]:
    items = CTA_CATALOG
    if domain and domain != "all":
        items = [c for c in items if c["domain"] == domain]
    if q:
        ql = q.strip().lower()
        items = [
            c
            for c in items
            if ql in c["title"].lower()
            or ql in c["description"].lower()
            or ql in c.get("description_zh", "").lower()
            or ql in c["id"].lower()
            or any(ql in ex.lower() for ex in c["examples"])
        ]
    return {"total": len(items), "items": items}


@app.post("/api/route")
def api_route(req: RouteRequest) -> dict[str, Any]:
    try:
        return route_spotlight_query(
            query=req.query,
            mode=req.mode,
            use_cache=req.use_cache,
            api_key=req.api_key,
            confidence_threshold=req.confidence_threshold,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        msg = str(e)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            raise HTTPException(
                status_code=429,
                detail=f"Gemini API 配额限流 (429 RESOURCE_EXHAUSTED)，请稍后重试或切换模式A/C。原始信息: {msg}",
            )
        raise HTTPException(status_code=500, detail=f"API 调用失败: {e}")


@app.post("/api/assemble")
def api_assemble(req: AssembleRequest) -> dict[str, Any]:
    cta = CTA_BY_ID.get(req.cta_id)
    if not cta:
        raise HTTPException(status_code=404, detail=f"Unknown CTA ID: {req.cta_id}")
    result = assemble_deep_link(cta, req.params)
    return {
        "action": (
            "missing_params"
            if not result["ok"]
            else ("navigate" if cta["auto_navigate"] else "confirm")
        ),
        "cta": cta,
        "url": result.get("url") or result.get("fallback_url"),
        "extracted_params": result["resolved_params"],
        "missing_params": result["missing_params"],
    }

"""WorkSpace Hub Spotlight routing engine powered by Gemini Decisions API + Interactions API."""

from __future__ import annotations

import copy
import os
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any
from urllib.parse import quote

from client_pool import get_genai_client
from cta_catalog import CTA_BY_ID, CTAS_BY_DOMAIN, DOMAINS
from recall import _normalize_query, recall_engine

DECISION_MODEL = "gemini-decision-1"
PARAM_EXTRACT_MODEL = "gemini-3.5-flash-lite"

_SPEC_EXECUTOR = ThreadPoolExecutor(max_workers=6, thread_name_prefix="spec-param")
_CACHE_LOCK = threading.Lock()
_RESULT_CACHE: OrderedDict[tuple[str, str, float], tuple[float, dict[str, Any]]] = OrderedDict()
_RESULT_CACHE_MAX = 512
_RESULT_CACHE_TTL_SEC = 600.0

_MEETING_ID_RE = re.compile(r"(?<!\d)(\d[\d\s-]{7,13}\d)(?!\d)")
_PASSCODE_RE = re.compile(r"(?:密码|口令|passcode|pwd|pin)\s*[:：=]?\s*([A-Za-z0-9_-]{2,20})", re.IGNORECASE)
_URL_RE = re.compile(r"(https?://[^\s\"'<>]+)", re.IGNORECASE)
_EMAIL_RE = re.compile(r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")
_PHONE_RE = re.compile(r"(?:(?<!\d)(\+?\d[\d\s\-()]{5,18}\d)(?!\d)|(?:分机|ext\.?|extension)\s*[:：#]?\s*(\d{2,6}))", re.IGNORECASE)
_MONTH_RE = re.compile(r"(20\d{2})[-/年](\d{1,2})")


def _resolve_api_key(override_key: str | None = None) -> str:
    key = (override_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError(
            "未配置 GEMINI_API_KEY。请在页面右上角输入你的 Google AI Studio API Key，或在环境变量中设置 GEMINI_API_KEY。"
        )
    if not key.isascii():
        raise ValueError(
            "GEMINI_API_KEY 格式无效：包含非英文字符（例如中文或全角符号），请重新粘贴纯 AIza... 英文密钥。"
        )
    return key


def _is_pure_enum_cta(cta: dict[str, Any]) -> bool:
    params = cta.get("params") or {}
    return bool(params) and all("enum" in spec for spec in params.values())


def _try_regex_extract(query: str, cta: dict[str, Any]) -> dict[str, Any] | None:
    """Fast deterministic parameter extraction (<1ms) for structured formats.

    Returns a dict when regex cleanly handles this CTA (even if a required field is
    absent, e.g. no digits in query for `mtg_join_by_id`), or None to defer to LLM.
    """
    cid = cta["id"]
    if cid == "mtg_join_by_id":
        m = _MEETING_ID_RE.search(query)
        meeting_id = re.sub(r"[\s-]", "", m.group(1)) if m else None
        if meeting_id and not (9 <= len(meeting_id) <= 11):
            meeting_id = None
        pwd_m = _PASSCODE_RE.search(query)
        passcode = pwd_m.group(1) if pwd_m else None
        return {"meeting_id": meeting_id, "passcode": passcode}

    if cid == "mtg_join_from_link":
        m = _URL_RE.search(query)
        return {"invite_url": m.group(1) if m else None}

    if cid == "phone_dial_number":
        m = _PHONE_RE.search(query)
        number = (m.group(1) or m.group(2)) if m else None
        if number:
            number = re.sub(r"[\s()]", "", number)
        return {"phone_number": number}

    if cid == "contacts_invite_external":
        m = _EMAIL_RE.search(query)
        if m:
            return {"email": m.group(1)}
        # If there's no @ email, might just be "邀请外部联系人" (optional param)
        return {"email": None}

    if cid == "set_download_invoices":
        m = _MONTH_RE.search(query)
        if m:
            return {"month": f"{m.group(1)}-{int(m.group(2)):02d}"}
        if not any(tok in query for tok in ("月", "month", "last", "上")):
            return {"month": None}
        return None

    return None


def _get_lru_cache(mode: str, query: str, threshold: float) -> dict[str, Any] | None:
    key = (mode, _normalize_query(query), round(threshold, 2))
    now = time.time()
    with _CACHE_LOCK:
        entry = _RESULT_CACHE.get(key)
        if not entry:
            return None
        ts, payload = entry
        if now - ts > _RESULT_CACHE_TTL_SEC:
            _RESULT_CACHE.pop(key, None)
            return None
        _RESULT_CACHE.move_to_end(key)
        return copy.deepcopy(payload)


def _set_lru_cache(mode: str, query: str, threshold: float, payload: dict[str, Any]) -> None:
    key = (mode, _normalize_query(query), round(threshold, 2))
    with _CACHE_LOCK:
        _RESULT_CACHE[key] = (time.time(), copy.deepcopy(payload))
        _RESULT_CACHE.move_to_end(key)
        while len(_RESULT_CACHE) > _RESULT_CACHE_MAX:
            _RESULT_CACHE.popitem(last=False)


def assemble_deep_link(cta: dict[str, Any], raw_params: dict[str, Any]) -> dict[str, Any]:
    """Safely validate parameters and render URL from backend template only."""
    params_spec = cta.get("params", {})
    resolved: dict[str, Any] = {}
    missing: list[str] = []

    for name, spec in params_spec.items():
        val = raw_params.get(name)
        if val is not None and isinstance(val, str):
            val = val.strip()
        if val in (None, ""):
            if spec.get("required"):
                missing.append(name)
            else:
                resolved[name] = spec.get("default", "")
        else:
            enum_vals = spec.get("enum")
            if enum_vals and str(val) not in [str(e) for e in enum_vals]:
                if spec.get("required"):
                    missing.append(name)
                else:
                    resolved[name] = spec.get("default", "")
            else:
                resolved[name] = val

    if missing:
        return {
            "ok": False,
            "missing_params": missing,
            "resolved_params": resolved,
            "fallback_url": cta.get("fallback_url"),
        }

    encoded = {k: quote(str(v), safe="") for k, v in resolved.items()}
    url = cta["url_template"].format(**encoded)
    return {
        "ok": True,
        "url": url,
        "resolved_params": resolved,
        "missing_params": [],
    }


def _extract_params_with_llm(
    query: str,
    cta: dict[str, Any],
    api_key: str,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Step 3: On-demand structured parameter extraction using gemini-3.5-flash-lite."""
    import json

    t0 = time.perf_counter()
    params_spec = cta["params"]

    properties: dict[str, Any] = {}
    for pname, spec in params_spec.items():
        ptype = spec.get("type", "string")
        prop: dict[str, Any] = {
            "type": [ptype, "null"],
            "description": spec.get("description", ""),
        }
        if spec.get("enum"):
            prop["enum"] = [*spec["enum"], None]
        properties[pname] = prop

    json_schema = {
        "type": "object",
        "properties": properties,
        "required": list(params_spec.keys()),
        "additionalProperties": False,
    }

    prompt = (
        f"Target WorkSpace Hub action: {cta['title']} ({cta['description']})\n"
        f"User input: {query}\n\n"
        "Extract ONLY parameters explicitly stated or unambiguously implied by the user input. "
        "If a parameter is NOT mentioned by the user, return null. NEVER invent or guess IDs, numbers, emails, or names."
    )

    gen_client = get_genai_client(api_key)
    interaction = gen_client.interactions.create(
        model=PARAM_EXTRACT_MODEL,
        input=prompt,
        generation_config={"thinking_level": "minimal"},
        response_format={
            "type": "text",
            "mime_type": "application/json",
            "schema": json_schema,
        },
        store=False,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    raw_text = interaction.output_text or "{}"
    extracted = json.loads(raw_text)

    usage_info = {}
    if getattr(interaction, "usage", None):
        usage_info = {
            "input_tokens": getattr(interaction.usage, "total_input_tokens", 0) or 0,
            "output_tokens": getattr(interaction.usage, "total_output_tokens", 0) or 0,
        }
    return extracted, elapsed_ms, usage_info


def route_spotlight_query(
    query: str,
    mode: str = "recall_decision",
    use_cache: bool = True,
    api_key: str | None = None,
    confidence_threshold: float = 0.72,
) -> dict[str, Any]:
    """Execute the full WorkSpace Hub Spotlight Deep Link routing pipeline."""
    t_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Layer 0: Exact fast cache + per-mode LRU query cache (<1ms)
    # ------------------------------------------------------------------
    if use_cache:
        t0 = time.perf_counter()
        cached_cta = recall_engine.check_fast_cache(query)
        if cached_cta is not None:
            cache_ms = round((time.perf_counter() - t0) * 1000, 2)
            return {
                "action": "navigate" if cached_cta["auto_navigate"] else "confirm",
                "cta": cached_cta,
                "url": cached_cta["url_template"],
                "extracted_params": {},
                "missing_params": [],
                "candidates": [],
                "trace": {
                    "mode": mode,
                    "cache_hit": True,
                    "cache_source": "exact_title",
                    "param_strategy": "none",
                    "timings_ms": {
                        "cache": cache_ms,
                        "recall": 0.0,
                        "decision_api": 0.0,
                        "param_extract": 0.0,
                        "total": round((time.perf_counter() - t_start) * 1000, 2),
                    },
                    "decision_usage": None,
                    "param_usage": None,
                    "recalled_candidates": [],
                    "in_scope": None,
                    "domain_decision": None,
                    "top_probabilities": [],
                },
            }

        lru_hit = _get_lru_cache(mode, query, confidence_threshold)
        if lru_hit is not None:
            cache_ms = round((time.perf_counter() - t0) * 1000, 2)
            lru_hit["trace"]["cache_hit"] = True
            lru_hit["trace"]["cache_source"] = "lru_result"
            lru_hit["trace"]["timings_ms"]["cache"] = cache_ms
            lru_hit["trace"]["timings_ms"]["recall"] = 0.0
            lru_hit["trace"]["timings_ms"]["decision_api"] = 0.0
            lru_hit["trace"]["timings_ms"]["param_extract"] = 0.0
            lru_hit["trace"]["timings_ms"]["total"] = round((time.perf_counter() - t_start) * 1000, 2)
            return lru_hit

    trace: dict[str, Any] = {
        "mode": mode,
        "cache_hit": False,
        "cache_source": None,
        "param_strategy": "none",
        "timings_ms": {
            "cache": 0.0,
            "recall": 0.0,
            "decision_api": 0.0,
            "param_extract": 0.0,
            "total": 0.0,
        },
        "decision_usage": None,
        "param_usage": None,
        "recalled_candidates": [],
        "in_scope": None,
        "domain_decision": None,
        "top_probabilities": [],
    }

    resolved_key = _resolve_api_key(api_key)
    decision_client = get_genai_client(resolved_key, api_version="v1beta")

    spec_future: Future | None = None
    spec_cta_id: str | None = None
    inline_enum_keys: dict[str, dict[str, str]] = {}

    # ------------------------------------------------------------------
    # Mode A / B: Step 1 Recall + Step 2 Decisions API (+ Speculative / Inline Enum)
    # ------------------------------------------------------------------
    if mode in ("recall_decision", "hybrid_decision"):
        if mode == "hybrid_decision":
            candidates, recall_ms, hybrid_status = recall_engine.recall_hybrid(
                query, api_key=resolved_key, top_k=10
            )
            trace["hybrid_status"] = hybrid_status
        else:
            candidates, recall_ms = recall_engine.recall_bm25(query, top_k=10)

        trace["timings_ms"]["recall"] = recall_ms
        trace["recalled_candidates"] = [
            {
                "id": c["id"],
                "title": c["title"],
                "domain": c["domain"],
                "score": c.get("_recall_score", 0),
            }
            for c in candidates
        ]

        criteria = {c["id"]: f"{c['title']}: {c['description']}" for c in candidates}
        criteria["other"] = "None of the listed WorkSpace Hub actions match what the user wants."

        questions: dict[str, Any] = {
            "in_scope": {
                "type": "noul",
                "instructions": (
                    "Is the user trying to open a page, adjust a setting, search workspace data, "
                    "or trigger a feature/action inside WorkSpace Hub?"
                ),
                "criteria": {
                    "true_description": "A command, search, navigation, or settings request related to WorkSpace meetings, chat, phone, mail, calendar, docs, whiteboards, AI, clips, webinars, contacts, apps, or account.",
                    "false_description": "Unrelated general knowledge trivia, casual chitchat, weather, math, or off-topic text.",
                },
            },
            "target_cta": {
                "type": "choice",
                "instructions": "Which WorkSpace Hub deep link action best matches the user's request?",
                "criteria": criteria,
            },
        }

        # Optimization: inject enum parameter choices into the SAME Decisions API call
        # for pure-enum CTAs in top-3 recalled candidates (0 extra RTT, 0 output tokens).
        enum_injected = 0
        for cand in candidates[:3]:
            if _is_pure_enum_cta(cand) and enum_injected < 2:
                enum_injected += 1
                param_map: dict[str, str] = {}
                for pname, spec in cand["params"].items():
                    qkey = f"ep__{cand['id']}__{pname}"[:64]
                    opt_criteria = {str(opt): "" for opt in spec["enum"]}
                    opt_criteria["unspecified"] = "The user did not specify or imply any option."
                    questions[qkey] = {
                        "type": "choice",
                        "instructions": (
                            f"For WorkSpace Hub action '{cand['title']}', what value for '{pname}' "
                            f"({spec.get('description', '')}) did the user specify?"
                        ),
                        "criteria": opt_criteria,
                    }
                    param_map[pname] = qkey
                inline_enum_keys[cand["id"]] = param_map

        # Optimization: speculative parallel LLM param extraction for top-1 recalled CTA
        # when it has free-text params not covered by regex or inline enum.
        if candidates:
            top_cand = candidates[0]
            if (
                top_cand.get("params")
                and not _is_pure_enum_cta(top_cand)
                and _try_regex_extract(query, top_cand) is None
            ):
                spec_cta_id = top_cand["id"]
                spec_future = _SPEC_EXECUTOR.submit(
                    _extract_params_with_llm, query, top_cand, resolved_key
                )

        t_dec = time.perf_counter()
        dec_resp = decision_client.decisions.create(
            model=DECISION_MODEL,
            input=query,
            questions=questions,
        )
        trace["timings_ms"]["decision_api"] = round((time.perf_counter() - t_dec) * 1000, 2)

        in_scope_ans = dec_resp.answers["in_scope"]
        target_ans = dec_resp.answers["target_cta"]
        chosen_id = target_ans.choice
        chosen_conf = float(target_ans.confidence)
        probs = dict(target_ans.probabilities or {})

    # ------------------------------------------------------------------
    # Mode C: Single-Request Parallel 2-Level Decisions (All 250 CTAs in 1 RTT)
    # ------------------------------------------------------------------
    elif mode == "parallel_2level":
        questions = {
            "in_scope": {
                "type": "noul",
                "instructions": (
                    "Is the user trying to open a page, adjust a setting, search workspace data, "
                    "or trigger a feature/action inside WorkSpace Hub?"
                ),
            },
            "domain": {
                "type": "choice",
                "instructions": "Which WorkSpace Hub product domain best fits the user's request?",
                "criteria": {
                    **{d: info["description"] for d, info in DOMAINS.items()},
                    "other": "Not related to any WorkSpace Hub domain.",
                },
            },
        }
        for domain_id, items in CTAS_BY_DOMAIN.items():
            questions[f"cta_{domain_id}"] = {
                "type": "choice",
                "instructions": f"Assuming the user wants a feature in {DOMAINS[domain_id]['name']}, which specific action matches best?",
                "criteria": {c["id"]: f"{c['title']}: {c['description']}" for c in items},
            }

        t_dec = time.perf_counter()
        dec_resp = decision_client.decisions.create(
            model=DECISION_MODEL,
            input=query,
            questions=questions,
        )
        trace["timings_ms"]["decision_api"] = round((time.perf_counter() - t_dec) * 1000, 2)

        in_scope_ans = dec_resp.answers["in_scope"]
        domain_ans = dec_resp.answers["domain"]
        domain_probs_sorted = sorted(
            (domain_ans.probabilities or {}).items(), key=lambda x: x[1], reverse=True
        )[:5]
        trace["domain_decision"] = {
            "choice": domain_ans.choice,
            "confidence": round(float(domain_ans.confidence), 4),
            "top_domains": [
                {"id": k, "name": DOMAINS.get(k, {}).get("name", k), "prob": round(float(v), 4)}
                for k, v in domain_probs_sorted
            ],
        }

        if domain_ans.choice == "other":
            chosen_id = "other"
            chosen_conf = float(domain_ans.confidence)
            probs = {"other": chosen_conf}
        else:
            sub_ans = dec_resp.answers[f"cta_{domain_ans.choice}"]
            chosen_id = sub_ans.choice
            chosen_conf = float(domain_ans.confidence) * float(sub_ans.confidence)
            probs = dict(sub_ans.probabilities or {})
    else:
        raise ValueError(f"Unsupported routing mode: {mode}")

    usage = getattr(dec_resp, "usage", None)
    if usage:
        trace["decision_usage"] = {
            "total_input_tokens": getattr(usage, "total_input_tokens", 0) or 0,
            "total_output_tokens": getattr(usage, "total_output_tokens", 0) or 0,
            "total_tokens": getattr(usage, "total_tokens", 0) or 0,
        }

    trace["in_scope"] = {
        "noul": round(float(in_scope_ans.noul), 4),
        "confidence": round(float(in_scope_ans.confidence), 4),
    }

    sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
    trace["top_probabilities"] = [
        {
            "id": k,
            "title": CTA_BY_ID[k]["title"] if k in CTA_BY_ID else "其他 / 不匹配 (other)",
            "domain": CTA_BY_ID[k]["domain"] if k in CTA_BY_ID else "other",
            "prob": round(float(v), 4),
        }
        for k, v in sorted_probs[:6]
    ]

    # ------------------------------------------------------------------
    # Decision Branching: Out of Scope / Disambiguate / Execute
    # ------------------------------------------------------------------
    if float(in_scope_ans.noul) < 0.45 or chosen_id == "other" or chosen_id not in CTA_BY_ID:
        trace["timings_ms"]["total"] = round((time.perf_counter() - t_start) * 1000, 2)
        res = {
            "action": "not_found",
            "cta": None,
            "url": None,
            "extracted_params": {},
            "missing_params": [],
            "candidates": [],
            "trace": trace,
        }
        if use_cache:
            _set_lru_cache(mode, query, confidence_threshold, res)
        return res

    if chosen_conf < confidence_threshold:
        top3 = [CTA_BY_ID[k] for k, _ in sorted_probs if k in CTA_BY_ID][:3]
        trace["timings_ms"]["total"] = round((time.perf_counter() - t_start) * 1000, 2)
        res = {
            "action": "disambiguate",
            "cta": None,
            "url": None,
            "extracted_params": {},
            "missing_params": [],
            "candidates": top3,
            "trace": trace,
        }
        if use_cache:
            _set_lru_cache(mode, query, confidence_threshold, res)
        return res

    cta = CTA_BY_ID[chosen_id]

    # Case A: No-param CTA -> immediate navigation (0 generative LLM calls)
    if not cta["params"]:
        trace["timings_ms"]["total"] = round((time.perf_counter() - t_start) * 1000, 2)
        res = {
            "action": "navigate" if cta["auto_navigate"] else "confirm",
            "cta": cta,
            "url": cta["url_template"],
            "extracted_params": {},
            "missing_params": [],
            "candidates": [],
            "trace": trace,
        }
        if use_cache:
            _set_lru_cache(mode, query, confidence_threshold, res)
        return res

    # Case B1: Inline-enum parameter extraction from the same Decisions API pass
    if cta["id"] in inline_enum_keys:
        extracted = {}
        for pname, qkey in inline_enum_keys[cta["id"]].items():
            ans_obj = dec_resp.answers.get(qkey)
            val = ans_obj.choice if ans_obj else "unspecified"
            extracted[pname] = None if val == "unspecified" else val
        trace["param_strategy"] = "inline_enum"
        trace["timings_ms"]["param_extract"] = 0.0
    else:
        # Case B2: Deterministic regex fast-path (<1ms, 0 LLM calls)
        t_re = time.perf_counter()
        regex_extracted = _try_regex_extract(query, cta)
        if regex_extracted is not None:
            extracted = regex_extracted
            trace["param_strategy"] = "regex"
            trace["timings_ms"]["param_extract"] = round((time.perf_counter() - t_re) * 1000, 2)
        elif spec_future is not None and spec_cta_id == cta["id"]:
            # Case B3: Speculative parallel LLM extraction hit!
            t_wait = time.perf_counter()
            extracted, raw_param_ms, param_usage = spec_future.result()
            wait_ms = round((time.perf_counter() - t_wait) * 1000, 2)
            trace["param_strategy"] = "llm_speculative"
            trace["timings_ms"]["param_extract"] = wait_ms
            trace["param_raw_ms"] = raw_param_ms
            trace["param_usage"] = param_usage
        else:
            # Case B4: Serial fallback LLM extraction
            extracted, param_ms, param_usage = _extract_params_with_llm(query, cta, resolved_key)
            trace["param_strategy"] = "llm_serial"
            trace["timings_ms"]["param_extract"] = param_ms
            trace["param_usage"] = param_usage

    assembled = assemble_deep_link(cta, extracted)
    trace["timings_ms"]["total"] = round((time.perf_counter() - t_start) * 1000, 2)

    if not assembled["ok"]:
        res = {
            "action": "missing_params",
            "cta": cta,
            "url": assembled.get("fallback_url"),
            "extracted_params": assembled["resolved_params"],
            "missing_params": assembled["missing_params"],
            "candidates": [],
            "trace": trace,
        }
    else:
        res = {
            "action": "navigate" if cta["auto_navigate"] else "confirm",
            "cta": cta,
            "url": assembled["url"],
            "extracted_params": assembled["resolved_params"],
            "missing_params": [],
            "candidates": [],
            "trace": trace,
        }

    if use_cache:
        _set_lru_cache(mode, query, confidence_threshold, res)
    return res

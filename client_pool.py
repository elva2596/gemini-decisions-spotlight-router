"""Thread-safe connection-reusing cache for google.genai.Client instances."""

from __future__ import annotations

import threading
from google import genai

_LOCK = threading.Lock()
_CLIENTS: dict[tuple[str, str | None], genai.Client] = {}


def get_genai_client(api_key: str, api_version: str | None = None) -> genai.Client:
    """Return a cached genai.Client to preserve httpx connection pools and TLS sessions."""
    cache_key = (api_key, api_version)
    with _LOCK:
        client = _CLIENTS.get(cache_key)
        if client is None:
            if api_version:
                client = genai.Client(
                    api_key=api_key,
                    http_options={"api_version": api_version},
                )
            else:
                client = genai.Client(api_key=api_key)
            _CLIENTS[cache_key] = client
        return client

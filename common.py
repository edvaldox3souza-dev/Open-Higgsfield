"""What every route needs: the current provider and key, and request helpers."""

from __future__ import annotations

import json
import os
import time

from fastapi import Request
from fastapi.responses import JSONResponse

import hosted
from providers import DEFAULT, PROVIDERS, Provider, ProviderError
import library

# keys seen since the app started, so unfinished videos are collected even with the page closed
# (hosted: one entry per visitor and provider, named "<visitor>/<provider>")
seen_keys: dict[str, str] = {}
_seen_at: dict[str, float] = {}
SEEN_TTL = 24 * 3600          # chave vista some depois de 1 dia sem uso (não cresce sem fim)
MAX_JSON_BYTES = 32 * 1024 * 1024   # teto do corpo JSON (referência em data URI cabe; abuso não)


def seen_name(provider_id: str) -> str:
    return f"{library.tenant.get()}/{provider_id}" if hosted.HOSTED else provider_id


def prune_seen_keys() -> None:
    cutoff = time.time() - SEEN_TTL
    for name in [n for n, at in _seen_at.items() if at < cutoff]:
        _seen_at.pop(name, None)
        seen_keys.pop(name, None)


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message}})


def cookie_key(cookies: dict) -> str:
    """The key this browser has saved for its provider, without the server's own key."""
    provider = PROVIDERS.get(cookies.get("oh_provider", ""), PROVIDERS[DEFAULT])
    return cookies.get(f"oh_key_{provider.id}") or ""


def provider_and_key(cookies: dict) -> tuple[Provider, str]:
    provider = PROVIDERS.get(cookies.get("oh_provider", ""), PROVIDERS[DEFAULT])
    key = cookies.get(f"oh_key_{provider.id}") or ("" if hosted.HOSTED else os.environ.get(provider.key_env, ""))
    if key:
        seen_keys[seen_name(provider.id)] = key
        _seen_at[seen_name(provider.id)] = time.time()
    return provider, key


def current(request: Request) -> tuple[Provider, str]:
    return provider_and_key(request.cookies)


def need_key(request: Request) -> tuple[Provider, str]:
    provider, key = current(request)
    if not key:
        raise ProviderError("Add your API key first.", 401)
    return provider, key


async def json_body(request: Request) -> dict:
    """Corpo JSON com teto de tamanho lido em streaming (sem estourar a RAM)."""
    declared = request.headers.get("content-length") or ""
    if declared.isdigit() and int(declared) > MAX_JSON_BYTES:
        raise ProviderError(f"Pedido grande demais (máx. {MAX_JSON_BYTES // 2**20} MB).", 413)
    chunks, total = [], 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_JSON_BYTES:
            raise ProviderError(f"Pedido grande demais (máx. {MAX_JSON_BYTES // 2**20} MB).", 413)
        chunks.append(chunk)
    try:
        body = json.loads(b"".join(chunks) or b"null")
    except ValueError:
        body = None
    if not isinstance(body, dict):
        raise ProviderError("The request body must be a JSON object", 400)
    return body


# ── rate limit básico (token bucket em memória, por IP + tenant) ─────────────────────────
_buckets: dict[str, tuple[float, float]] = {}   # chave -> (tokens, atualizado_em)


def rate_limited(bucket: str, limit_per_minute: int) -> bool:
    """True se estourou. Protege /key (oráculo que queima cota) e as gerações."""
    now = time.time()
    tokens, at = _buckets.get(bucket, (float(limit_per_minute), now))
    tokens = min(float(limit_per_minute), tokens + (now - at) * limit_per_minute / 60.0)
    if len(_buckets) > 5000:      # limpeza: buckets parados há 10 min somem
        for old in [k for k, (_t, seen) in _buckets.items() if now - seen > 600]:
            _buckets.pop(old, None)
    if tokens < 1:
        _buckets[bucket] = (tokens, now)
        return True
    _buckets[bucket] = (tokens - 1, now)
    return False


def client_ip(request: Request) -> str:
    if hosted.HOSTED:   # atrás do proxy do Northflank, o IP real vem no X-Forwarded-For
        forwarded = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
        if forwarded:
            return forwarded
    return request.client.host if request.client else "?"

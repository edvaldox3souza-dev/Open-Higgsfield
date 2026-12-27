"""Cloudflare Workers AI (https://developers.cloudflare.com/workers-ai): imagem,
chat e transcrição dentro da cota gratuita de 10.000 Neurons/dia por conta
(reset 00:00 UTC; no plano Workers Free, ao acabar a cota as chamadas falham,
sem cobrança). Verificado nos docs oficiais em 2026-12-27.

O app só tem um campo de chave por provedor, então o visitante cola no
Settings "account_id:token" — Account ID e token de API com permissão
Workers AI, ambos criados em dash.cloudflare.com. Nada fica embutido no site.

Modelos (todos dentro da cota gratuita):
  - Imagem: @cf/black-forest-labs/flux-1-schnell (prompt + steps; sai quadrada,
    result.image em base64 JPEG)
  - Chat: @cf/meta/llama-3.3-70b-instruct-fp8-fast (reserva econômica:
    @cf/meta/llama-3.1-8b-instruct-fp8-fast)
  - Transcrição: @cf/openai/whisper-large-v3-turbo (audio em base64)
API: POST https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}
com Authorization: Bearer <token>; resposta no envelope {success, result, errors}.
"""

from __future__ import annotations

import base64
import os
import re
from pathlib import Path

import httpx

from .base import Output, Provider, ProviderError, parse_int

API = os.environ.get("CLOUDFLARE_API_URL", "https://api.cloudflare.com/client/v4").rstrip("/")
TIMEOUT = httpx.Timeout(300.0, connect=20.0)
IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell"
CHAT_MODELS = ["@cf/meta/llama-3.3-70b-instruct-fp8-fast",
               "@cf/meta/llama-3.1-8b-instruct-fp8-fast"]
WHISPER_MODEL = "@cf/openai/whisper-large-v3-turbo"
FORMATO = ("Cole no formato account_id:token (Account ID e token de API com "
           "permissão Workers AI, criados em dash.cloudflare.com).")


def _parse_key(key: str) -> tuple[str, str]:
    account_id, sep, token = str(key or "").strip().partition(":")
    account_id, token = account_id.strip(), token.strip()
    if not sep or not re.fullmatch(r"[0-9a-fA-F]{32}", account_id) or len(token) < 20:
        raise ProviderError(f"Chave da Cloudflare em formato inválido. {FORMATO}", 400)
    return account_id, token


class Cloudflare(Provider):
    id = "cloudflare"
    name = "Cloudflare Workers AI (grátis: imagem + agente + transcrição)"
    key_env = "CLOUDFLARE_API_KEY"          # mesmo formato account_id:token
    key_url = "https://dash.cloudflare.com/profile/api-tokens"
    key_placeholder = "account_id:token (dash.cloudflare.com)"
    chat_models = CHAT_MODELS
    transcribe_models = [WHISPER_MODEL]

    def catalog(self, kind: str) -> list[dict]:
        if kind != "image":
            return []                       # Workers AI aqui não gera vídeo
        return [{"key": "flux1schnell", "label": "FLUX.1 Schnell (grátis, cota diária)",
                 "creator": "Black Forest Labs",
                 "providers": [{"slug": IMAGE_MODEL, "provider": "Cloudflare Workers AI (grátis)",
                                "modes": ["text_to_image"], "price": "Grátis (cota diária)",
                                "price_value": 0, "end_image": False, "ratios": ["1:1"],
                                "img_tiers": [], "img_qualities": [], "custom_size": "",
                                "durations": None, "ref_max_total_secs": None, "resolutions": [],
                                "res_prices": None, "ref_video_billed": False,
                                "default_resolution": None, "img_formats": [],
                                "img_backgrounds": [], "img_format_text_only": False}],
                 "search_alias": "cloudflare workers ai flux free gratis"}]

    def options(self) -> dict:
        return {"caps": {}, "auto_locks_duration": [], "auto_upscale": [], "draft": [],
                "ultrawide": [], "seed": [IMAGE_MODEL], "no_auto": [], "no_ref_video": [],
                "pinned": False, "prompt_extend": [], "audio": []}

    def video_caps(self, slug: str) -> dict:
        return {}

    async def _call(self, key: str, method: str, path: str, **kwargs) -> dict:
        account_id, token = _parse_key(key)
        url = f"{API}/accounts/{account_id}{path}"
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                resp = await client.request(
                    method, url, headers={"Authorization": f"Bearer {token}"}, **kwargs)
        except httpx.HTTPError as exc:
            raise ProviderError(f"Cloudflare não respondeu: {exc}", 502) from exc
        try:
            data = resp.json()
        except ValueError:
            data = {}
        if resp.status_code >= 400 or (isinstance(data, dict) and data.get("success") is False):
            errors = data.get("errors") if isinstance(data, dict) else None
            msg = "; ".join(str(e.get("message") or e) for e in errors
                            if isinstance(e, dict)) if isinstance(errors, list) else ""
            if resp.status_code in (401, 403):
                raise ProviderError(
                    f"Cloudflare recusou o acesso ({resp.status_code}): {msg or 'token inválido'}. "
                    f"Confira o Account ID e se o token tem permissão Workers AI. {FORMATO}", 401)
            if resp.status_code == 429 or "neuron" in msg.lower() or "quota" in msg.lower():
                raise ProviderError(
                    "Cota gratuita da Cloudflare esgotada por hoje (10.000 Neurons/dia, "
                    f"reset 00:00 UTC). Detalhe: {msg or resp.status_code}", 429)
            raise ProviderError(
                f"Cloudflare retornou {resp.status_code}: {msg or resp.text[:300]}",
                resp.status_code if resp.status_code >= 400 else 502)
        result = data.get("result") if isinstance(data, dict) else None
        return result if isinstance(result, dict) else {}

    async def check_key(self, key: str) -> None:
        _parse_key(key)                     # formato primeiro, erro claro sem rede
        await self._call(key, "GET", "/ai/models/search",
                         params={"search": "flux-1-schnell", "per_page": 1})

    async def publish_file(self, key: str, path: Path, content_type: str) -> str:
        raise ProviderError("Cloudflare Workers AI não aceita arquivo de referência aqui "
                            "(FLUX.1 Schnell é só texto para imagem).", 400)

    async def generate_image(self, key: str, body: dict) -> list[Output]:
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise ProviderError("Escreva um prompt primeiro.", 400)
        payload: dict = {"prompt": prompt, "steps": 4}   # schnell: prompt+steps (docs)
        if body.get("seed") not in (None, ""):
            payload["seed"] = parse_int(body, "seed", 0, 0, 2**31 - 1)
        outputs: list[Output] = []
        for _ in range(parse_int(body, "n", 1, 1, 4)):
            result = await self._call(key, "POST", f"/ai/run/{IMAGE_MODEL}", json=payload)
            image = result.get("image")
            if not image:
                raise ProviderError("A Cloudflare não retornou imagem. Tente outro prompt.", 502)
            outputs.append(Output(content=base64.b64decode(image), content_type="image/jpeg"))
            if "seed" in payload:
                payload["seed"] += 1
        return outputs

    async def chat(self, key: str, body: dict) -> tuple[int, dict]:
        model = str(body.get("model") or "")
        if model not in CHAT_MODELS:
            model = CHAT_MODELS[0]
        payload: dict = {"messages": body.get("messages") or []}
        for field in ("max_tokens", "temperature", "top_p", "tools"):
            if body.get(field) is not None:
                payload[field] = body[field]
        try:
            result = await self._call(key, "POST", f"/ai/run/{model}", json=payload)
        except ProviderError as exc:
            if model == CHAT_MODELS[0] and exc.status in (429, 502, 503):
                return await self.chat(key, {**body, "model": CHAT_MODELS[1]})
            raise
        message: dict = {"role": "assistant", "content": str(result.get("response") or "")}
        if result.get("tool_calls"):
            message["tool_calls"] = result["tool_calls"]
        usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
        return 200, {"id": "cloudflare", "object": "chat.completion", "model": model,
                     "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                     "usage": usage}

    async def transcribe(self, key: str, model: str, audio: bytes, filename: str) -> dict:
        if len(audio) > 25 * 1024 * 1024:
            raise ProviderError("Áudio grande demais para transcrever na Cloudflare (máx. 25 MB).", 413)
        result = await self._call(key, "POST", f"/ai/run/{WHISPER_MODEL}",
                                  json={"audio": base64.b64encode(audio).decode()})
        segments = [{"start": float(s.get("start") or 0), "end": float(s.get("end") or 0),
                     "text": str(s.get("text") or "")}
                    for s in result.get("segments") or [] if isinstance(s, dict)]
        return {"text": str(result.get("text") or ""),
                "duration": float(result.get("duration") or
                                  (segments[-1]["end"] if segments else 0)),
                "segments": segments}

    def estimate_now(self, key: str, query: dict) -> dict:
        return {"available": True, "total": 0, "max_total": 0,
                "note": "Grátis dentro da cota de 10.000 Neurons/dia (reset 00:00 UTC)"}

    async def estimate(self, key: str, query: dict) -> dict:
        return self.estimate_now(key, query)


provider = Cloudflare()

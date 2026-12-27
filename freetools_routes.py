"""Rotas dos ganhos sem cadastro: Openverse CC, legendas SRT, melhorador de prompt."""

from __future__ import annotations

import hashlib

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

import freetools
import jobs
import library
from common import json_body, need_key
from providers import ProviderError

router = APIRouter()
_srt_cache: dict[str, str] = {}


@router.get("/studio/api/free/openverse")
async def openverse(q: str = "", kind: str = "music", license: str = "cc0"):
    """Música/efeitos Creative Commons sem cadastro (cota anônima por IP, com cache)."""
    return await jobs.run("openverse", "other", "search",
                          lambda: freetools.openverse_search(q, kind, license))


@router.post("/studio/api/free/subtitles")
async def subtitles(request: Request):
    """SRT a partir de uma transcrição já existente (segmentos/palavras) ou de um
    arquivo da biblioteca transcrito com o provedor atual (ex.: Groq Whisper grátis)."""
    body = await json_body(request)
    transcript = body.get("transcript")
    if isinstance(transcript, dict):
        return PlainTextResponse(freetools.srt_from_transcript(transcript),
                                 media_type="application/x-subrip",
                                 headers={"Content-Disposition": 'attachment; filename="legenda.srt"'})
    provider, key = need_key(request)
    if not provider.transcribe_models:
        raise ProviderError(
            f"{provider.name} não transcreve áudio. Troque para Groq (grátis) em Settings.", 400)
    url = str(body.get("url") or "")
    path = library.file_path(url) if url.startswith("/files/") else None
    if not path:
        raise ProviderError("Envie a transcrição ou a URL de um áudio/vídeo da sua biblioteca.", 400)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    cache_key = f"{provider.id}:{digest}"
    if cache_key not in _srt_cache:
        audio = path.read_bytes()
        if len(audio) > 25 * 1024 * 1024:
            raise ProviderError("Arquivo maior que 25 MB: o Whisper gratuito não aceita.", 400)
        last: ProviderError | None = None
        for model in provider.transcribe_models:
            try:
                result = await jobs.run(
                    provider.id, "audio", "transcribe",
                    lambda m=model: provider.transcribe(key, m, audio, path.name),
                    generation=True)
                _srt_cache[cache_key] = freetools.srt_from_transcript(result)
                break
            except ProviderError as exc:
                last = exc
                if exc.status in (401, 402, 403, 429):
                    raise
        else:
            raise last or ProviderError("Não consegui transcrever o áudio.", 502)
        if len(_srt_cache) > 50:
            _srt_cache.pop(next(iter(_srt_cache)))
    return PlainTextResponse(_srt_cache[cache_key], media_type="application/x-subrip",
                             headers={"Content-Disposition": 'attachment; filename="legenda.srt"'})


@router.post("/studio/api/free/enhance-prompt")
async def enhance_prompt(request: Request):
    """Melhora o prompt com o chat já configurado pelo visitante (sem chave nova)."""
    provider, key = need_key(request)
    body = await json_body(request)
    prompt = " ".join(str(body.get("prompt") or "").split())[:2000]
    if not prompt:
        raise ProviderError("Escreva um prompt primeiro.", 400)
    if not provider.chat_models:
        raise ProviderError(
            f"{provider.name} não tem chat para melhorar o prompt. "
            "Troque para Agnes, Groq, NVIDIA ou OpenRouter em Settings.", 400)
    kind = "vídeo" if str(body.get("kind") or "") == "video" else "imagem"
    last: ProviderError | None = None
    for model in provider.chat_models:
        payload = {"model": model, "temperature": 0.4, "messages": [
            {"role": "system", "content": freetools.ENHANCE_SYSTEM},
            {"role": "user", "content": f"Prompt para {kind}: {prompt}"}]}
        status, data = await jobs.run(provider.id, "chat", "enhance-prompt",
                                      lambda p=payload: provider.chat(key, p))
        if status < 400:
            try:
                content = data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError):
                last = ProviderError("O modelo não respondeu.", 502)
                continue
            return {"prompt": freetools.parse_enhanced(content, prompt),
                    "original": prompt, "model": model, "provider": provider.id}
        message = (data.get("error") or {}).get("message") if isinstance(data.get("error"), dict) else None
        last = ProviderError(message or f"O chat recusou ({status}).", status)
        if status in (401, 402, 403, 429):
            raise last
    raise last or ProviderError("Não consegui melhorar o prompt.", 502)

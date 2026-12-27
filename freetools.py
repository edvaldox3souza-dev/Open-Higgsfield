"""Ganhos sem cadastro (etapa 4 da varredura de 27/12/2026).

- Openverse: música e efeitos sonoros Creative Commons (CC0/CC BY) sem conta.
  Anônimo tem cota por IP compartilhado (20/min, 200/dia): cache obrigatório e
  título/autor/licença sempre devolvidos para o crédito devido.
- Legendas SRT a partir de uma transcrição já existente (segmentos ou palavras).
- Melhorador de prompt usando o chat que o visitante já configurou (sem chave
  nova, sem custo além da cota do provedor dele).
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Optional

import httpx

from providers import ProviderError

OPENVERSE = "https://api.openverse.org/v1/audio/"
CACHE_TTL = 3600.0
_cache: dict[str, tuple[float, dict]] = {}


async def openverse_search(query: str, kind: str = "music", license_type: str = "cc0",
                           page_size: int = 12, transport=None) -> dict:
    """Busca áudio CC no Openverse. kind: "music" ou "sfx" (efeito sonoro)."""
    query = " ".join(str(query or "").split())[:120]
    if not query:
        raise ProviderError("Digite o que procurar (ex.: chuva, piano calmo, whoosh).", 400)
    if license_type not in ("cc0", "cc0,by", "by"):
        license_type = "cc0"
    params = {"q": query, "license": license_type, "page_size": max(1, min(page_size, 20)),
              "filter_dead": "false"}
    if kind == "sfx":
        params["categories"] = "sound_effect"
    cache_key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
    hit = _cache.get(cache_key)
    if hit and time.time() - hit[0] < CACHE_TTL:
        return {**hit[1], "cached": True}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=10.0), transport=transport) as client:
            response = await client.get(OPENVERSE, params=params,
                                        headers={"User-Agent": "OpenHiggsfield/1.0 (uso pessoal)"})
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        if hit:
            return {**hit[1], "cached": True, "stale": True}
        raise ProviderError(f"Não consegui falar com o Openverse: {exc}", 502) from exc
    if response.status_code == 429:
        if hit:
            return {**hit[1], "cached": True, "stale": True}
        raise ProviderError("Cota anônima do Openverse atingida neste servidor "
                            "(200 buscas/dia por IP). Tente mais tarde.", 429)
    if response.status_code >= 400:
        raise ProviderError(f"Openverse recusou a busca ({response.status_code}).", 502)
    try:
        data = response.json()
    except ValueError as exc:
        raise ProviderError("Openverse devolveu resposta inválida.", 502) from exc
    items = []
    for row in data.get("results") or []:
        url = row.get("url") or ""
        if not url.startswith("http"):
            continue
        items.append({
            "id": row.get("id"), "title": row.get("title") or "Sem título",
            "creator": row.get("creator") or "autor desconhecido",
            "license": (row.get("license") or "").upper(),
            "license_url": row.get("license_url") or "",
            "url": url, "foreign_landing_url": row.get("foreign_landing_url") or "",
            "duration_ms": row.get("duration"), "filetype": row.get("filetype") or "",
            "attribution": row.get("attribution") or "",
        })
    result = {"query": query, "kind": kind, "license": license_type,
              "total": data.get("result_count"), "items": items,
              "note": "Áudio Creative Commons via Openverse (sem cadastro). "
                      "Confira a licença de cada item e credite o autor quando exigido (CC BY)."}
    if len(_cache) > 200:
        _cache.clear()
    _cache[cache_key] = (time.time(), result)
    return {**result, "cached": False}


# ── legendas SRT ─────────────────────────────────────────────────────────────────────────
def _stamp(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _wrap(text: str, width: int = 42) -> str:
    words, lines, current = text.split(), [], ""
    for word in words:
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return "\n".join(lines[:2]) if len(lines) <= 2 else "\n".join(lines)


def srt_from_transcript(transcript: dict) -> str:
    """SRT a partir de transcrição Whisper (segments ou words), ~42 caracteres/linha."""
    cues: list[tuple[float, float, str]] = []
    words = transcript.get("words") or []
    if words:
        start, text = None, ""
        for word in words:
            piece = str(word.get("word") or "").strip()
            if not piece:
                continue
            if start is None:
                start = float(word.get("start") or 0)
            candidate = f"{text} {piece}".strip()
            end = float(word.get("end") or start)
            if len(candidate) > 84 or end - start > 6.0:
                cues.append((start, float(word.get("start") or end), text))
                start, text = float(word.get("start") or 0), piece
            else:
                text = candidate
            last_end = end
        if text and start is not None:
            cues.append((start, max(last_end, start + 0.5), text))
    else:
        for seg in transcript.get("segments") or []:
            text = " ".join(str(seg.get("text") or "").split())
            if not text:
                continue
            try:
                start, end = float(seg["start"]), float(seg["end"])
            except (KeyError, TypeError, ValueError):
                continue
            # segmento longo vira várias legendas proporcionais ao texto
            chunks = [text[i:i + 84] for i in range(0, len(text), 84)] if len(text) > 84 else [text]
            step = (end - start) / len(chunks) if end > start else 2.0
            for i, chunk in enumerate(chunks):
                cues.append((start + i * step, start + (i + 1) * step, chunk.strip()))
    if not cues and str(transcript.get("text") or "").strip():
        text = " ".join(str(transcript["text"]).split())
        duration = float(transcript.get("duration") or 0) or max(4.0, len(text) / 15)
        chunks = [text[i:i + 84] for i in range(0, len(text), 84)]
        step = duration / len(chunks)
        cues = [(i * step, (i + 1) * step, chunk.strip()) for i, chunk in enumerate(chunks)]
    if not cues:
        raise ProviderError("A transcrição não tem tempos nem texto para montar a legenda.", 400)
    out = []
    for i, (start, end, text) in enumerate(cues, 1):
        out.append(f"{i}\n{_stamp(start)} --> {_stamp(max(end, start + 0.4))}\n{_wrap(text)}\n")
    return "\n".join(out)


# ── melhorador de prompt ─────────────────────────────────────────────────────────────────
ENHANCE_SYSTEM = (
    "Você melhora prompts para geração de imagem/vídeo. Responda SOMENTE com JSON válido "
    '{"prompt": "..."} sem markdown. Regras: mantenha a ideia e o idioma do usuário; '
    "descreva sujeito + ação + estilo + contexto + luz + câmera em 30 a 80 palavras; "
    "não invente pessoas reais nem marcas; sem negative prompt; sem aspas no texto final."
)


def parse_enhanced(content: str, original: str) -> str:
    text = str(content or "").strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        data = json.loads(text)
        prompt = str(data.get("prompt") or "").strip()
        if prompt:
            return prompt[:2000]
    except (ValueError, AttributeError):
        pass
    if text and len(text) <= 2000 and "{" not in text[:5]:
        return text
    raise ProviderError("O modelo não devolveu um prompt utilizável. Tente de novo.", 502)

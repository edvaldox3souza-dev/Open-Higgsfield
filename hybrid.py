"""Híbrido Agnes + fallback DECLARADO (nunca fingir que foi vídeo gerado).

Ordem: 1) Agnes Video 2.5 Flash (grátis) com retry na fila cheia;
2) se a fila não abrir / job falhar, animação Ken Burns (ffmpeg) de uma
imagem Agnes gerada ou da imagem de referência — entregue com
``source="fallback-animacao-imagem"`` e nota honesta para a página mostrar.
Erro de chave/validação (400/401/403) NÃO vira fallback: a causa real sobe.

Uso: ``result = await hybrid.generate(key, body)`` ->
{"content": mp4_bytes, "content_type": "video/mp4", "source": ..., "note": ...}
body aceita os mesmos campos do provedor Agnes (preset Cantacor, seed,
start/end_image_url, referências com placeholders) e ``postprocess=True``
para o pós ffmpeg (escala do preset, fps 30, faststart, loudnorm).
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import shutil
import tempfile
from pathlib import Path

import netguard
from providers.agnes import CANTACOR_PRESETS, apply_preset, postprocess_video, provider as agnes
from providers.base import ProviderError, parse_duration, ref_urls

log = logging.getLogger("open-higgsfield")

FALLBACK_NOTE = ("Animação da imagem gerada (a fila de vídeo gratuito da Agnes "
                 "estava cheia) — não é vídeo gerado por IA.")
BACKOFF = [float(x) for x in os.environ.get("OH_HYBRID_BACKOFF", "30,60,120,240").split(",") if x.strip()]
POLL_SECONDS = float(os.environ.get("OH_HYBRID_POLL", "15"))
POLL_MAX_SECONDS = float(os.environ.get("OH_HYBRID_POLL_MAX", "600"))
_encode_lock = asyncio.Semaphore(1)


def _retryable(exc: ProviderError) -> bool:
    if exc.status == 429:
        return True
    msg = exc.message.lower()
    return exc.status >= 502 and any(s in msg for s in ("503", "queue", "não respondeu", "502", "504"))


async def _fetch(url: str) -> bytes:
    if url.startswith("data:") and "," in url:
        raw = base64.b64decode(url.split(",", 1)[1])
        if len(raw) > netguard.MAX_IMAGE_BYTES:
            raise ProviderError("Arquivo de referência grande demais (máx. 32 MB).", 413)
        return raw
    content, _ctype, _url = await netguard.fetch_capped(
        url, max_bytes=netguard.MAX_IMAGE_BYTES, timeout=300.0)
    return content


async def _image_bytes(key: str, body: dict) -> bytes:
    source = str(body.get("start_image_url") or "") or next(iter(ref_urls(body, ("image_url",))), "")
    if source:
        return await _fetch(source)
    out = (await agnes.generate_image(key, {
        "prompt": body.get("prompt"), "aspect_ratio": body.get("aspect_ratio") or "16:9",
        "preset": body.get("preset") or body.get("agnes_preset")}))[0]
    if out.content is not None:
        return out.content
    return await _fetch(out.url or "")


async def _ken_burns(image: bytes, body: dict) -> bytes:
    if not shutil.which("ffmpeg"):
        raise ProviderError("ffmpeg não está instalado no servidor.", 500)
    preset = CANTACOR_PRESETS.get(str(body.get("preset") or body.get("agnes_preset") or ""), {})
    width, height = int(preset.get("width", 1280)), int(preset.get("height", 720))
    seconds = int(parse_duration(body, default=5, lo=4, hi=10))
    frames = seconds * 25
    vf = (f"scale={width * 2}:{height * 2}:force_original_aspect_ratio=increase,"
          f"crop={width * 2}:{height * 2},"
          f"zoompan=z='1+0.12*on/{frames}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
          f"d={frames}:s={width}x{height}:fps=25,format=yuv420p")
    with tempfile.TemporaryDirectory(prefix="oh-hybrid-") as tmp:
        src, dst = Path(tmp) / "in.img", Path(tmp) / "out.mp4"
        src.write_bytes(image)
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-vf", vf,
               "-t", str(seconds), "-c:v", "libx264", "-preset", "veryfast",
               "-threads", "1", "-movflags", "+faststart", str(dst)]
        async with _encode_lock:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                _, err = await asyncio.wait_for(proc.communicate(), timeout=180)
            except asyncio.TimeoutError:
                proc.kill()
                raise ProviderError("A animação da imagem demorou demais e foi interrompida.", 500)
        if proc.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
            log.warning("hybrid ken burns falhou: %s", err.decode("utf-8", "replace")[-300:])
            raise ProviderError("Não consegui animar a imagem gerada.", 500)
        return dst.read_bytes()


async def _fallback(key: str, body: dict, cause: str) -> dict:
    log.info("hybrid: fallback declarado (%s)", cause[:120])
    mp4 = await _ken_burns(await _image_bytes(key, body), body)
    return {"content": mp4, "content_type": "video/mp4",
            "source": "fallback-animacao-imagem", "note": FALLBACK_NOTE}


async def generate(key: str, body: dict) -> dict:
    """Agnes primeiro; fallback só declarado. Nunca cobra, nunca finge."""
    body, preset = apply_preset(body)
    upstream = None
    for attempt in range(len(BACKOFF) + 1):
        try:
            upstream = await agnes.start_video(key, body)
            break
        except ProviderError as exc:
            if exc.status in (400, 401, 403, 404, 413, 422):
                raise                      # causa real, fallback mascararia
            if not _retryable(exc) or attempt == len(BACKOFF):
                return await _fallback(key, body, exc.message)
            await asyncio.sleep(BACKOFF[attempt])
    waited, poll_errors = 0.0, 0
    while waited <= POLL_MAX_SECONDS:
        try:
            status = await agnes.video_status(key, upstream)
            poll_errors = 0
        except Exception as exc:           # noqa: BLE001 — polling instável não mata o job
            poll_errors += 1
            if poll_errors >= 5:
                return await _fallback(key, body, str(exc))
            await asyncio.sleep(POLL_SECONDS)
            waited += POLL_SECONDS
            continue
        if status.state == "done" and status.outputs:
            out = status.outputs[0]
            content = out.content if out.content is not None else await _fetch(out.url or "")
            if body.get("postprocess"):
                content = await postprocess_video(
                    content, width=int(preset.get("width", 1280)),
                    height=int(preset.get("height", 720)))
            return {"content": content, "content_type": "video/mp4",
                    "source": "agnes", "note": "Vídeo gerado pela Agnes (grátis)."}
        if status.state == "failed":
            return await _fallback(key, body, status.error or "job falhou")
        await asyncio.sleep(POLL_SECONDS)
        waited += POLL_SECONDS
    return await _fallback(key, body, "polling esgotou")

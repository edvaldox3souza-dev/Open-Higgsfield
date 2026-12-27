"""Vídeo grátis sem erro para o usuário (Agnes Video 2.5 Flash).

A fila gratuita da Agnes responde 503 "video queue is full" com frequência
(verificado em 2026-12-27). Em vez de mostrar esse erro cru, o pedido entra
numa fila nossa: tentamos de novo com backoff (30s, 1min, 2min, 4min) e, se
a fila gratuita não abrir, entregamos um MP4 de verdade animando uma imagem
gerada (Ken Burns via ffmpeg), rotulado honestamente como animação da imagem.
Nada aqui cobra: imagem Agnes é US$ 0 e o ffmpeg roda no próprio servidor.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import shutil
import tempfile
from pathlib import Path

import library
import netguard
from providers import Provider, ProviderError
from providers.base import Output, parse_duration, ref_urls
from saving import keep

log = logging.getLogger("open-higgsfield")

JOB_PREFIX = "agnes-free-"
FLASH_MODEL = "agnes-video-2.5-flash"
QUEUE_MSG = "Fila gratuita cheia — tentando de novo automaticamente"
FALLBACK_NOTE = "Animação da imagem gerada (a fila de vídeo gratuito estava cheia)"

# testes locais podem encurtar via OH_FREE_VIDEO_BACKOFF="0,0" / OH_FREE_VIDEO_POLL=0.2
BACKOFF = [float(x) for x in os.environ.get("OH_FREE_VIDEO_BACKOFF", "30,60,120,240").split(",") if x.strip()]
POLL_SECONDS = float(os.environ.get("OH_FREE_VIDEO_POLL", "15"))
POLL_MAX_SECONDS = float(os.environ.get("OH_FREE_VIDEO_POLL_MAX", "600"))

_tasks: set[asyncio.Task] = set()
_state: dict[str, dict] = {}                 # job_id -> {"message": str, "note": str, "_at": float}
_STATE_TTL = 3600.0                          # estado some 1h depois de concluir (não cresce sem fim)


def _set_state(job_id: str, **kw) -> None:
    import time
    _state[job_id] = {**kw, "_at": time.time()}
    if len(_state) > 200:
        cutoff = time.time() - _STATE_TTL
        for old in [k for k, v in _state.items() if v.get("_at", 0) < cutoff]:
            _state.pop(old, None)
_encode_lock = asyncio.Semaphore(1)          # 1 encode por vez (servidor free é pequeno)


def is_free_job(job_id: str) -> bool:
    return job_id.startswith(JOB_PREFIX)


def status_extra(job_id: str) -> dict:
    return {k: v for k, v in (_state.get(job_id) or {}).items() if not k.startswith("_")}


def _retryable(exc: ProviderError) -> bool:
    """Só 503/fila, 429 e rede valem nova tentativa; 400/401/403 falham rápido."""
    if exc.status == 429:
        return True
    msg = exc.message.lower()
    return exc.status >= 502 and any(s in msg for s in ("503", "queue", "não respondeu", "502", "504"))


def _decode_data_uri(source: str) -> bytes:
    raw = base64.b64decode(source.split(",", 1)[1])
    if len(raw) > netguard.MAX_IMAGE_BYTES:
        raise ProviderError("Imagem de referência grande demais (máx. 32 MB).", 413)
    return raw


async def _image_bytes(provider: Provider, key: str, body: dict) -> bytes:
    """Imagem inicial/referência enviada, ou imagem Agnes gerada (US$ 0)."""
    start = str(body.get("start_image_url") or "")
    refs = ref_urls(body, ("image_url",))
    source = start or (refs[0] if refs else "")
    if source.startswith("data:") and "," in source:
        return _decode_data_uri(source)
    if source.startswith(("http://", "https://")):
        content, _ctype, _url = await netguard.fetch_capped(
            source, max_bytes=netguard.MAX_IMAGE_BYTES, timeout=120.0)
        return content
    outputs = await provider.generate_image(key, {
        "prompt": body.get("prompt"), "aspect_ratio": body.get("aspect_ratio") or "16:9"})
    out = outputs[0]
    if out.content is not None:
        if len(out.content) > netguard.MAX_IMAGE_BYTES:
            raise ProviderError("Imagem gerada grande demais (máx. 32 MB).", 413)
        return out.content
    if (out.url or "").startswith("data:") and "," in out.url:
        return _decode_data_uri(out.url)
    content, _ctype, _url = await netguard.fetch_capped(
        out.url or "", max_bytes=netguard.MAX_IMAGE_BYTES, timeout=300.0)
    return content


def _dimensions(body: dict) -> tuple[int, int]:
    height = 720 if str(body.get("resolution") or "").lower() == "720p" else 480
    ratio = str(body.get("aspect_ratio") or "16:9")
    try:
        rw, rh = (float(x) for x in ratio.split(":"))
    except ValueError:
        rw, rh = 16.0, 9.0
    width = int(round(height * rw / rh / 2) * 2)
    return max(320, width), height


async def _ken_burns(image: bytes, body: dict) -> bytes:
    """Anima a imagem (zoom lento + pan leve) e devolve os bytes do MP4."""
    if not shutil.which("ffmpeg"):
        raise ProviderError("ffmpeg não está instalado no servidor.", 500)
    width, height = _dimensions(body)
    seconds = int(parse_duration(body, default=5, lo=4, hi=10))
    fps, frames = 25, seconds * 25
    # escala maior que a saída para o zoompan não borrar; zoom 1.00 -> 1.12 com pan leve
    vf = (f"scale={width * 2}:{height * 2}:force_original_aspect_ratio=increase,"
          f"crop={width * 2}:{height * 2},"
          f"zoompan=z='1+0.12*on/{frames}':"
          f"x='iw/2-(iw/zoom/2)+{width // 25}*on/{frames}':y='ih/2-(ih/zoom/2)':"
          f"d={frames}:s={width}x{height}:fps={fps},format=yuv420p")
    with tempfile.TemporaryDirectory(prefix="oh-free-video-") as tmp:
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
            log.warning("ken burns falhou: %s", err.decode("utf-8", "replace")[-300:])
            raise ProviderError("Não consegui animar a imagem gerada.", 500)
        return dst.read_bytes()


async def _fallback(provider: Provider, key: str, body: dict, creation: str, job_id: str) -> None:
    _set_state(job_id, message="Gerando seu vídeo a partir da imagem…")
    image = await _image_bytes(provider, key, body)
    mp4 = await _ken_burns(image, body)
    url = await keep(Output(content=mp4, content_type="video/mp4"), "mp4")
    library.finish_creation(creation, media=[url])
    _set_state(job_id, note=FALLBACK_NOTE)


async def _run(provider: Provider, key: str, body: dict, creation: str, job_id: str) -> None:
    try:
        _set_state(job_id, message="Gerando seu vídeo gratuito…")
        upstream = None
        for attempt in range(len(BACKOFF) + 1):
            try:
                upstream = await provider.start_video(key, body)
                break
            except ProviderError as exc:
                if exc.status in (400, 401, 403, 404, 413, 422):
                    # erro de validação/chave: mostra a causa real, fallback mascararia o problema
                    library.finish_creation(creation, error=exc.message, status=exc.status)
                    _set_state(job_id)
                    return
                if not _retryable(exc) or attempt == len(BACKOFF):
                    log.info("vídeo grátis: fallback após %s tentativas (%s)", attempt + 1, exc.message[:120])
                    await _fallback(provider, key, body, creation, job_id)
                    return
                _set_state(job_id, message=QUEUE_MSG)
                await asyncio.sleep(BACKOFF[attempt])
        _set_state(job_id, message="Vídeo aceito na fila gratuita — gerando…")
        waited, poll_errors = 0.0, 0
        while waited <= POLL_MAX_SECONDS:
            try:
                status = await provider.video_status(key, upstream)
                poll_errors = 0
            except Exception as exc:  # 429/502 no polling não mata o job: tenta de novo, depois fallback
                poll_errors += 1
                log.info("vídeo grátis: polling falhou %sx (%s)", poll_errors, str(exc)[:120])
                if poll_errors >= 5:
                    await _fallback(provider, key, body, creation, job_id)
                    return
                await asyncio.sleep(POLL_SECONDS)
                waited += POLL_SECONDS
                continue
            if status.state == "done":
                urls = [await keep(o, "mp4") for o in status.outputs]
                library.finish_creation(creation, media=urls)
                _set_state(job_id)
                return
            if status.state == "failed":
                log.info("vídeo grátis: job aceito falhou (%s); fallback", (status.error or "")[:120])
                await _fallback(provider, key, body, creation, job_id)
                return
            await asyncio.sleep(POLL_SECONDS)
            waited += POLL_SECONDS
        log.info("vídeo grátis: polling esgotou; fallback")
        await _fallback(provider, key, body, creation, job_id)
    except ProviderError as exc:
        library.finish_creation(creation, error=exc.message, status=exc.status)
        _set_state(job_id)
    except Exception:  # noqa: BLE001 — a página precisa saber que falhou
        log.exception("vídeo grátis falhou")
        library.finish_creation(creation, error="Não consegui gerar o vídeo gratuito agora. Tente de novo.")
        _set_state(job_id)


def start(provider: Provider, key: str, body: dict, record: dict) -> dict:
    """Enfileira e responde na hora; o trabalho roda em segundo plano."""
    import uuid
    job_id = JOB_PREFIX + uuid.uuid4().hex
    creation = library.add_creation(**record, running=True, job_id=job_id)
    _set_state(job_id, message="Gerando seu vídeo gratuito…")
    task = asyncio.create_task(_run(provider, key, body, creation, job_id))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return {"id": job_id, "status": "queued", **status_extra(job_id)}

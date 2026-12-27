"""CLōD (https://clod.io): vídeo via API OpenAI-compatível.

Verificado nos docs oficiais em 2026-12-27 (https://api.clod.io/llms.txt):
base https://api.clod.io/v1, auth Bearer, vídeo assíncrono
POST /v1/videos -> GET /v1/videos/{id} -> download_url assinada (24h) ou
GET /v1/videos/{id}/content. Erros no formato OpenAI
{"error": {"message", "type", "code", "param"}}.

Honestidade sobre o "grátis": o painel anuncia "3 free videos per day" e os
docs confirmam cota diária gratuita, MAS os mesmos docs listam travas reais:
402 `free_allowance_unavailable` ("free models need a first credit purchase
for this team right now"), 402 `human_check_required` (verificação humana
única), 402 `insufficient_quota`/`budget_exceeded` (saldo/chave sandbox $0)
e 429 `free_requests_exhausted` (cota do dia usada, reset meia-noite UTC).
Na conta gratuita criada em 2026-12-27 (saldo $0) o exemplo do painel dizia
"Video needs credit". Ou seja: os 3 vídeos/dia NÃO são garantidos sem
recarga/verificação — este provedor mostra a causa real em PT-BR em vez de
prometer grátis. Cada visitante cola a própria chave (app.clod.io).
"""

from __future__ import annotations

import base64
import os
import re
import uuid
from pathlib import Path

import httpx

from .base import Output, Provider, ProviderError, VideoStatus, parse_duration, ref_urls

API = os.environ.get("CLOD_BASE_URL", "https://api.clod.io/v1").rstrip("/")
TIMEOUT = httpx.Timeout(300.0, connect=20.0)
NOTE = ("*Cota anunciada de 3 vídeos/dia, mas a CLōD pode exigir verificação "
        "humana ou primeira recarga antes de liberar — se exigir, o erro "
        "mostra a causa. Nada é cobrado sem saldo.")
RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]
DURATIONS = [4, 5, 6, 8, 10]
# IDs conferidos nos docs/catálogo oficiais em 2026-12-27, do mais barato
# (maior chance de caber na cota grátis) ao mais caro. Luma/Pika NÃO constam
# do catálogo atual da CLōD — não inventamos IDs para eles.
VIDEO_MODELS = [
    ("clod/seedance-1-0-pro-fast-251015", "Seedance 1.0 Pro Fast (CLōD*)", "ByteDance"),
    ("clod/wan2p2-ti2v-5b", "Wan 2.2 TI2V 5B (CLōD*)", "Alibaba"),
    ("clod/minimax-h3-lite", "MiniMax H3 Lite / Hailuo (CLōD*)", "MiniMax"),
    ("clod/google-veo-3-1-lite", "Veo 3.1 Lite (CLōD*)", "Google"),
    ("clod/kling-4p0-flash", "Kling 4.0 Flash (CLōD*)", "Kling"),
    ("clod/wan3p0-video", "Wan 3.0 (CLōD*)", "Alibaba"),
    ("clod/vidu-q4", "Vidu Q4 (CLōD*)", "Vidu"),
    ("clod/kling-4p0", "Kling 4.0 (CLōD*)", "Kling"),
]


def _row(slug: str, label: str, creator: str) -> dict:
    return {"key": re.sub(r"[^a-z0-9]", "", slug.lower()), "label": label,
            "creator": creator,
            "providers": [{"slug": slug, "provider": "CLōD (3 vídeos/dia grátis*)",
                           "modes": ["text_to_video", "image_to_video"],
                           "price": "Grátis* (3/dia, ver nota)", "price_value": 0,
                           "end_image": True, "ratios": RATIOS, "img_tiers": [],
                           "img_qualities": [], "custom_size": "",
                           "durations": DURATIONS, "ref_max_total_secs": None,
                           "resolutions": ["480p", "720p", "1080p"],
                           "res_prices": None, "ref_video_billed": False,
                           "default_resolution": "720p", "img_formats": [],
                           "img_backgrounds": [], "img_format_text_only": False}],
            "search_alias": "clod free gratis video seedance kling wan veo"}


class Clod(Provider):
    id = "clod"
    name = "CLōD (3 vídeos/dia grátis*)"
    key_env = "CLOD_API_KEY"
    key_url = "https://app.clod.io"
    key_placeholder = "Chave da CLōD (app.clod.io) — *pode exigir verificação/recarga"

    def catalog(self, kind: str) -> list[dict]:
        if kind != "video":
            return []
        return [_row(slug, label, creator) for slug, label, creator in VIDEO_MODELS]

    def options(self) -> dict:
        return {"caps": {}, "auto_locks_duration": [], "auto_upscale": [],
                "draft": [], "ultrawide": [], "seed": [], "no_auto": [],
                "no_ref_video": [], "pinned": False, "prompt_extend": [],
                "audio": []}

    def video_caps(self, slug: str) -> dict:
        return {"image": True, "refs": True, "durations": DURATIONS}

    async def _call(self, key: str, method: str, path: str, **kwargs) -> dict:
        headers = {"Authorization": f"Bearer {key}",
                   "Content-Type": "application/json"}
        headers.update(kwargs.pop("headers", {}))
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                resp = await client.request(method, API + path,
                                            headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            raise ProviderError(f"CLōD não respondeu: {exc}", 502) from exc
        try:
            data = resp.json()
        except ValueError:
            data = {}
        if resp.status_code >= 400:
            err = data.get("error") if isinstance(data, dict) else None
            msg = str(err.get("message") or "") if isinstance(err, dict) else ""
            code = str(err.get("code") or "") if isinstance(err, dict) else ""
            raise self._translate(resp.status_code, code, msg or resp.text[:300])
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _translate(status: int, code: str, msg: str) -> ProviderError:
        detail = f" Detalhe da CLōD: {msg}" if msg else ""
        if code == "free_allowance_unavailable":
            return ProviderError(
                "A CLōD ainda não liberou os vídeos grátis nesta conta: os "
                "docs dizem que pode ser exigida uma primeira recarga de "
                "crédito (a partir de US$ 5) antes da cota gratuita. Nada "
                f"foi cobrado.{detail}", 402)
        if code == "human_check_required":
            return ProviderError(
                "A CLōD pede uma verificação humana única na conta antes de "
                f"liberar os modelos grátis. Faça em app.clod.io e tente de novo.{detail}", 402)
        if code in ("insufficient_quota", "budget_exceeded") or status == 402:
            return ProviderError(
                "A CLōD exigiu crédito para este vídeo (saldo insuficiente / "
                "chave sem orçamento). Os 3 vídeos/dia anunciados podem não "
                f"estar liberados sem recarga — nada foi cobrado.{detail}", 402)
        if code == "free_requests_exhausted":
            return ProviderError(
                "Cota gratuita da CLōD de hoje esgotada (reset à meia-noite "
                f"UTC). Tente amanhã ou use outro provedor.{detail}", 429)
        if status in (401, 403):
            return ProviderError(
                f"CLōD recusou o acesso ({status}): {msg or 'chave inválida'}. "
                "Confira a chave em app.clod.io.", 401)
        if status == 429:
            return ProviderError(f"Limite da CLōD atingido por agora.{detail}", 429)
        if status == 503:
            return ProviderError(
                f"Modelo da CLōD sem capacidade agora; nada cobrado, tente depois.{detail}", 503)
        return ProviderError(f"CLōD retornou {status}: {msg}", status if status >= 400 else 502)

    async def check_key(self, key: str) -> None:
        if len(str(key or "").strip()) < 10:
            raise ProviderError("Cole a chave da CLōD criada em app.clod.io.", 400)
        # GET /v1/models com chave lista o que ela pode usar; sem chave é
        # catálogo público, então chave falsa precisa ser recusada aqui.
        await self._call(key, "GET", "/models")

    async def publish_file(self, key: str, path: Path, content_type: str) -> str:
        if path.stat().st_size > 16 * 1024 * 1024:
            raise ProviderError("Arquivo de referência grande demais para a CLōD (máx. 16 MB).", 400)
        raw = path.read_bytes()
        return f"data:{content_type or 'application/octet-stream'};base64," + base64.b64encode(raw).decode()

    async def start_video(self, key: str, body: dict) -> str:
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise ProviderError("Escreva um prompt primeiro.", 400)
        slug = str(body.get("model") or VIDEO_MODELS[0][0])
        if slug not in {m[0] for m in VIDEO_MODELS}:
            slug = VIDEO_MODELS[0][0]
        payload: dict = {"model": slug, "prompt": prompt,
                         "seconds": int(parse_duration(body, default=5, lo=2, hi=15))}
        ratio = str(body.get("aspect_ratio") or "")
        if ratio in RATIOS:
            payload["aspect_ratio"] = ratio
        resolution = str(body.get("resolution") or "").lower()
        if resolution in ("480p", "720p", "1080p"):
            payload["resolution"] = resolution
        start = str(body.get("start_image_url") or "")
        refs = ref_urls(body, ("image_url",))
        if start:
            payload["image"] = start
        elif refs:
            payload["image"] = refs[0]
            if len(refs) > 1:
                payload["reference_images"] = refs[1:5]
        end = str(body.get("end_image_url") or "")
        if end:
            payload["end_frame"] = end
        # Alguns modelos recusam campos opcionais (ex. Seedance sem
        # aspect_ratio): remove o campo citado e tenta de novo, sem custo.
        for _ in range(4):
            try:
                data = await self._call(key, "POST", "/videos", json=payload,
                                        headers={"Idempotency-Key": uuid.uuid4().hex})
                break
            except ProviderError as exc:
                msg = str(exc)
                dropped = False
                for field in ("aspect_ratio", "resolution", "reference_images", "end_frame"):
                    if field in payload and field in msg:
                        payload.pop(field)
                        dropped = True
                if not dropped:
                    raise
        job_id = str(data.get("id") or "")
        if not job_id:
            raise ProviderError("A CLōD não retornou o id do vídeo.", 502)
        return job_id

    async def video_status(self, key: str, job_id: str) -> VideoStatus:
        data = await self._call(key, "GET", f"/videos/{job_id}")
        status = str(data.get("status") or "").lower()
        if status == "completed":
            url = str(data.get("download_url") or data.get("url") or "")
            if not url:
                # Sem URL assinada, o conteúdo exige a chave: devolve o
                # endpoint autenticado como referência para o app baixar.
                url = f"{API}/videos/{job_id}/content"
            return VideoStatus(state="done",
                               outputs=[Output(url=url, content_type="video/mp4")])
        if status in ("failed", "cancelled", "canceled"):
            err = data.get("error")
            msg = err.get("message") if isinstance(err, dict) else str(err or "")
            return VideoStatus(state="failed",
                               error=f"CLōD falhou ao gerar o vídeo. {msg}".strip()[:400])
        return VideoStatus(state="pending")

    def estimate_now(self, key: str, query: dict) -> dict:
        return {"available": True, "total": 0, "max_total": 0, "note": NOTE}

    async def estimate(self, key: str, query: dict) -> dict:
        return self.estimate_now(key, query)


provider = Clod()

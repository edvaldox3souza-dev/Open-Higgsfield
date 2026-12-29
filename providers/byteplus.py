"""BytePlus ModelArk / Seedance (https://ai.byteplus.com/ark).

Verificado nos docs oficiais em 2026-12-27:
- Base https://ark.ap-southeast.bytepluses.com/api/v3, auth Bearer (API key
  criada em ai.byteplus.com/ark/region:ap-southeast-1/apikey).
- Vídeo assíncrono: POST /contents/generations/tasks {model, content[]}
  -> GET /contents/generations/tasks/{id}; status queued/running/succeeded/
  failed/expired; sucesso em content.video_url (válida por 24h).
- content: {"type":"text","text":...} e {"type":"image_url",
  "image_url":{"url":...},"role":"first_frame"|"last_frame"}.
- Parâmetros: resolution, ratio, duration (1.5 Pro: 4-12s), frames
  (1.0 Pro: 29-289, formato 25+4n a 24fps), watermark (padrão false),
  generate_audio (1.5 Pro gera áudio nativo), seed, camera_fixed (1.0).
- Erros {"error":{"code","message"}}; códigos oficiais incluem
  QuotaExceeded (cota grátis esgotada, 429), OperationDenied.ServiceNotOpen
  (modelo não ativado, 403), OperationDenied.ServiceOverdue (saldo, 403).

Honestidade sobre o "grátis": NÃO é grátis permanente. Contas novas ganham
crédito único de 2M tokens por modelo Seedance 1.5 Pro e 1.0 Pro
(≈18 clipes de 5s em 720p, ≈8 em 1080p, ≈40 em 480p por modelo), sem marca.
Acabou o crédito, passa a cobrar por uso — por isso o aviso para ativar o
"Free Tokens Only" no console ModelArk, que pausa o serviço ao esgotar a
cota em vez de cobrar. Seedance 2.x exige saldo/plano de US$ 30 e NÃO entra
neste catálogo. Cada visitante cola a própria chave.
"""

from __future__ import annotations

import base64
import os
import re
from pathlib import Path

import httpx

from .base import Output, Provider, ProviderError, VideoStatus, parse_duration, ref_urls

API = os.environ.get("BYTEPLUS_BASE_URL",
                     "https://ark.ap-southeast.bytepluses.com/api/v3").rstrip("/")
TIMEOUT = httpx.Timeout(300.0, connect=20.0)
NOTE = ("Crédito grátis ÚNICO de 2M tokens por modelo (≈18 clipes 5s em 720p). "
        "Ative o 'Free Tokens Only' no console ModelArk para não ser cobrado "
        "quando o crédito acabar.")
RATIOS = ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]
# IDs conferidos nos docs oficiais em 2026-12-27. Só modelos com crédito
# grátis único; Seedance 2.x (exige US$ 30) fica fora de propósito.
VIDEO_MODELS = [
    # slug, rótulo, durações, áudio nativo, usa frames em vez de duration
    ("seedance-1-0-pro-fast-251015", "Seedance 1.0 Pro Fast (BytePlus crédito)",
     [3, 4, 5, 6, 8, 10, 12], False, True),
    ("seedance-1-5-pro-251215", "Seedance 1.5 Pro c/ áudio (BytePlus crédito)",
     [4, 5, 6, 8, 10, 12], True, False),
    ("seedance-1-0-pro-250528", "Seedance 1.0 Pro (BytePlus crédito)",
     [3, 4, 5, 6, 8, 10, 12], False, True),
]


def _row(slug: str, label: str, durations: list) -> dict:
    return {"key": re.sub(r"[^a-z0-9]", "", slug.lower()), "label": label,
            "creator": "ByteDance",
            "providers": [{"slug": slug,
                           "provider": "BytePlus Seedance (crédito grátis único)",
                           "modes": ["text_to_video", "image_to_video"],
                           "price": "Crédito único 2M tokens", "price_value": 0,
                           "end_image": True, "ratios": RATIOS, "img_tiers": [],
                           "img_qualities": [], "custom_size": "",
                           "durations": durations, "ref_max_total_secs": None,
                           "resolutions": ["480p", "720p", "1080p"],
                           "res_prices": None, "ref_video_billed": False,
                           "default_resolution": "720p", "img_formats": [],
                           "img_backgrounds": [], "img_format_text_only": False}],
            "search_alias": "byteplus seedance credito gratis video bytedance"}


class BytePlus(Provider):
    id = "byteplus"
    name = "BytePlus Seedance (crédito grátis único)"
    key_env = "BYTEPLUS_API_KEY"
    key_url = "https://ai.byteplus.com/ark/region:ap-southeast-1/apikey"
    key_placeholder = "Chave ModelArk (ai.byteplus.com) — crédito único 2M tokens/modelo"

    def catalog(self, kind: str) -> list[dict]:
        if kind != "video":
            return []
        return [_row(slug, label, durations)
                for slug, label, durations, _audio, _frames in VIDEO_MODELS]

    def options(self) -> dict:
        return {"caps": {}, "auto_locks_duration": [], "auto_upscale": [],
                "draft": [], "ultrawide": [], "seed": [], "no_auto": [],
                "no_ref_video": [], "pinned": False, "prompt_extend": [],
                "audio": [VIDEO_MODELS[0][0]]}

    def video_caps(self, slug: str) -> dict:
        for model_slug, _label, durations, _audio, _frames in VIDEO_MODELS:
            if model_slug == slug:
                return {"image": True, "refs": True, "durations": durations}
        return {"image": True, "refs": True, "durations": VIDEO_MODELS[0][2]}

    async def _call(self, key: str, method: str, path: str, **kwargs) -> dict:
        headers = {"Authorization": f"Bearer {key}",
                   "Content-Type": "application/json"}
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                resp = await client.request(method, API + path,
                                            headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            raise ProviderError(f"BytePlus não respondeu: {exc}", 502) from exc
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
        detail = f" Detalhe da BytePlus: {msg}" if msg else ""
        low = f"{code} {msg}".lower()
        if code == "QuotaExceeded" or "free trial quota" in low:
            return ProviderError(
                "Crédito grátis da BytePlus esgotado para este modelo (2M "
                "tokens únicos já usados). Sem 'Free Tokens Only' ativo, o "
                f"próximo uso pode ser cobrado — nada foi gerado agora.{detail}", 429)
        if "ServiceNotOpen" in code or "not activated" in low:
            return ProviderError(
                "Modelo Seedance ainda não ativado na conta BytePlus. Ative "
                "em ai.byteplus.com/ark (Model activation), ligue o 'Free "
                f"Tokens Only' e tente de novo.{detail}", 403)
        if "ServiceOverdue" in code or "overdue" in low or "insufficient" in low:
            return ProviderError(
                "BytePlus exigiu saldo: o crédito grátis acabou ou a conta "
                f"está com saldo pendente. Nada foi cobrado por esta tentativa.{detail}", 403)
        if status in (401, 403):
            return ProviderError(
                f"BytePlus recusou o acesso ({status}): {msg or 'chave inválida'}. "
                "Confira a chave ModelArk (região ap-southeast-1).", 401)
        if status == 429:
            return ProviderError(
                f"Limite da BytePlus atingido por agora (cota/fila).{detail}", 429)
        return ProviderError(f"BytePlus retornou {status}: {msg}",
                             status if status >= 400 else 502)

    async def check_key(self, key: str) -> None:
        if len(str(key or "").strip()) < 10:
            raise ProviderError("Cole a chave ModelArk criada em ai.byteplus.com/ark.", 400)
        # GET /models exige chave (sem chave responde 401 nos docs).
        await self._call(key, "GET", "/models")

    async def publish_file(self, key: str, path: Path, content_type: str) -> str:
        if path.stat().st_size > 16 * 1024 * 1024:
            raise ProviderError("Arquivo de referência grande demais para a BytePlus (máx. 16 MB).", 400)
        raw = path.read_bytes()
        return f"data:{content_type or 'application/octet-stream'};base64," + base64.b64encode(raw).decode()

    async def start_video(self, key: str, body: dict) -> str:
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise ProviderError("Escreva um prompt primeiro.", 400)
        slug = str(body.get("model") or VIDEO_MODELS[0][0])
        model = next((m for m in VIDEO_MODELS if m[0] == slug), VIDEO_MODELS[0])
        slug, _label, durations, has_audio, use_frames = model
        content: list[dict] = [{"type": "text", "text": prompt}]
        start = str(body.get("start_image_url") or "")
        refs = ref_urls(body, ("image_url",))
        first = start or (refs[0] if refs else "")
        end = str(body.get("end_image_url") or "")
        if first:
            content.append({"type": "image_url",
                            "image_url": {"url": first}, "role": "first_frame"})
        if end:
            if not first:
                raise ProviderError(
                    "Para usar imagem final no Seedance, envie também a imagem inicial.", 400)
            content.append({"type": "image_url",
                            "image_url": {"url": end}, "role": "last_frame"})
        seconds = int(parse_duration(body, default=5,
                                     lo=min(durations), hi=max(durations)))
        payload: dict = {"model": slug, "content": content, "watermark": False}
        if use_frames:
            # 1.0 Pro: frames 29-289 no formato 25+4n a 24fps.
            target = seconds * 24
            payload["frames"] = min(289, max(29, 25 + 4 * round((target - 25) / 4)))
        else:
            payload["duration"] = seconds
        if has_audio:
            payload["generate_audio"] = bool(body.get("generate_audio", True))
        ratio = str(body.get("aspect_ratio") or "")
        if ratio in RATIOS:
            payload["ratio"] = ratio
        resolution = str(body.get("resolution") or "").lower()
        if resolution in ("480p", "720p", "1080p"):
            payload["resolution"] = resolution
        data = await self._call(key, "POST", "/contents/generations/tasks",
                                json=payload)
        job_id = str(data.get("id") or "")
        if not job_id:
            raise ProviderError("A BytePlus não retornou o id da tarefa de vídeo.", 502)
        return job_id

    async def video_status(self, key: str, job_id: str) -> VideoStatus:
        data = await self._call(key, "GET", f"/contents/generations/tasks/{job_id}")
        status = str(data.get("status") or "").lower()
        if status == "succeeded":
            content = data.get("content") if isinstance(data.get("content"), dict) else {}
            url = str(content.get("video_url") or "")
            if not url:
                return VideoStatus(state="failed",
                                   error="BytePlus concluiu sem URL do vídeo.")
            return VideoStatus(state="done",
                               outputs=[Output(url=url, content_type="video/mp4")])
        if status in ("failed", "expired", "cancelled", "canceled"):
            err = data.get("error")
            msg = err.get("message") if isinstance(err, dict) else str(err or "")
            code = err.get("code") if isinstance(err, dict) else ""
            if code == "QuotaExceeded":
                msg = "crédito grátis esgotado para este modelo. " + msg
            return VideoStatus(
                state="failed",
                error=f"BytePlus falhou ao gerar o vídeo. {msg}".strip()[:400])
        return VideoStatus(state="pending")

    def estimate_now(self, key: str, query: dict) -> dict:
        return {"available": True, "total": 0, "max_total": 0, "note": NOTE}

    async def estimate(self, key: str, query: dict) -> dict:
        return self.estimate_now(key, query)


provider = BytePlus()

"""Agnes AI (https://agnes-ai.com): free image, video and chat generation.

Verified 2026-12-27: the Agnes API (https://apihub.agnes-ai.com) is currently
free (US$ 0 per image, US$ 0 per second of video) with a key created at
https://platform.agnes-ai.com, no credit card. Each visitor pastes their own
key in Settings; nothing is embedded in the site.

Contract (skill agnes-ai-generation, references/api.md, reviewed 2026-12-02):
  - Image: POST /v1/images/generations {model, prompt, size "1K".."4K", ratio,
    extra_body: {image: [url/data-uri], response_format: "url"}} -> data[].url
  - Video: POST /v1/videos {model, prompt, mode text|keyframe|reference,
    seconds "4".."12", size "720P"/"1080P", aspect_ratio, first_frame/images}
    -> video_id; poll GET /agnesapi?video_id=..&model_name=.. -> status, url
  - Chat: POST /v1/chat/completions (OpenAI-compatible), agnes-3.0-flash
"""

from __future__ import annotations

import base64
import os
import re
from pathlib import Path

import httpx

from .base import Output, Provider, ProviderError, VideoStatus, parse_duration, ref_urls

API = os.environ.get("AGNES_BASE_URL", "https://apihub.agnes-ai.com").rstrip("/")
TIMEOUT = httpx.Timeout(300.0, connect=20.0)
IMAGE_RATIOS = ["16:9", "3:2", "4:3", "1:1", "3:4", "2:3", "9:16", "21:9"]
VIDEO_RATIOS = ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"]
VIDEO_DURATIONS = [4, 5, 6, 8, 10, 12]
IMAGE_MODELS = [("agnes-image-2.5-flash", "Agnes Image 2.5 Flash (grátis)"),
                ("agnes-image-2.1-flash", "Agnes Image 2.1 Flash (grátis)")]
# Flash primeiro (padrão): é o gratuito de verdade. O 2.5 exige saldo na conta
# (403 "Insufficient user quota" com saldo US$ 0, verificado em 2026-12-27).
VIDEO_MODELS = [("agnes-video-2.5-flash", "Agnes Video 2.5 Flash (grátis)", ["720p"]),
                ("agnes-video-2.5", "Agnes Video 2.5 (exige saldo)", ["720p", "1080p"])]


def _row(slug: str, label: str, provider_row: dict) -> dict:
    base = {"slug": slug, "provider": "Agnes AI (grátis)", "modes": [], "price": "Grátis",
            "price_value": 0, "end_image": False, "ratios": IMAGE_RATIOS, "img_tiers": [],
            "img_qualities": [], "custom_size": "", "durations": None,
            "ref_max_total_secs": None, "resolutions": [], "res_prices": None,
            "ref_video_billed": False, "default_resolution": None,
            "img_formats": [], "img_backgrounds": [], "img_format_text_only": False}
    return {"key": re.sub(r"[^a-z0-9]", "", slug.lower()), "label": label, "creator": "Agnes AI",
            "providers": [{**base, **provider_row}], "search_alias": "agnes free gratis video"}


class Agnes(Provider):
    id = "agnes"
    name = "Agnes AI (imagem + vídeo grátis)"
    key_env = "AGNES_API_KEY"
    key_url = "https://platform.agnes-ai.com"
    key_placeholder = "Chave gratuita da Agnes (platform.agnes-ai.com)"
    chat_models = ["agnes-3.0-flash"]

    def catalog(self, kind: str) -> list[dict]:
        if kind == "image":
            return [_row(slug, label, {"modes": ["text_to_image", "image_to_image"]})
                    for slug, label in IMAGE_MODELS]
        return [_row(slug, label, {"modes": ["text_to_video", "image_to_video", "reference_to_video"],
                                   "ratios": VIDEO_RATIOS, "durations": VIDEO_DURATIONS,
                                   "resolutions": resolutions, "default_resolution": "720p"})
                for slug, label, resolutions in VIDEO_MODELS]

    def options(self) -> dict:
        return {"caps": {}, "auto_locks_duration": [], "auto_upscale": [], "draft": [],
                "ultrawide": [], "seed": [], "no_auto": [], "no_ref_video": [],
                "pinned": False, "prompt_extend": [], "audio": []}

    def video_caps(self, slug: str) -> dict:
        return {"image": True, "refs": True, "durations": VIDEO_DURATIONS}

    async def _call(self, key: str, method: str, path: str, **kwargs) -> dict:
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                resp = await client.request(method, API + path, headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            raise ProviderError(f"Agnes não respondeu: {exc}", 502)
        try:
            data = resp.json()
        except ValueError:
            data = {}
        if resp.status_code >= 400:
            msg = ""
            if isinstance(data, dict):
                err = data.get("error") or data.get("message") or ""
                msg = err.get("message", "") if isinstance(err, dict) else str(err)
            if resp.status_code in (401, 403):
                raise ProviderError(
                    f"Agnes recusou ({resp.status_code}): {msg or resp.text[:200]}", 401)
            if resp.status_code == 429:
                raise ProviderError("Limite gratuito da Agnes atingido por agora. Tente de novo em alguns minutos.", 429)
            raise ProviderError(f"Agnes retornou {resp.status_code}: {msg or resp.text[:300]}", 502)
        return data if isinstance(data, dict) else {}

    async def check_key(self, key: str) -> None:
        # GET /v1/models is public and accepts fake keys (verified 2026-12-27);
        # a 1-token chat is the real proof, same lesson as the NVIDIA provider.
        await self._call(key, "POST", "/v1/chat/completions",
                         json={"model": "agnes-3.0-flash", "max_tokens": 1,
                               "messages": [{"role": "user", "content": "ok"}]})

    async def publish_file(self, key: str, path: Path, content_type: str) -> str:
        if path.stat().st_size > 16 * 1024 * 1024:   # confere antes de ler: sem cópia gigante na RAM
            raise ProviderError("Arquivo de referência grande demais para a Agnes (máx. 16 MB).", 400)
        raw = path.read_bytes()
        return f"data:{content_type or 'application/octet-stream'};base64," + base64.b64encode(raw).decode()

    async def generate_image(self, key: str, body: dict) -> list[Output]:
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise ProviderError("Write a prompt first.", 400)
        slug = str(body.get("model") or IMAGE_MODELS[0][0])
        if slug not in dict(IMAGE_MODELS):
            slug = IMAGE_MODELS[0][0]
        ratio = str(body.get("aspect_ratio") or "1:1")
        if ratio not in IMAGE_RATIOS:
            ratio = "1:1"
        payload: dict = {"model": slug, "prompt": prompt, "size": "2K", "ratio": ratio,
                         "extra_body": {"response_format": "url"}}
        refs = ref_urls(body, ("image_url",))
        start = str(body.get("start_image_url") or "")
        if start:
            refs.insert(0, start)
        if refs:
            payload["extra_body"]["image"] = refs[:4]
        data = await self._call(key, "POST", "/v1/images/generations", json=payload)
        outputs = []
        for item in data.get("data") or []:
            if isinstance(item, dict) and item.get("url"):
                outputs.append(Output(url=str(item["url"])))
            elif isinstance(item, dict) and item.get("b64_json"):
                outputs.append(Output(content=base64.b64decode(item["b64_json"]), content_type="image/png"))
        if not outputs:
            raise ProviderError("A Agnes não retornou imagem. Tente outro prompt.", 502)
        return outputs

    async def start_video(self, key: str, body: dict) -> str:
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise ProviderError("Write a prompt first.", 400)
        slug = str(body.get("model") or VIDEO_MODELS[0][0])
        if slug not in {m[0] for m in VIDEO_MODELS}:
            slug = VIDEO_MODELS[0][0]
        seconds = int(parse_duration(body, default=5, lo=4, hi=12))
        resolution = str(body.get("resolution") or "720p").lower()
        size = "1080P" if resolution == "1080p" and slug == "agnes-video-2.5" else "720P"
        ratio = str(body.get("aspect_ratio") or "16:9")
        if ratio not in VIDEO_RATIOS:
            ratio = "16:9"
        payload: dict = {"model": slug, "prompt": prompt, "seconds": str(seconds), "size": size}
        start = str(body.get("start_image_url") or "")
        refs = ref_urls(body, ("image_url",))
        if start:
            payload["mode"] = "keyframe"
            payload["first_frame"] = start
        elif refs:
            payload["mode"] = "reference"
            payload["aspect_ratio"] = ratio
            payload["images"] = refs[:5]
        else:
            payload["mode"] = "text"
            payload["aspect_ratio"] = ratio
        data = await self._call(key, "POST", "/v1/videos", json=payload)
        video_id = str(data.get("video_id") or data.get("id") or data.get("task_id") or "")
        if not video_id:
            raise ProviderError("A Agnes não retornou o id do vídeo.", 502)
        return f"{slug}|{video_id}"

    async def video_status(self, key: str, job_id: str) -> VideoStatus:
        slug, _, video_id = job_id.partition("|")
        if not video_id:
            slug, video_id = VIDEO_MODELS[0][0], job_id
        data = await self._call(key, "GET", "/agnesapi",
                                params={"video_id": video_id, "model_name": slug})
        status = str(data.get("status") or "").lower()
        if status in ("completed", "succeeded", "success", "done"):
            url = str(data.get("url") or data.get("video_url") or "")
            if url:
                return VideoStatus(state="done", outputs=[Output(url=url, content_type="video/mp4")])
            return VideoStatus(state="failed", error="A Agnes concluiu sem retornar a URL do vídeo.")
        if status in ("failed", "error", "cancelled", "canceled"):
            err = data.get("error") or "A Agnes falhou ao gerar o vídeo."
            return VideoStatus(state="failed", error=str(err)[:400])
        return VideoStatus(state="pending")

    async def chat(self, key: str, body: dict) -> tuple[int, dict]:
        payload = dict(body)
        if not str(payload.get("model") or "").startswith("agnes-"):
            payload["model"] = "agnes-3.0-flash"
        data = await self._call(key, "POST", "/v1/chat/completions", json=payload)
        return 200, data

    def estimate_now(self, key: str, query: dict) -> dict:
        return {"available": True, "total": 0, "max_total": 0}

    async def estimate(self, key: str, query: dict) -> dict:
        return self.estimate_now(key, query)


provider = Agnes()

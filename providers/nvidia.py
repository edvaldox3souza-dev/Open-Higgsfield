"""NVIDIA NIM (https://build.nvidia.com): chat, image and video with your free NVIDIA API key.

The same `nvapi-...` key that tools like Free Claude Code use for chat models also calls the
rest of NVIDIA's hosted catalog:
  - chat / vision / tools:  POST https://integrate.api.nvidia.com/v1/chat/completions
  - image (FLUX Klein):     POST https://ai.api.nvidia.com/v1/genai/black-forest-labs/<model>
  - video (Cosmos3-Nano):   POST https://ai.api.nvidia.com/v1/cosmos/nvidia/cosmos3-nano

Free access is NVIDIA's trial for prototyping: rate limited (about 40 requests/minute for
most models, varies by model and load) and not licensed for production use. Models rotate;
if NVIDIA retires one or your account has no access to it, the real error is shown as-is.

Not offered here (no hosted equivalent on the common key): lip sync, face swap, music,
voice cloning/changer. Speech-to-text and text-to-speech are not announced until verified
against a real account, so `audio()` stays empty and AI Clipping asks for another provider.
"""

from __future__ import annotations

import asyncio
import base64
import os
import re
import uuid
from pathlib import Path
from typing import Optional

import httpx

from .base import Output, Provider, ProviderError, VideoStatus, parse_duration, parse_int

CHAT_API = os.environ.get("NVIDIA_CHAT_BASE_URL", "https://integrate.api.nvidia.com/v1").rstrip("/")
GENAI_API = os.environ.get("NVIDIA_GENAI_BASE_URL", "https://ai.api.nvidia.com/v1").rstrip("/")
TIMEOUT = httpx.Timeout(900.0, connect=20.0)      # a Cosmos video can take many minutes
CHAT_MODELS = ["nvidia/nemotron-3.5-super-vl-120b-a12b", "nvidia/nemotron-3.5-lightning-30b-a3b"]
IMAGE_MODELS = [
    # slug, label, creator, steps, max width*height
    # Note (2026-12-27): the Klein models' NVIDIA guardrail rejected even "a cat" on a free
    # account, in the official playground too; the older models below are the alternatives.
    ("black-forest-labs/flux.1-schnell", "FLUX.1 Schnell", "Black Forest Labs", 4, 1_062_400),
    ("black-forest-labs/flux.1-dev", "FLUX.1 Dev", "Black Forest Labs", 28, 1_062_400),
    ("stabilityai/stable-diffusion-3.5-large", "Stable Diffusion 3.5 Large", "Stability AI", 28, 1_062_400),
    ("qwen/qwen-image", "Qwen-Image", "Qwen", 28, 1_062_400),
    ("black-forest-labs/flux-3-image-klein", "FLUX 3 Image Klein", "Black Forest Labs", 16, 1_062_400),
    ("black-forest-labs/flux.2-klein-4b", "FLUX.2 Klein 4B", "Black Forest Labs", 4, 1_062_400),
]
RATIOS = ["21:9", "16:9", "3:2", "4:3", "1:1", "3:4", "2:3", "9:16"]
VIDEO_SLUG = "nvidia/cosmos3-nano"
VIDEO_DURATIONS = [2, 3, 4, 5, 6, 8, 10]
VIDEO_RESOLUTIONS = ["480p", "720p"]


def _message(data: object, status: int) -> str:
    """The error text NVIDIA sent, or a plain one for the status."""
    if status in (401, 403):
        return "NVIDIA did not accept this key. Create a free key at build.nvidia.com/settings/api-keys."
    if status == 404:
        return ("NVIDIA returned 404: this model is not available to your account (retired or "
                "preview-gated). Pick another model or check build.nvidia.com.")
    if status == 429:
        return "NVIDIA rate limit reached (free trial). Wait a minute and try again."
    detail = data.get("detail") if isinstance(data, dict) else None
    if isinstance(detail, list) and detail:
        first = detail[0]
        if isinstance(first, dict) and first.get("msg"):
            return f"NVIDIA rejected the request: {first['msg']}"[:400]
    err = data.get("error") if isinstance(data, dict) else None
    text = err.get("message") if isinstance(err, dict) else err if isinstance(err, str) else ""
    if not text and isinstance(data, dict):
        text = str(data.get("message") or data.get("title") or "")
    return str(text or f"NVIDIA returned an error ({status}).")[:400]


def _size(aspect_ratio: object, max_pixels: int) -> tuple[int, int]:
    """Width/height for a ratio, multiples of 16, inside NVIDIA's pixel cap."""
    ratio = str(aspect_ratio or "1:1")
    m = re.fullmatch(r"(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)", ratio)
    rw, rh = (float(m.group(1)), float(m.group(2))) if m else (1.0, 1.0)
    scale = (max_pixels / (rw * rh)) ** 0.5
    width = max(512, min(1568, int(rw * scale) // 16 * 16))
    height = max(512, min(1568, int(rh * scale) // 16 * 16))
    while width * height > max_pixels:            # rounding up can cross the cap
        if width >= height:
            width -= 16
        else:
            height -= 16
    return width, height


def _refs(body: dict) -> list[str]:
    """Reference media URLs/data URIs from the page's request, images first."""
    found: list[str] = []
    for field in ("start_image_url", "image_url", "input_video_url", "video_url"):
        if body.get(field):
            found.append(str(body[field]))
    for ref in body.get("input_references") or []:
        if isinstance(ref, dict):
            for kind in ("image_url", "video_url", "audio_url"):
                value = ref.get(kind)
                if isinstance(value, dict) and value.get("url"):
                    found.append(str(value["url"]))
                elif isinstance(value, str) and value:
                    found.append(value)
            if ref.get("url"):
                found.append(str(ref["url"]))
        elif isinstance(ref, str) and ref:
            found.append(ref)
    seen: list[str] = []
    for item in found:
        if item not in seen:
            seen.append(item)
    return seen


def _row(key: str, label: str, creator: str, provider_row: dict) -> dict:
    base = {"slug": "", "provider": "NVIDIA NIM (grátis)", "modes": [], "price": "Grátis (trial NVIDIA)",
            "price_value": 0, "end_image": False, "ratios": RATIOS, "img_tiers": [], "img_qualities": [],
            "custom_size": "", "durations": None, "ref_max_total_secs": None, "resolutions": [],
            "res_prices": None, "ref_video_billed": False, "default_resolution": None,
            "img_formats": [], "img_backgrounds": [], "img_format_text_only": False}
    return {"key": key, "label": label, "creator": creator, "providers": [{**base, **provider_row}],
            "search_alias": "nvidia free gratis"}


class Nvidia(Provider):
    id = "nvidia"
    name = "NVIDIA NIM (grátis)"
    key_env = "NVIDIA_API_KEY"
    key_url = "https://build.nvidia.com/settings/api-keys"
    key_placeholder = "nvapi-..."
    chat_models = CHAT_MODELS
    transcribe_models: list = []                 # not verified on the hosted API; see module docstring

    def __init__(self) -> None:
        self._jobs: dict[str, dict] = {}         # Cosmos answers synchronously; jobs run in background here

    # ── models ────────────────────────────────────────────────────────────────
    def catalog(self, kind: str) -> list[dict]:
        if kind == "image":
            rows = [_row(re.sub(r"[^a-z0-9]", "", slug.lower()), label, creator,
                         {"slug": slug, "modes": ["text_to_image"]})
                    for slug, label, creator, _steps, _cap in IMAGE_MODELS]
            rows.append(_row("cosmos3nano", "Cosmos3-Nano (imagem)", "NVIDIA",
                             {"slug": VIDEO_SLUG, "modes": ["text_to_image"],
                              "ratios": ["16:9", "1:1", "9:16", "4:3", "3:4"]}))
            return rows
        return [_row("cosmos3nano", "Cosmos3-Nano", "NVIDIA",
                     {"slug": VIDEO_SLUG,
                      "modes": ["text_to_video", "image_to_video", "reference_to_video"],
                      "ratios": ["16:9", "1:1", "9:16", "4:3", "3:4"],
                      "durations": VIDEO_DURATIONS, "resolutions": VIDEO_RESOLUTIONS,
                      "default_resolution": "480p"})]

    def options(self) -> dict:
        return {"caps": {}, "auto_locks_duration": [], "auto_upscale": [], "draft": [],
                "ultrawide": [], "seed": [], "no_auto": [], "no_ref_video": [],
                "pinned": False, "prompt_extend": [], "audio": []}

    def video_caps(self, slug: str) -> dict:
        return {"image": True, "refs": True, "durations": VIDEO_DURATIONS}

    # ── calls ─────────────────────────────────────────────────────────────────
    async def _call(self, key: str, method: str, url: str, **kwargs) -> tuple[int, dict]:
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                response = await client.request(
                    method, url, headers={"Authorization": f"Bearer {key}",
                                          "Accept": "application/json"}, **kwargs)
        except httpx.HTTPError as exc:
            raise ProviderError("Could not reach NVIDIA. Check your connection and try again.") from exc
        try:
            data = response.json()
        except ValueError:
            data = {}
        return response.status_code, data if isinstance(data, dict) else {}

    async def check_key(self, key: str) -> None:
        # GET /models answers without a valid key, so prove the key with a 1-token chat call.
        status, data = await self._call(key, "POST", f"{CHAT_API}/chat/completions", json={
            "model": CHAT_MODELS[-1], "messages": [{"role": "user", "content": "oi"}], "max_tokens": 1})
        if status >= 400:
            raise ProviderError(_message(data, status), status)

    async def publish_file(self, key: str, path: Path, content_type: str) -> str:
        """NVIDIA reads reference media inline (base64 data URI), so there is nothing to upload."""
        if path.stat().st_size > 32 * 2**20:
            raise ProviderError("A reference file can be at most 32 MB with NVIDIA.", 400)
        return f"data:{content_type};base64,{base64.b64encode(path.read_bytes()).decode()}"

    async def generate_image(self, key: str, body: dict) -> list[Output]:
        slug = str(body.get("model") or IMAGE_MODELS[0][0])
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise ProviderError("Write a prompt first.", 400)
        if slug == VIDEO_SLUG:
            return [await self._cosmos_image(key, body, prompt)]
        known = {row[0]: row for row in IMAGE_MODELS}
        if slug not in known:
            raise ProviderError(f"NVIDIA model {slug} is not in this app's NVIDIA catalog.", 400)
        _slug, _label, _creator, steps, cap = known[slug]
        width, height = _size(body.get("aspect_ratio"), cap)
        payload: dict = {"prompt": prompt[:2000], "width": width, "height": height, "steps": steps}
        if slug.startswith("stabilityai/"):       # SD 3.5 takes a ratio instead of pixels
            payload = {"prompt": prompt[:2000], "cfg_scale": 4.5,
                       "aspect_ratio": str(body.get("aspect_ratio") or "1:1"), "steps": steps}
        refs = [r for r in _refs(body) if r.startswith("data:image/")]
        if refs:                                  # hosted preview may only accept example images; error shows as-is
            payload["image"] = refs[:10]
            if slug.endswith("flux.2-klein-4b"):
                payload["mode"] = "Image Editing"
        outputs: list[Output] = []
        for _ in range(parse_int(body, "n", 1, 1, 4)):
            status, data = await self._call(key, "POST", f"{GENAI_API}/genai/{slug}", json=payload)
            if status >= 400:
                raise ProviderError(_message(data, status), status)
            artifacts = data.get("artifacts") or []
            if not artifacts or not artifacts[0].get("base64"):
                raise ProviderError("NVIDIA returned no image.")
            if artifacts[0].get("finishReason") not in (None, "SUCCESS"):
                raise ProviderError(f"NVIDIA did not finish the image ({artifacts[0].get('finishReason')}).")
            outputs.append(Output(content=base64.b64decode(artifacts[0]["base64"]),
                                  content_type="image/jpeg"))
        return outputs

    async def _cosmos_image(self, key: str, body: dict, prompt: str) -> Output:
        payload = {"model_mode": "text2image", "prompt": prompt,
                   "resolution": self._cosmos_resolution(body, image=True)}
        status, data = await self._call(key, "POST", f"{GENAI_API}/cosmos/{VIDEO_SLUG}", json=payload)
        if status >= 400:
            raise ProviderError(_message(data, status), status)
        if not data.get("b64_image"):
            raise ProviderError("NVIDIA Cosmos returned no image.")
        return Output(content=base64.b64decode(data["b64_image"]), content_type="image/jpeg")

    def _cosmos_resolution(self, body: dict, image: bool = False) -> str:
        ratio = str(body.get("aspect_ratio") or "16:9").replace(":", "_")
        if ratio not in ("16_9", "1_1", "9_16", "4_3", "3_4"):
            ratio = "16_9"
        tier = "720" if image or str(body.get("resolution") or "").startswith("720") else "480"
        return f"{tier}_{ratio}"

    async def start_video(self, key: str, body: dict) -> str:
        prompt = str(body.get("prompt") or "").strip()
        refs = _refs(body)
        video_ref = next((r for r in refs if r.startswith("data:video/") or
                          re.search(r"\.(mp4|mov|webm)(\?|$)", r, re.I)), None)
        image_ref = next((r for r in refs if r != video_ref), None)
        if video_ref:
            mode, reference = "video2video", video_ref
        elif image_ref:
            mode, reference = "image2video", image_ref
        else:
            mode, reference = "text2video", None
        if mode == "text2video" and not prompt:
            raise ProviderError("Write a prompt first.", 400)
        resolution = self._cosmos_resolution(body)
        tier = resolution.split("_")[0]
        max_frames = {"256": 397, "480": 297, "720": 197}[tier]
        seconds = parse_duration(body, default=5, lo=1, hi=60)
        frames = max(25, min(max_frames, int(round(seconds * 24))))
        payload: dict = {"model_mode": mode, "resolution": resolution,
                         "num_frames": frames, "fps": 24, "num_inference_steps": 35}
        if prompt:
            payload["prompt"] = prompt
        if reference:
            payload["input_reference"] = reference
        job_id = f"nvidia-{uuid.uuid4().hex}"
        self._jobs[job_id] = {"state": "pending", "outputs": [], "error": None}
        asyncio.create_task(self._run_video(key, job_id, payload))
        return job_id

    async def _run_video(self, key: str, job_id: str, payload: dict) -> None:
        try:
            status, data = await self._call(key, "POST", f"{GENAI_API}/cosmos/{VIDEO_SLUG}", json=payload)
            if status >= 400:
                raise ProviderError(_message(data, status), status)
            if not data.get("b64_video"):
                raise ProviderError("NVIDIA Cosmos returned no video.")
            self._jobs[job_id] = {"state": "done", "error": None,
                                  "outputs": [Output(content=base64.b64decode(data["b64_video"]),
                                                     content_type="video/mp4")]}
        except ProviderError as exc:
            self._jobs[job_id] = {"state": "failed", "outputs": [], "error": exc.message}
        except Exception as exc:                  # noqa: BLE001 — the job must end with a readable error
            self._jobs[job_id] = {"state": "failed", "outputs": [],
                                  "error": f"NVIDIA video failed: {type(exc).__name__}"}

    async def video_status(self, key: str, job_id: str) -> VideoStatus:
        job = self._jobs.get(job_id)
        if not job:
            return VideoStatus("failed", error=("This NVIDIA video job is no longer in memory "
                                                "(the server restarted). Generate it again."))
        if job["state"] == "done":
            outputs = job["outputs"]
            self._jobs.pop(job_id, None)
            return VideoStatus("done", outputs=outputs)
        if job["state"] == "failed":
            error = job["error"]
            self._jobs.pop(job_id, None)
            return VideoStatus("failed", error=error)
        return VideoStatus("pending")

    # ── chat (AI Agent, studios, prompt writing) ──────────────────────────────
    async def chat(self, key: str, body: dict) -> tuple[int, dict]:
        request = dict(body)
        model = str(request.get("model") or "")
        if model not in CHAT_MODELS and not model.startswith(("nvidia/", "meta/", "qwen/", "deepseek-ai/",
                                                               "moonshotai/", "z-ai/", "mistralai/")):
            request["model"] = CHAT_MODELS[0]     # the studios ask for other providers' models by name
        status, data = await self._call(key, "POST", f"{CHAT_API}/chat/completions", json=request)
        if status >= 400 and request["model"] != CHAT_MODELS[0]:
            request["model"] = CHAT_MODELS[0]     # a retired/renamed model falls back once, visibly in the reply
            status, data = await self._call(key, "POST", f"{CHAT_API}/chat/completions", json=request)
        return status, data

    # ── price: free trial, so the honest estimate is zero with the limit named ─
    def estimate_now(self, key: str, query: dict) -> dict:
        return {"available": True, "total": 0, "max_total": 0}

    async def estimate(self, key: str, query: dict) -> dict:
        return self.estimate_now(key, query)


provider = Nvidia()

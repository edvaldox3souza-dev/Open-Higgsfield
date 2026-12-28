"""Hugging Face ZeroGPU Spaces: free video generation with the visitor's token.

Verified 2026-12-27: a free HF account gets ~5 min of ZeroGPU per day; the
token (https://huggingface.co/settings/tokens) spends the visitor's own quota.
Nothing is embedded in the site. Each Space is a Gradio app: POST the call,
get an event_id, then read the SSE stream for complete/error.

Schemas discovered live on 2026-12-27 via /gradio_api/openapi.json:
  - Lightricks/LTX-2.5 (official): POST /gradio_api/call/v2/run
    {prompt, image_path (FileData, optional), height 512-1536, width 512-1536,
     duration_s 1.0-5.0, seed, decoder diffusion|conv, auto_len,
     randomize_seed, do_enhance}; SSE GET /gradio_api/call/run/<event_id>
  - zerogpu-aoti/wan2-2-fp8da-aoti-faster (Wan 2.2 image-to-video):
    POST /run/generate_video {input_image (ImageData), prompt, steps 1-30,
     negative_prompt, duration_seconds 0.5-5.0, guidance_scale 0-10,
     guidance_scale_2 0-10, seed, randomize_seed};
    SSE GET /gradio_api/call/generate_video/<event_id>
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import httpx

from .base import Output, Provider, ProviderError, VideoStatus, parse_duration, ref_urls

TIMEOUT = httpx.Timeout(60.0, connect=20.0)
SSE_TIMEOUT = httpx.Timeout(30.0, connect=20.0, read=25.0)

# Spaces configuráveis: slug do modelo -> definição real do Space.
SPACES = [
    {
        "slug": "hf-ltx-2-5",
        "label": "LTX-2.5 · Hugging Face (grátis)",
        "creator": "Lightricks",
        "space": "Lightricks/LTX-2.5",
        "host": "https://lightricks-ltx-2-5.hf.space",
        "post_path": "/gradio_api/call/v2/run",
        "status_path": "/gradio_api/call/run/{event_id}",
        "modes": ["text_to_video", "image_to_video"],
        "ratios": ["16:9", "9:16", "1:1", "4:3", "3:4"],
        "durations": [3, 4, 5],
        "resolutions": ["720p", "480p"],
    },
    {
        "slug": "hf-wan2-2",
        "label": "Wan 2.2 imagem→vídeo · Hugging Face (grátis)",
        "creator": "Wan (Alibaba)",
        "space": "zerogpu-aoti/wan2-2-fp8da-aoti-faster",
        "host": "https://zerogpu-aoti-wan2-2-fp8da-aoti-faster.hf.space",
        "post_path": "/run/generate_video",
        "status_path": "/gradio_api/call/generate_video/{event_id}",
        "modes": ["image_to_video"],
        "ratios": ["16:9", "9:16", "1:1"],
        "durations": [3, 4, 5],
        "resolutions": ["720p"],
    },
    {
        "slug": "hf-kandinsky-6",
        "label": "Kandinsky 6 vídeo+áudio · Hugging Face (grátis)",
        "creator": "Kandinsky Lab",
        "space": "kandinskylab/Kandinsky-6.0-Pro-distill-5s",
        "host": "https://kandinskylab-kandinsky-6-0-pro-distill-5s.hf.space",
        "post_path": "/gradio_api/call/v2/generate",
        "status_path": "/gradio_api/call/generate/{event_id}",
        "modes": ["text_to_video", "image_to_video"],
        "ratios": ["16:9"], "durations": [5], "resolutions": ["720p"],
    },
    {
        "slug": "hf-cogvideox-2b",
        "label": "CogVideoX-2B texto→vídeo · Hugging Face (grátis)",
        "creator": "Zhipu / Z.ai",
        "space": "zai-org/CogVideoX-2B-Space",
        "host": "https://zai-org-cogvideox-2b-space.hf.space",
        "post_path": "/run/generate",
        "status_path": "/gradio_api/call/generate/{event_id}",
        "modes": ["text_to_video"],
        "ratios": ["16:9"], "durations": [6], "resolutions": ["480p"],
    },
    {
        "slug": "hf-wan-flf2v",
        "label": "Wan 2.2 primeiro/último frame · Hugging Face (grátis)",
        "creator": "Wan (Alibaba)",
        "space": "multimodalart/wan-2-2-first-last-frame",
        "host": "https://multimodalart-wan-2-2-first-last-frame.hf.space",
        "post_path": "/run/generate_video",
        "status_path": "/gradio_api/call/generate_video/{event_id}",
        "modes": ["image_to_video"],
        "ratios": ["16:9", "9:16", "1:1"], "durations": [3, 4, 5],
        "resolutions": ["720p"], "end_image": True,
    },
]
_BY_SLUG = {s["slug"]: s for s in SPACES}
_DIMS = {"16:9": (720, 1280), "9:16": (1280, 720), "1:1": (960, 960),
         "4:3": (960, 1280), "3:4": (1280, 960)}


def _row(space: dict) -> dict:
    return {
        "key": re.sub(r"[^a-z0-9]", "", space["slug"].lower()),
        "label": space["label"],
        "creator": space["creator"],
        "search_alias": "hugging face zerogpu free gratis video wan ltx",
        "providers": [{
            "slug": space["slug"], "provider": "Hugging Face ZeroGPU (grátis)",
            "modes": space["modes"], "price": "Grátis (cota ZeroGPU)",
            "price_value": 0, "end_image": bool(space.get("end_image")), "ratios": space["ratios"],
            "img_tiers": [], "img_qualities": [], "custom_size": "",
            "durations": space["durations"], "ref_max_total_secs": None,
            "resolutions": space["resolutions"], "res_prices": None,
            "ref_video_billed": False, "default_resolution": "720p",
            "img_formats": [], "img_backgrounds": [], "img_format_text_only": False,
        }],
    }


def _friendly(status: int, text: str) -> str:
    low = text.lower()
    if status in (401, 403) or "unauthorized" in low or "invalid token" in low:
        return "Token do Hugging Face recusado. Confira o token gratuito em huggingface.co/settings/tokens."
    if "quota" in low or "zerogpu" in low and ("exceed" in low or "limit" in low):
        return "Cota gratuita ZeroGPU esgotada por hoje (5 min de GPU/dia). Tente amanhã ou use outro provedor."
    if status == 429 or "queue" in low:
        return f"Fila do Space cheia no Hugging Face ({status}): {text[:200]}"
    if status >= 500:
        return f"Space do Hugging Face fora do ar ou ocupado ({status}): {text[:200]}"
    return f"Hugging Face retornou {status}: {text[:300]}"


class HuggingFace(Provider):
    id = "huggingface"
    name = "Hugging Face ZeroGPU (vídeo + música grátis)"
    key_env = "HF_TOKEN"
    key_url = "https://huggingface.co/settings/tokens"
    key_placeholder = "Token gratuito do Hugging Face (cota ZeroGPU: 5 min de GPU/dia)"

    def catalog(self, kind: str) -> list[dict]:
        if kind != "video":
            return []
        return [_row(s) for s in SPACES]

    def options(self) -> dict:
        return {"caps": {}, "auto_locks_duration": [], "auto_upscale": [], "draft": [],
                "ultrawide": [], "seed": [], "no_auto": [], "no_ref_video": [],
                "pinned": False, "prompt_extend": [], "audio": []}

    def video_caps(self, slug: str) -> dict:
        space = _BY_SLUG.get(slug, SPACES[0])
        return {"image": "image_to_video" in space["modes"], "refs": False,
                "durations": space["durations"]}

    async def check_key(self, key: str) -> None:
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                resp = await client.get("https://huggingface.co/api/whoami-v2",
                                        headers={"Authorization": f"Bearer {key}"})
        except httpx.HTTPError as exc:
            raise ProviderError(f"Hugging Face não respondeu: {exc}", 502)
        if resp.status_code != 200:
            raise ProviderError(_friendly(resp.status_code, resp.text), 401)

    async def publish_file(self, key: str, path: Path, content_type: str) -> str:
        if path.stat().st_size > 16 * 1024 * 1024:
            raise ProviderError("Arquivo de referência grande demais (máx. 16 MB).", 400)
        raw = path.read_bytes()
        return f"data:{content_type or 'application/octet-stream'};base64," + base64.b64encode(raw).decode()

    def _payload(self, space: dict, body: dict) -> dict:
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise ProviderError("Write a prompt first.", 400)
        seconds = int(parse_duration(body, default=5, lo=1, hi=5))
        start = str(body.get("start_image_url") or "")
        refs = ref_urls(body, ("image_url",))
        image = start or (refs[0] if refs else "")
        if space["slug"] == "hf-ltx-2-5":
            ratio = str(body.get("aspect_ratio") or "16:9")
            height, width = _DIMS.get(ratio, _DIMS["16:9"])
            if str(body.get("resolution") or "720p").lower() == "480p":
                height, width = int(height * 2 / 3) // 32 * 32, int(width * 2 / 3) // 32 * 32
            data: dict = {"prompt": prompt, "height": height, "width": width,
                          "duration_s": float(seconds), "seed": 42,
                          "decoder": "diffusion", "auto_len": False,
                          "randomize_seed": True, "do_enhance": True}
            if image:
                data["image_path"] = {"path": image, "meta": {"_type": "gradio.FileData"}}
            return data
        if space["slug"] == "hf-kandinsky-6":
            data = {"prompt": prompt, "use_beautifier": True, "seed": 42}
            if image:
                data["image"] = {"path": image, "meta": {"_type": "gradio.FileData"}}
            return data
        if space["slug"] == "hf-cogvideox-2b":
            return {"prompt": prompt, "num_inference_steps": 50,
                    "guidance_scale": 6.0}
        if space["slug"] == "hf-wan-flf2v":
            end = str(body.get("end_image_url") or "")
            if not image or not end:
                raise ProviderError(
                    "O Wan primeiro/último frame precisa da imagem inicial E da "
                    "imagem final. Envie as duas ou use outro modelo.", 400)
            return {
                "start_image_pil": {"url": image, "meta": {"_type": "gradio.FileData"}},
                "end_image_pil": {"url": end, "meta": {"_type": "gradio.FileData"}},
                "prompt": prompt, "negative_prompt": "",
                "duration_seconds": float(seconds), "steps": 8,
                "guidance_scale": 1.0, "guidance_scale_2": 1.0,
                "seed": 42, "randomize_seed": True}
        # Wan 2.2: imagem é obrigatória no schema real do Space.
        if not image:
            raise ProviderError(
                "O Wan 2.2 do Hugging Face é imagem→vídeo: envie uma imagem inicial "
                "ou use o LTX-2.5 para texto→vídeo.", 400)
        return {
            "input_image": {"url": image, "meta": {"_type": "gradio.FileData"}},
            "prompt": prompt, "steps": 8, "negative_prompt": "",
            "duration_seconds": float(seconds), "guidance_scale": 1.0,
            "guidance_scale_2": 1.0, "seed": 42, "randomize_seed": True}

    async def start_video(self, key: str, body: dict) -> str:
        slug = str(body.get("model") or SPACES[0]["slug"])
        space = _BY_SLUG.get(slug, SPACES[0])
        payload = self._payload(space, body)
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                resp = await client.post(
                    space["host"] + space["post_path"], json=payload,
                    headers={"Authorization": f"Bearer {key}",
                             "Content-Type": "application/json"})
        except httpx.HTTPError as exc:
            raise ProviderError(f"Space {space['space']} não respondeu: {exc}", 502)
        if resp.status_code >= 400:
            raise ProviderError(_friendly(resp.status_code, resp.text), resp.status_code)
        try:
            event_id = str(resp.json().get("event_id") or "")
        except ValueError:
            event_id = ""
        if not event_id:
            raise ProviderError(
                f"O Space {space['space']} não retornou event_id: {resp.text[:200]}", 502)
        return f"{space['slug']}|{event_id}"

    async def video_status(self, key: str, job_id: str) -> VideoStatus:
        slug, _, event_id = job_id.partition("|")
        space = _BY_SLUG.get(slug, SPACES[0])
        if not event_id:
            event_id = job_id
        url = space["host"] + space["status_path"].format(event_id=event_id)
        event, data_lines = "", []
        try:
            async with httpx.AsyncClient(timeout=SSE_TIMEOUT) as client:
                async with client.stream("GET", url,
                                         headers={"Authorization": f"Bearer {key}"}) as resp:
                    if resp.status_code >= 400:
                        text = (await resp.aread()).decode("utf-8", "replace")
                        return VideoStatus(state="failed",
                                           error=_friendly(resp.status_code, text))
                    async for line in resp.aiter_lines():
                        if line.startswith("event:"):
                            event = line[6:].strip()
                        elif line.startswith("data:"):
                            data_lines.append(line[5:].strip())
                        elif not line and event in ("complete", "error"):
                            break
                        elif not line:
                            event, data_lines = "", []  # heartbeat: segue lendo
        except httpx.TimeoutException:
            return VideoStatus(state="pending")  # fila/GPU trabalhando; polling continua
        except httpx.HTTPError as exc:
            return VideoStatus(state="failed",
                               error=f"Space {space['space']} não respondeu: {exc}")
        raw = "\n".join(data_lines)
        if event == "error":
            msg = raw.strip('"') or "erro desconhecido"
            return VideoStatus(state="failed", error=_friendly(503, msg))
        if event == "complete":
            try:
                data = json.loads(raw) if raw else []
            except ValueError:
                data = []
            outputs = []
            for item in data if isinstance(data, list) else [data]:
                url_out = ""
                if isinstance(item, dict):
                    url_out = str(item.get("url") or "")
                    if not url_out and item.get("path"):
                        url_out = f"{space['host']}/gradio_api/file={item['path']}"
                elif isinstance(item, str) and item.startswith("http"):
                    url_out = item
                if url_out:
                    outputs.append(Output(url=url_out, content_type="video/mp4"))
            if outputs:
                return VideoStatus(state="done", outputs=outputs)
            return VideoStatus(state="failed",
                               error=f"O Space {space['space']} concluiu sem retornar o vídeo: {raw[:200]}")
        # heartbeat / generating / process_starts: ainda na fila ou gerando.
        return VideoStatus(state="pending")

    def estimate_now(self, key: str, query: dict) -> dict:
        return {"available": True, "total": 0, "max_total": 0}


    def audio(self) -> dict:
        return {"music": {"models": [{"id": "hf-ace-step-1-5", "label": "ACE-Step 1.5 · Hugging Face (grátis)", "lyrics": True, "instrumental": True, "duration": [10, 180]}], "default": "hf-ace-step-1-5"}}

    async def music(self, key: str, body: dict):
        host = "https://johnblick187-tk-ace-step.hf.space"
        payload = {"data": [str(body.get("prompt") or ""), str(body.get("lyrics") or ""), False, float(body.get("duration") or 180), 104, "C major", "4/4", "pt", "turbo", 8, 3.0, -1, False, 0.85, 2.0, 0.9]}
        headers = {"Authorization": f"Bearer {key}"}
        async with httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=20.0)) as client:
            resp = await client.post(f"{host}/gradio_api/call/compose", json=payload, headers=headers)
            if resp.status_code != 200:
                raise ProviderError(_friendly(resp.status_code, resp.text), 502)
            event_id = resp.json().get("event_id")
            async with client.stream("GET", f"{host}/gradio_api/call/compose/{event_id}", headers=headers) as stream:
                async for line in stream.aiter_lines():
                    if line.startswith("data:"):
                        data = json.loads(line[5:].strip() or "null")
                        if isinstance(data, list) and data:
                            item = data[0]
                            url = item.get("url") if isinstance(item, dict) else None
                            if url:
                                audio = await client.get(url, headers=headers)
                                return Output(content=audio.content, content_type="audio/wav"), 0.0
                        if isinstance(data, dict) and data.get("error"):
                            raise ProviderError(str(data["error"])[:300], 502)
        raise ProviderError("ACE-Step não retornou áudio (cota ZeroGPU?).", 502)

    async def estimate(self, key: str, query: dict) -> dict:
        return self.estimate_now(key, query)


provider = HuggingFace()

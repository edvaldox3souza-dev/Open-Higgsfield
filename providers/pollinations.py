"""Pollinations (https://pollinations.ai): free image generation.

Two real routes, both free:
  - Classic, no account and no key: GET https://image.pollinations.ai/prompt/<prompt>
    (model `sana`, about one image per 45 seconds per IP, up to 768x768). In Settings,
    paste any word with 8+ characters as the "key" (for example `gratis123`) to unlock
    the app; nothing is sent anywhere.
  - With a free Pollinations key (sk_/pk_ from enter.pollinations.ai): the newer
    https://gen.pollinations.ai/image/<prompt> API and its FLUX/Klein models, spending
    the account's free Pollen balance.

Video, audio and chat are not announced here; use NVIDIA or another provider for those.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import quote

import httpx

from .base import Output, Provider, ProviderError, parse_int

CLASSIC = os.environ.get("POLLINATIONS_CLASSIC_URL", "https://image.pollinations.ai").rstrip("/")
GEN = os.environ.get("POLLINATIONS_BASE_URL", "https://gen.pollinations.ai").rstrip("/")
TIMEOUT = httpx.Timeout(300.0, connect=20.0)
RATIOS = ["16:9", "3:2", "4:3", "1:1", "3:4", "2:3", "9:16"]


def _row(slug: str, label: str) -> dict:
    return {"key": re.sub(r"[^a-z0-9]", "", slug.lower()), "label": label, "creator": "Pollinations",
            "providers": [{"slug": slug, "provider": "Pollinations (grátis)", "modes": ["text_to_image"],
                           "price": "Grátis", "price_value": 0, "end_image": False, "ratios": RATIOS,
                           "img_tiers": [], "img_qualities": [], "custom_size": "", "durations": None,
                           "ref_max_total_secs": None, "resolutions": [], "res_prices": None,
                           "ref_video_billed": False, "default_resolution": None, "img_formats": [],
                           "img_backgrounds": [], "img_format_text_only": False}],
            "search_alias": "pollinations free gratis"}


class Pollinations(Provider):
    id = "pollinations"
    name = "Pollinations (imagem grátis)"
    key_env = "POLLINATIONS_API_KEY"
    key_url = "https://enter.pollinations.ai/keys"
    key_placeholder = "gratis123 (sem conta) ou sk_..."

    def catalog(self, kind: str) -> list[dict]:
        if kind != "image":
            return []
        return [_row("sana", "Sana (grátis, sem conta)"),
                _row("flux", "FLUX (com chave gratuita)"),
                _row("klein", "Klein (com chave gratuita)")]

    def options(self) -> dict:
        return {"caps": {}, "auto_locks_duration": [], "auto_upscale": [], "draft": [],
                "ultrawide": [], "seed": ["sana", "flux", "klein"], "no_auto": [], "no_ref_video": [],
                "pinned": False, "prompt_extend": [], "audio": []}

    def video_caps(self, slug: str) -> dict:
        return {}

    async def check_key(self, key: str) -> None:
        # The classic route needs no key at all; a real sk_/pk_ key is only proven by generating.
        return None

    async def publish_file(self, key: str, path: Path, content_type: str) -> str:
        raise ProviderError("Pollinations free image generation does not take reference files here.", 400)

    async def generate_image(self, key: str, body: dict) -> list[Output]:
        prompt = str(body.get("prompt") or "").strip()
        if not prompt:
            raise ProviderError("Write a prompt first.", 400)
        slug = str(body.get("model") or "sana")
        ratio = str(body.get("aspect_ratio") or "1:1")
        m = re.fullmatch(r"(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)", ratio)
        rw, rh = (float(m.group(1)), float(m.group(2))) if m else (1.0, 1.0)
        has_key = key.startswith(("sk_", "pk_"))
        if slug == "sana" or not has_key:
            scale = 768 / max(rw, rh)
            width, height = max(256, int(rw * scale)), max(256, int(rh * scale))
            url = f"{CLASSIC}/prompt/{quote(prompt)}"
            params: dict = {"width": width, "height": height, "model": "sana", "nologo": "true"}
            headers: dict = {}
        else:
            scale = 1024 / max(rw, rh)
            width, height = max(256, int(rw * scale)), max(256, int(rh * scale))
            url = f"{GEN}/image/{quote(prompt)}"
            params = {"width": width, "height": height, "model": slug}
            headers = {"Authorization": f"Bearer {key}"}
        if body.get("seed") not in (None, ""):
            params["seed"] = parse_int(body, "seed", 0, 0, 2**31 - 1)
        outputs: list[Output] = []
        for _ in range(parse_int(body, "n", 1, 1, 4)):
            try:
                async with httpx.AsyncClient(timeout=TIMEOUT, follow_redirects=True) as client:
                    async with client.stream("GET", url, params=params, headers=headers) as response:
                        status, ctype = response.status_code, response.headers.get("content-type", "")
                        chunks, total = [], 0
                        async for chunk in response.aiter_bytes(1 << 20):
                            total += len(chunk)
                            if total > 32 * 1024 * 1024:   # teto: imagem não pode estourar a RAM
                                raise ProviderError("Pollinations retornou imagem grande demais (máx. 32 MB).", 413)
                            chunks.append(chunk)
                        content = b"".join(chunks)
            except httpx.HTTPError as exc:
                raise ProviderError("Could not reach Pollinations. Try again in a moment.") from exc
            if status in (402, 429):
                raise ProviderError("Pollinations free limit reached (about 1 image per 45 seconds "
                                    "without a key, or the free balance ended). Wait a bit and try again.",
                                    status)
            if status >= 400 or not ctype.startswith("image/"):
                raise ProviderError(f"Pollinations returned an error ({status}). "
                                    "For FLUX/Klein, paste a free key from enter.pollinations.ai/keys.",
                                    status if status >= 400 else 502)
            outputs.append(Output(content=content, content_type=ctype or "image/jpeg"))
            if "seed" in params:
                params["seed"] = int(params["seed"]) + 1
        return outputs

    def estimate_now(self, key: str, query: dict) -> dict:
        return {"available": True, "total": 0, "max_total": 0}

    async def estimate(self, key: str, query: dict) -> dict:
        return self.estimate_now(key, query)


provider = Pollinations()

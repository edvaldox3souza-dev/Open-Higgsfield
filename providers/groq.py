"""Groq (https://console.groq.com): free chat and speech-to-text with your Groq key.

Groq's free tier is real and permanent (daily quotas per model, no card). It has no image
or video generation, so this provider exists for the AI Agent, the studios' scripts and
AI Clipping's transcription (Whisper). Pick NVIDIA or Pollinations to generate media.
"""

from __future__ import annotations

import os
from pathlib import Path

import httpx

from .base import Provider, ProviderError

API = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
TIMEOUT = httpx.Timeout(300.0, connect=20.0)
CHAT_MODELS = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]


class Groq(Provider):
    id = "groq"
    name = "Groq (grátis: agente + transcrição)"
    key_env = "GROQ_API_KEY"
    key_url = "https://console.groq.com/keys"
    key_placeholder = "gsk_..."
    chat_models = CHAT_MODELS
    transcribe_models = ["whisper-large-v3-turbo", "whisper-large-v3"]

    def catalog(self, kind: str) -> list[dict]:
        return []                                  # no image/video models on Groq

    def options(self) -> dict:
        return {"caps": {}, "auto_locks_duration": [], "auto_upscale": [], "draft": [],
                "ultrawide": [], "seed": [], "no_auto": [], "no_ref_video": [],
                "pinned": False, "prompt_extend": [], "audio": []}

    def video_caps(self, slug: str) -> dict:
        return {}

    async def _call(self, key: str, method: str, path: str, **kwargs) -> tuple[int, dict]:
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT) as client:
                response = await client.request(method, API + path,
                                                headers={"Authorization": f"Bearer {key}"}, **kwargs)
        except httpx.HTTPError as exc:
            raise ProviderError("Could not reach Groq. Try again in a moment.") from exc
        try:
            data = response.json()
        except ValueError:
            data = {}
        return response.status_code, data if isinstance(data, dict) else {}

    @staticmethod
    def _message(data: dict, status: int) -> str:
        if status == 401:
            return "Groq did not accept this key. Create a free key at console.groq.com/keys."
        if status == 429:
            return "Groq free daily/minute limit reached. Wait or pick another provider."
        err = data.get("error")
        text = err.get("message") if isinstance(err, dict) else err if isinstance(err, str) else ""
        return str(text or f"Groq returned an error ({status}).")[:400]

    async def check_key(self, key: str) -> None:
        status, data = await self._call(key, "GET", "/models")
        if status >= 400:
            raise ProviderError(self._message(data, status), status)

    async def publish_file(self, key: str, path: Path, content_type: str) -> str:
        raise ProviderError("Groq does not take reference files in this app.", 400)

    async def chat(self, key: str, body: dict) -> tuple[int, dict]:
        request = dict(body)
        if str(request.get("model") or "") not in CHAT_MODELS:
            request["model"] = CHAT_MODELS[0]
        status, data = await self._call(key, "POST", "/chat/completions", json=request)
        if status >= 400 and request["model"] != CHAT_MODELS[-1]:
            request["model"] = CHAT_MODELS[-1]
            status, data = await self._call(key, "POST", "/chat/completions", json=request)
        return status, data

    async def transcribe(self, key: str, model: str, audio: bytes, filename: str) -> dict:
        status, data = await self._call(
            key, "POST", "/audio/transcriptions",
            files={"file": (filename, audio, "audio/mpeg")},
            data={"model": model, "response_format": "verbose_json",
                  "timestamp_granularities[]": "segment"})
        if status >= 400:
            raise ProviderError(self._message(data, status), status)
        return data


provider = Groq()

"""Narração grátis via serviço de voz do Microsoft Edge (Edge TTS).

Sem conta e sem chave: no Settings cole qualquer palavra com 8+ caracteres
(ex. `gratis123`) só para liberar o app; nada é enviado como credencial.
Usa a biblioteca `edge-tts` (leve, mantém o protocolo/assinatura atual do
serviço do Edge) — implementar o WebSocket na mão quebrou com HTTP 403
quando a Microsoft mudou a assinatura para a v2, por isso a dependência.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from .base import Output, Provider, ProviderError

VOICES = [
    ("pt-BR-FranciscaNeural", "Francisca (PT-BR, feminina)"),
    ("pt-BR-AntonioNeural", "Antônio (PT-BR, masculina)"),
    ("pt-BR-ThalitaNeural", "Thalita (PT-BR, feminina)"),
    ("en-US-AriaNeural", "Aria (EN-US, feminina)"),
    ("en-US-GuyNeural", "Guy (EN-US, masculina)"),
    ("en-GB-SoniaNeural", "Sonia (EN-GB, feminina)"),
]
DEFAULT_VOICE = VOICES[0][0]


class EdgeTTS(Provider):
    id = "edgetts"
    name = "Narração grátis (Edge TTS)"
    key_env = "EDGETTS_KEY"
    key_url = "https://www.microsoft.com/pt-br/edge"
    key_placeholder = "gratis123 (sem conta, qualquer palavra)"

    def catalog(self, kind: str) -> list[dict]:
        return []

    def options(self) -> dict:
        return {"caps": {}, "auto_locks_duration": [], "auto_upscale": [], "draft": [],
                "ultrawide": [], "seed": [], "no_auto": [], "no_ref_video": [],
                "pinned": False, "prompt_extend": [], "audio": []}

    def video_caps(self, slug: str) -> dict:
        return {}

    async def check_key(self, key: str) -> None:
        if len((key or "").strip()) < 8:
            raise ProviderError("Cole qualquer palavra com 8+ caracteres (ex. gratis123); "
                                "a narração Edge TTS não precisa de conta nem chave.", 400)

    def audio(self) -> dict:
        return {"speech_voices": [{"id": vid, "label": label, "model": "edge-tts", "voice": vid}
                                  for vid, label in VOICES]}

    async def speech(self, key: str, model: str, voice: str, text: str) -> Output:
        text = (text or "").strip()
        if not text:
            raise ProviderError("Escreva o texto da narração primeiro.", 400)
        if len(text) > 5000:
            raise ProviderError(
                f"Texto longo demais para uma narração ({len(text)} caracteres, máx. 5.000). "
                "Divida em partes — nada foi cortado em silêncio.", 400)
        voice = voice if voice in dict(VOICES) else DEFAULT_VOICE
        try:
            import edge_tts
        except ImportError as exc:
            raise ProviderError("Biblioteca edge-tts não instalada no servidor.", 502) from exc
        proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or None
        audio = bytearray()

        async def _collect() -> None:
            communicate = edge_tts.Communicate(text, voice, proxy=proxy)
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio.extend(chunk["data"])
                    if len(audio) > 25 * 1024 * 1024:
                        raise ProviderError("Narração grande demais (máx. 25 MB). Divida o texto.", 413)

        try:
            await asyncio.wait_for(_collect(), timeout=120)   # sem timeout a página travava para sempre
        except ProviderError:
            raise
        except asyncio.TimeoutError as exc:
            raise ProviderError("Edge TTS demorou demais (120s) e foi interrompido. Tente de novo.", 504) from exc
        except Exception as exc:  # rede/serviço: mostra o erro real
            raise ProviderError(f"Edge TTS recusou ou não respondeu: {exc}", 502) from exc
        if not audio:
            raise ProviderError("Edge TTS não retornou áudio. Tente de novo em alguns minutos.", 502)
        return Output(content=bytes(audio), content_type="audio/mpeg")

    async def publish_file(self, key: str, path: Path, content_type: str) -> str:
        raise ProviderError("Narração grátis não recebe arquivos de referência.", 400)

    def estimate_now(self, key: str, query: dict) -> dict:
        return {"available": True, "total": 0, "max_total": 0}

    async def estimate(self, key: str, query: dict) -> dict:
        return self.estimate_now(key, query)


provider = EdgeTTS()

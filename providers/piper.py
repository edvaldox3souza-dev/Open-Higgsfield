"""Narração local com Piper (voz pt_BR-faber-medium, CC0), sem rede na síntese.

Reserva offline do Edge TTS: roda no próprio servidor (ONNX, CPU), sem conta
e sem chave — no Settings cole qualquer palavra com 8+ caracteres (ex.
`gratis123`). O modelo (~63 MB) NÃO vai no repositório: é baixado uma vez,
sob demanda na primeira utilização, da fonte oficial
(huggingface.co/rhasspy/piper-voices) para DATA_DIR/piper-voices e fica em
cache. Biblioteca `piper-tts` (wheel ~35 MB com onnxruntime) em vez de
sherpa-onnx (wheel maior e API mais pesada) — é a rota oficial do Piper.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import httpx

from .base import Output, Provider, ProviderError

VOICE = "pt_BR-faber-medium"
VOICES = [(VOICE, "Faber (PT-BR, masculina, local)")]
BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/pt/pt_BR/faber/medium"

_lock = threading.Lock()


def _model_dir() -> Path:
    data = Path(os.environ.get("DATA_DIR") or Path(__file__).parent.parent / "data")
    return data / "piper-voices"


def _ensure_model() -> tuple[Path, Path]:
    """Baixa .onnx + .json uma vez (cache em DATA_DIR); erro claro se falhar.

    Dentro do lock: duas narrações simultâneas não baixam o modelo duas vezes
    nem leem arquivo pela metade (corrida apontada na auditoria).
    """
    with _download_lock:
        return _ensure_model_locked()


_download_lock = threading.Lock()


def _ensure_model_locked() -> tuple[Path, Path]:
    folder = _model_dir()
    model, config = folder / f"{VOICE}.onnx", folder / f"{VOICE}.onnx.json"
    if model.exists() and model.stat().st_size > 1_000_000 and config.exists():
        return model, config
    folder.mkdir(parents=True, exist_ok=True)
    for path in (model, config):
        if path.exists() and path.stat().st_size > 0 and path is config:
            continue
        tmp = path.with_suffix(path.suffix + ".part")
        try:
            with httpx.stream("GET", f"{BASE_URL}/{path.name}", follow_redirects=True,
                              timeout=httpx.Timeout(180.0, connect=30.0)) as resp:
                resp.raise_for_status()
                total = 0
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_bytes(1 << 20):
                        total += len(chunk)
                        if total > 128 * 1024 * 1024:   # teto: modelo oficial tem ~63 MB
                            raise ProviderError("Download da voz Piper grande demais; interrompido.", 502)
                        fh.write(chunk)
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            raise ProviderError(
                f"Não consegui baixar a voz local Piper ({path.name}) da fonte oficial: {exc}. "
                "Confira a internet do servidor e tente de novo.", 502) from exc
        tmp.replace(path)
    return model, config


_WORKER = """
import sys, wave
from piper import PiperVoice
model, config, out = sys.argv[1], sys.argv[2], sys.argv[3]
voice = PiperVoice.load(model, config_path=config)
with wave.open(out, "wb") as wav_file:
    voice.synthesize_wav(sys.stdin.read(), wav_file)
"""


def _synthesize(text: str) -> bytes:
    # Subprocesso isolado: o pico de RAM do ONNX (~190 MB medidos) é liberado
    # ao fim de cada narração e não fica residente no processo do app (256 MB).
    model, config = _ensure_model()
    with _lock:  # uma síntese por vez: protege RAM/CPU do servidor free
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            out_path = tmp.name
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _WORKER, str(model), str(config), out_path],
                input=text, capture_output=True, text=True, timeout=180)
            if proc.returncode != 0:
                detail = (proc.stderr or "").strip().splitlines()
                raise ProviderError(
                    "Narração local Piper falhou: " + (detail[-1] if detail else "erro desconhecido"), 502)
            return Path(out_path).read_bytes()
        finally:
            Path(out_path).unlink(missing_ok=True)


class Piper(Provider):
    id = "piper"
    name = "Narração local (Piper)"
    key_env = "PIPER_KEY"
    key_url = "https://github.com/rhasspy/piper"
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
                                "a narração local Piper não precisa de conta nem chave.", 400)

    def audio(self) -> dict:
        return {"speech_voices": [{"id": vid, "label": label, "model": "piper", "voice": vid}
                                  for vid, label in VOICES]}

    async def speech(self, key: str, model: str, voice: str, text: str) -> Output:
        text = (text or "").strip()
        if not text:
            raise ProviderError("Escreva o texto da narração primeiro.", 400)
        if len(text) > 5000:
            raise ProviderError(
                f"Texto longo demais para uma narração ({len(text)} caracteres, máx. 5.000). "
                "Divida em partes — nada foi cortado em silêncio.", 400)
        try:
            audio = await asyncio.wait_for(asyncio.to_thread(_synthesize, text), timeout=240)
        except ProviderError:
            raise
        except asyncio.TimeoutError as exc:
            raise ProviderError("Narração local Piper demorou demais e foi interrompida. "
                                "Tente um texto menor.", 504) from exc
        except Exception as exc:
            raise ProviderError(f"Narração local Piper falhou: {exc}", 502) from exc
        if not audio:
            raise ProviderError("Piper não retornou áudio. Tente de novo.", 502)
        return Output(content=audio, content_type="audio/wav")

    async def publish_file(self, key: str, path: Path, content_type: str) -> str:
        raise ProviderError("Narração local não recebe arquivos de referência.", 400)

    def estimate_now(self, key: str, query: dict) -> dict:
        return {"available": True, "total": 0, "max_total": 0}

    async def estimate(self, key: str, query: dict) -> dict:
        return self.estimate_now(key, query)


provider = Piper()

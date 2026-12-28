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

import asyncio
import base64
import os
import re
import shutil
import tempfile
from pathlib import Path

import httpx

from .base import Output, Provider, ProviderError, VideoStatus, parse_duration, parse_int, ref_urls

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

# Presets Cantacor (aditivo): body["preset"] ou body["agnes_preset"].
# Só preenchem o que o pedido não definiu; prompt do usuário nunca é removido.
CANTACOR_CHARACTERS = (
    "Turma do Lume, consistent characters in every scene: Lume, a mint-green "
    "firefly with a glowing yellow belly, orange vest and coral scarf; Paco, a "
    "purple armadillo with a green cap and yellow backpack; Nara, a caramel "
    "sloth with a turquoise scarf and a yellow flower. Bright Brazilian "
    "children's 3D animation, cheerful, clean shapes, no text, no watermark, "
    "no extra fingers, no distorted faces.")
CANTACOR_PRESETS = {
    "cantacor-longo": {"label": "Cantacor longo 16:9", "aspect_ratio": "16:9",
                       "resolution": "720p", "duration_secs": 10, "width": 1280, "height": 720,
                       "prompt_suffix": CANTACOR_CHARACTERS},
    "cantacor-short": {"label": "Cantacor Short 9:16", "aspect_ratio": "9:16",
                       "resolution": "720p", "duration_secs": 8, "width": 720, "height": 1280,
                       "prompt_suffix": CANTACOR_CHARACTERS},
    "cantacor-cena": {"label": "Cantacor cena 16:9", "aspect_ratio": "16:9",
                      "resolution": "720p", "duration_secs": 5, "width": 1280, "height": 720,
                      "prompt_suffix": CANTACOR_CHARACTERS},
}
_PLACEHOLDER = re.compile(r"<(Picture|Audio|Video) (\d+)>")
_post_lock = asyncio.Semaphore(1)   # 1 encode ffmpeg por vez (servidor free pequeno)


def apply_preset(body: dict) -> tuple[dict, dict]:
    """Devolve (body com preset aplicado, preset). Desconhecido = erro claro."""
    name = str(body.get("preset") or body.get("agnes_preset") or "").strip()
    if not name:
        return body, {}
    preset = CANTACOR_PRESETS.get(name)
    if preset is None:
        raise ProviderError(
            f"Preset desconhecido: {name!r}. Disponíveis: {', '.join(sorted(CANTACOR_PRESETS))}.", 400)
    merged = dict(body)
    for field in ("aspect_ratio", "resolution", "duration_secs"):
        if merged.get(field) in (None, "", "auto"):
            merged[field] = preset[field]
    prompt = str(merged.get("prompt") or "").strip()
    if preset["prompt_suffix"] not in prompt:
        merged["prompt"] = (prompt + ". " + preset["prompt_suffix"]).strip(". ")
    return merged, preset


def with_placeholders(prompt: str, *, pictures: int = 0, audios: int = 0, videos: int = 0) -> str:
    """Placeholders <Picture N>/<Audio N>/<Video N> do modo reference da Agnes.

    Valida os que o usuário escreveu (índice fora do enviado = erro, nunca
    mandar referência fantasma) e acrescenta os que faltam, declarados no
    fim do prompt, para a API saber o papel de cada arquivo.
    """
    counts = {"Picture": pictures, "Audio": audios, "Video": videos}
    for kind, raw in _PLACEHOLDER.findall(prompt):
        if not 1 <= int(raw) <= counts[kind]:
            raise ProviderError(
                f"O prompt cita <{kind} {raw}>, mas só {counts[kind]} arquivo(s) "
                f"desse tipo foram enviados.", 400)
    missing = [f"<{kind} {i}>" for kind, total in counts.items()
               for i in range(1, total + 1) if f"<{kind} {i}>" not in prompt]
    if missing:
        roles = {"Picture": "character/style reference", "Audio": "rhythm/audio reference",
                 "Video": "motion reference"}
        notes = "; ".join(f"{m} is the {roles[m[1:].split(' ')[0]]}" for m in missing)
        prompt = prompt.rstrip(". ") + ". References: " + notes + "."
    return prompt


async def postprocess_video(content: bytes, *, width: int = 1280, height: int = 720,
                            fps: int = 30, audio: bytes | None = None,
                            loudnorm: bool = True) -> bytes:
    """Pós ffmpeg local (US$ 0): escala/pad p/ o preset, fps fixo, faststart e,
    se vier áudio, troca a trilha e normaliza o volume (loudnorm -16 LUFS).
    Sem ffmpeg ou com erro: ProviderError claro, nunca devolve o original
    fingindo que pós-processou."""
    if not shutil.which("ffmpeg"):
        raise ProviderError("ffmpeg não está instalado no servidor; pós-processamento indisponível.", 500)
    if not content:
        raise ProviderError("Vídeo vazio para pós-processar.", 400)
    width, height = max(2, width // 2 * 2), max(2, height // 2 * 2)
    vf = (f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
          f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,fps={fps},format=yuv420p")
    with tempfile.TemporaryDirectory(prefix="oh-agnes-post-") as tmp:
        src, dst = Path(tmp) / "in.mp4", Path(tmp) / "out.mp4"
        src.write_bytes(content)
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src)]
        if audio:
            aud = Path(tmp) / "audio.bin"
            aud.write_bytes(audio)
            cmd += ["-i", str(aud), "-map", "0:v:0", "-map", "1:a:0", "-shortest"]
        cmd += ["-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-threads", "1"]
        if audio or loudnorm:
            cmd += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "160k"]
        cmd += ["-movflags", "+faststart", str(dst)]
        async with _post_lock:
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            try:
                _, err = await asyncio.wait_for(proc.communicate(), timeout=300)
            except asyncio.TimeoutError:
                proc.kill()
                raise ProviderError("O pós-processamento ffmpeg demorou demais e foi interrompido.", 500)
        if proc.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
            raise ProviderError(
                "ffmpeg falhou no pós-processamento: " + err.decode("utf-8", "replace")[-300:], 500)
        return dst.read_bytes()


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
                                   "end_image": True,
                                   "ratios": VIDEO_RATIOS, "durations": VIDEO_DURATIONS,
                                   "resolutions": resolutions, "default_resolution": "720p"})
                for slug, label, resolutions in VIDEO_MODELS]

    def options(self) -> dict:
        slugs = [m[0] for m in VIDEO_MODELS]
        return {"caps": {}, "auto_locks_duration": [], "auto_upscale": [], "draft": [],
                "ultrawide": [], "seed": slugs, "no_auto": [], "no_ref_video": [slugs[0]],
                "pinned": False, "prompt_extend": [], "audio": slugs,
                "presets": [{"id": k, "label": v["label"]} for k, v in CANTACOR_PRESETS.items()]}

    def video_caps(self, slug: str) -> dict:
        return {"image": True, "refs": True, "end_image": True, "audio_refs": True,
                "seed": True, "durations": VIDEO_DURATIONS}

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
        body, _preset = apply_preset(body)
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
        body, _preset = apply_preset(body)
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
        if body.get("seed") not in (None, ""):
            payload["seed"] = parse_int(body, "seed", 0, 0, 2**31 - 1)
        start = str(body.get("start_image_url") or "")
        end = str(body.get("end_image_url") or "")
        refs = ref_urls(body, ("image_url",))
        audios = ref_urls(body, ("audio_url",))
        if body.get("audio_url"):
            audios = [str(body["audio_url"])] + [a for a in audios if a != str(body["audio_url"])]
        videos = ref_urls(body, ("video_url",))
        if (start or end) and (audios or videos):
            # Contrato Agnes: keyframe proíbe audios/videos; não descartar em silêncio.
            raise ProviderError(
                "A Agnes não aceita quadro inicial/final junto com referência de "
                "áudio/vídeo. Use só os quadros (keyframe) ou só as referências.", 400)
        if start or end:
            payload["mode"] = "keyframe"          # sem aspect_ratio (400 verificado)
            if start:
                payload["first_frame"] = start
            if end:
                payload["last_frame"] = end
        elif refs or audios or videos:
            flash = slug == VIDEO_MODELS[0][0]
            if videos and flash:
                raise ProviderError(
                    "Agnes Video 2.5 Flash não aceita vídeo de referência; "
                    "use imagem/áudio ou o modelo 2.5 (exige saldo).", 400)
            images, audios, videos = refs[:5 if flash else 8], audios[:3], videos[:1]
            payload["mode"] = "reference"
            payload["aspect_ratio"] = ratio
            payload["prompt"] = with_placeholders(
                prompt, pictures=len(images), audios=len(audios), videos=len(videos))
            if images:
                payload["images"] = images
            if audios:
                payload["audios"] = audios
            if videos:
                payload["videos"] = [{"url": videos[0]}]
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

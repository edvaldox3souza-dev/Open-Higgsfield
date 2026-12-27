"""Guarda SSRF + download com teto para URLs externas (do usuário ou do provedor).

Toda busca de URL que não é um host fixo conhecido passa por aqui: só
http/https para endereço público (DNS conferido a cada redirect), leitura em
streaming com corte no teto — nunca o arquivo inteiro sem limite na RAM.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urljoin, urlparse

import httpx

from providers.base import ProviderError

MAX_MEDIA_BYTES = 128 * 1024 * 1024      # teto de download de mídia gerada
MAX_IMAGE_BYTES = 32 * 1024 * 1024       # teto de imagem de referência


def assert_public_http_url(url: str) -> None:
    """Só http(s) para endereço público: link colado não alcança a rede interna."""
    parsed = urlparse(url or "")
    if parsed.scheme not in ("http", "https"):
        raise ProviderError(f"Endereço recusado: só aceito links http/https (veio {parsed.scheme or 'sem esquema'}).", 400)
    host = parsed.hostname
    if not host:
        raise ProviderError("Endereço recusado: link sem servidor.", 400)
    if parsed.username or parsed.password:
        raise ProviderError("Endereço recusado: link com usuário/senha embutidos.", 400)
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80),
                                   proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise ProviderError(f"Não consegui resolver o servidor do link ({host}).", 400) from exc
    if not infos:
        raise ProviderError(f"Não consegui resolver o servidor do link ({host}).", 400)
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
                or ip.is_multicast or ip.is_unspecified):
            raise ProviderError("Endereço recusado: o link aponta para rede interna/privada.", 400)


async def fetch_capped(url: str, max_bytes: int = MAX_MEDIA_BYTES, timeout: float = 300.0,
                       headers: dict | None = None) -> tuple[bytes, str, str]:
    """GET com guarda SSRF em cada redirect e corte no teto. (bytes, content_type, url_final)"""
    current = url
    async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=15.0),
                                 follow_redirects=False) as client:
        for _hop in range(6):
            await asyncio.to_thread(assert_public_http_url, current)
            async with client.stream("GET", current, headers=headers or {}) as resp:
                if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                    current = urljoin(current, resp.headers["location"])
                    continue
                resp.raise_for_status()
                declared = resp.headers.get("content-length") or ""
                if declared.isdigit() and int(declared) > max_bytes:
                    raise ProviderError(
                        f"Arquivo grande demais para baixar aqui (máx. {max_bytes // 2**20} MB).", 413)
                chunks, total = [], 0
                async for chunk in resp.aiter_bytes(1 << 20):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ProviderError(
                            f"Arquivo grande demais para baixar aqui (máx. {max_bytes // 2**20} MB).", 413)
                    chunks.append(chunk)
                return b"".join(chunks), resp.headers.get("content-type", ""), current
    raise ProviderError("O link redirecionou vezes demais.", 502)

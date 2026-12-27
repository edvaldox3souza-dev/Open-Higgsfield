"""Fila/retry padrão dos provedores (etapa 3 da varredura de 27/12/2026).

Sem Redis/Celery: semáforos por tipo limitam a concorrência no servidor free
(0,1 vCPU/256 MB), uma tabela SQLite registra cada chamada (sem chave, sem
prompt: só provedor/tipo/status/tentativas/erro) e um circuit breaker simples
por provedor evita martelar quem está fora do ar.

Retry classificado, sem duplicar geração paga:
- operação idempotente (status, check_key, estimate, chat): retenta em
  429/408/5xx e erro de rede, com backoff exponencial + jitter;
- geração (imagem/vídeo/áudio que cria e pode cobrar): retenta SÓ em 429
  (pedido recusado, nada foi criado). 5xx/rede numa geração é ambíguo — pode
  ter sido aceito e cobrado — então sobe o erro real sem repetir.
- 400/401/403 (validação/chave/quota) nunca retenta: a causa real aparece.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Awaitable, Callable, Optional, TypeVar

import httpx

from providers import ProviderError

log = logging.getLogger("open-higgsfield")
T = TypeVar("T")

DATA = Path(os.environ.get("DATA_DIR") or Path(__file__).parent / "data").resolve()
DB = DATA / "jobs.db"
STARTED = time.time()

# concorrência por tipo no servidor fraco: vídeo 1, imagem 3, áudio 2, chat 5
LIMITS = {"video": 1, "image": 3, "audio": 2, "chat": 5, "other": 3}
MAX_WAITING = 20                 # fila cheia = 429 honesto, não espera infinita
MAX_ATTEMPTS = 3
BREAKER_FAILURES = 5             # falhas transitórias seguidas abrem o circuito
BREAKER_SECONDS = 60.0

_semaphores: dict[str, asyncio.Semaphore] = {}
_waiting: dict[str, int] = {}
_running: dict[str, int] = {}
_breaker: dict[str, dict] = {}   # provider -> {"failures": int, "open_until": float}
_lock = threading.Lock()
_db_ready = False


def _db() -> sqlite3.Connection:
    global _db_ready
    DATA.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB, timeout=5)
    conn.row_factory = sqlite3.Row
    if not _db_ready:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, provider TEXT NOT NULL, kind TEXT NOT NULL,
                operation TEXT NOT NULL, status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0, error TEXT,
                created_at REAL NOT NULL, updated_at REAL NOT NULL,
                heartbeat REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS jobs_status ON jobs (status, created_at);
        """)
        # job "running" de um processo que morreu não fica preso para sempre
        conn.execute("UPDATE jobs SET status='failed', error='Interrompido: o servidor foi reiniciado.' "
                     "WHERE status IN ('queued','running')")
        conn.commit()
        _db_ready = True
    return conn


def _record(job_id: str, provider: str, kind: str, operation: str, status: str,
            attempts: int = 0, error: Optional[str] = None) -> None:
    """Registro leve em SQLite; nunca guarda chave nem prompt."""
    try:
        with _lock:
            conn = _db()
            try:
                now = time.time()
                conn.execute(
                    "INSERT INTO jobs (id, provider, kind, operation, status, attempts, error,"
                    " created_at, updated_at, heartbeat) VALUES (?,?,?,?,?,?,?,?,?,?)"
                    " ON CONFLICT(id) DO UPDATE SET status=excluded.status, attempts=excluded.attempts,"
                    " error=excluded.error, updated_at=excluded.updated_at, heartbeat=excluded.heartbeat",
                    (job_id, provider, kind, operation, status, attempts,
                     (error or "")[:300] or None, now, now, now))
                conn.commit()
            finally:
                conn.close()
    except sqlite3.Error as exc:  # a fila não pode derrubar a geração por causa do registro
        log.warning("jobs: não registrou %s: %s", job_id, exc)


def _semaphore(kind: str) -> asyncio.Semaphore:
    if kind not in _semaphores:
        _semaphores[kind] = asyncio.Semaphore(LIMITS.get(kind, LIMITS["other"]))
    return _semaphores[kind]


def _breaker_open(provider: str) -> float:
    state = _breaker.get(provider)
    if not state:
        return 0.0
    return max(0.0, state["open_until"] - time.time())


def _breaker_result(provider: str, ok: bool, transient: bool) -> None:
    state = _breaker.setdefault(provider, {"failures": 0, "open_until": 0.0})
    if ok:
        state.update(failures=0, open_until=0.0)
    elif transient:
        state["failures"] += 1
        if state["failures"] >= BREAKER_FAILURES:
            state["open_until"] = time.time() + BREAKER_SECONDS
            state["failures"] = 0
            log.warning("circuit breaker aberto para %s por %.0fs", provider, BREAKER_SECONDS)


def _status_of(exc: BaseException) -> Optional[int]:
    if isinstance(exc, ProviderError):
        return exc.status
    return None


def _retryable(exc: BaseException, generation: bool) -> bool:
    status = _status_of(exc)
    if generation:
        return status == 429          # só pedido recusado: nada criado, nada cobrado
    if status is not None:
        return status in (408, 429) or status >= 500
    return isinstance(exc, (httpx.HTTPError, asyncio.TimeoutError, TimeoutError, ConnectionError, OSError))


def _transient(exc: BaseException) -> bool:
    status = _status_of(exc)
    if status is not None:
        return status in (408, 429) or status >= 500
    return isinstance(exc, (httpx.HTTPError, asyncio.TimeoutError, TimeoutError, ConnectionError, OSError))


async def run(provider: str, kind: str, operation: str,
              factory: Callable[[], Awaitable[T]], *, generation: bool = False) -> T:
    """Executa `factory` na fila do tipo, com retry classificado e circuit breaker.

    `generation=True` para chamadas que criam mídia (podem cobrar): retry só em 429.
    """
    wait = _breaker_open(provider)
    if wait > 0:
        raise ProviderError(
            f"O provedor {provider} está instável agora; tente de novo em {int(wait) + 1}s.", 503)
    if _waiting.get(kind, 0) >= MAX_WAITING:
        raise ProviderError("Fila cheia no momento. Aguarde alguns segundos e tente de novo.", 429)
    job_id = uuid.uuid4().hex
    _record(job_id, provider, kind, operation, "queued")
    _waiting[kind] = _waiting.get(kind, 0) + 1
    acquired = False
    try:
        async with _semaphore(kind):
            acquired = True
            _waiting[kind] -= 1
            _running[kind] = _running.get(kind, 0) + 1
            try:
                attempt = 0
                while True:
                    attempt += 1
                    _record(job_id, provider, kind, operation, "running", attempt)
                    try:
                        result = await factory()
                    except BaseException as exc:  # noqa: BLE001 — classifica e relança
                        if attempt < MAX_ATTEMPTS and _retryable(exc, generation):
                            delay = min(8.0, 0.5 * 2 ** (attempt - 1)) * (0.5 + random.random())
                            log.warning("jobs: %s/%s tentativa %d falhou (%s); retry em %.1fs",
                                        provider, operation, attempt, exc, delay)
                            await asyncio.sleep(delay)
                            continue
                        _breaker_result(provider, ok=False, transient=_transient(exc))
                        _record(job_id, provider, kind, operation, "failed", attempt, str(exc))
                        raise
                    _breaker_result(provider, ok=True, transient=False)
                    _record(job_id, provider, kind, operation, "done", attempt)
                    return result
            finally:
                _running[kind] -= 1
    finally:
        if not acquired:      # cancelado esperando na fila
            _waiting[kind] = max(0, _waiting.get(kind, 0) - 1)
            _record(job_id, provider, kind, operation, "failed", 0, "Cancelado na fila.")


def stats() -> dict:
    """Para /healthz: sem chamar provedor nenhum."""
    counts: dict[str, int] = {}
    try:
        with _lock:
            conn = _db()
            try:
                for row in conn.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status"):
                    counts[row["status"]] = row["n"]
            finally:
                conn.close()
    except sqlite3.Error:
        counts = {}
    return {
        "uptime_s": round(time.time() - STARTED, 1),
        "waiting": {k: v for k, v in _waiting.items() if v},
        "running": {k: v for k, v in _running.items() if v},
        "jobs": counts,
        "circuit_open": [p for p in _breaker if _breaker_open(p) > 0],
    }

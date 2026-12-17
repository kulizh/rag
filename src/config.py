from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from src.errors import ConfigError

_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _text(env: Mapping[str, str], key: str, default: str) -> str:
    value = env.get(key)
    if value is None or not value.strip():
        return default
    return value.strip()


def _int(env: Mapping[str, str], key: str, default: int) -> int:
    raw = _text(env, key, "")
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as error:
        raise ConfigError(f"{key}: expected int, got {raw!r}") from error


def _float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = _text(env, key, "")
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as error:
        raise ConfigError(f"{key}: expected float, got {raw!r}") from error


@dataclass(frozen=True, slots=True)
class Settings:
    # глобальные сеттинги
    qdrant_url: str = "http://127.0.0.1:6333"
    model_name: str = "BAAI/bge-m3"
    sparse_model: str = "Qdrant/bm25"
    vector_size: int = 1024
    max_seq_length: int = 512
    device: str = "cpu"
    torch_threads: int = 0
    batch_size: int = 16
    chunk_chars: int = 1200
    chunk_overlap: int = 150
    request_timeout: float = 30.0
    sleep_between_requests: float = 0.2
    user_agent: str = "Mozilla/5.0 (compatible; site-search-indexer/1.0)"
    max_pages: int = 0
    log_level: str = "INFO"
    projects_dir: Path = Path("projects")
    state_dir: Path = Path("state")
    collection_prefix: str = "site"
    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-flash"
    deepseek_base_url: str = "https://api.deepseek.com"
    doc2query_per_chunk: int = 0
    answer_sentences: int = 2

    # проект-специфик
    project_key: str = ""
    collection: str = ""
    sitemap_url: str = ""
    skip_patterns: tuple[str, ...] = ()
    add_pages: tuple[str, ...] = ()
    url_rewrite_from: str = ""
    url_rewrite_to: str = ""
    state_db: Path = Path("state/_unused.db")

    def __post_init__(self) -> None:
        if not self.model_name:
            raise ConfigError("MODEL_NAME cannot be empty")
        if not _NAME_RE.match(self.collection_prefix):
            raise ConfigError("COLLECTION_PREFIX: [a-zA-Z-_]")
        if self.vector_size <= 0:
            raise ConfigError("VECTOR_SIZE should be >0")
        if self.max_seq_length <= 0:
            raise ConfigError("MAX_SEQ_LENGTH should be >0")
        if self.chunk_chars <= 0:
            raise ConfigError("CHUNK_CHARS should be >0")
        if not 0 <= self.chunk_overlap < self.chunk_chars:
            raise ConfigError("CHUNK_OVERLAP: [0, CHUNK_CHARS)")
        if self.batch_size <= 0:
            raise ConfigError("BATCH_SIZE should be >0")
        if self.request_timeout <= 0:
            raise ConfigError("REQUEST_TIMEOUT should be >0")
        if self.sleep_between_requests < 0:
            raise ConfigError("SLEEP_BETWEEN_REQUESTS should be >=0")
        if self.max_pages < 0:
            raise ConfigError("MAX_PAGES should be >=0")
        if self.doc2query_per_chunk < 0:
            raise ConfigError("DOC2QUERY_PER_CHUNK should be >=0")
        if self.answer_sentences < 0:
            raise ConfigError("ANSWER_SENTENCES should be >=0")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        if env is None:
            load_dotenv()
            env = os.environ

        defaults = cls()
        return cls(
            qdrant_url=_text(env, "QDRANT_URL", defaults.qdrant_url),
            model_name=_text(env, "MODEL_NAME", defaults.model_name),
            sparse_model=_text(env, "SPARSE_MODEL", defaults.sparse_model),
            vector_size=_int(env, "VECTOR_SIZE", defaults.vector_size),
            max_seq_length=_int(env, "MAX_SEQ_LENGTH", defaults.max_seq_length),
            device=_text(env, "DEVICE", defaults.device),
            torch_threads=_int(env, "TORCH_THREADS", defaults.torch_threads),
            batch_size=_int(env, "BATCH_SIZE", defaults.batch_size),
            chunk_chars=_int(env, "CHUNK_CHARS", defaults.chunk_chars),
            chunk_overlap=_int(env, "CHUNK_OVERLAP", defaults.chunk_overlap),
            request_timeout=_float(env, "REQUEST_TIMEOUT", defaults.request_timeout),
            sleep_between_requests=_float(
                env, "SLEEP_BETWEEN_REQUESTS", defaults.sleep_between_requests
            ),
            user_agent=_text(env, "USER_AGENT", defaults.user_agent),
            max_pages=_int(env, "MAX_PAGES", defaults.max_pages),
            log_level=_text(env, "LOG_LEVEL", defaults.log_level),
            projects_dir=Path(_text(env, "PROJECTS_DIR", str(defaults.projects_dir))),
            state_dir=Path(_text(env, "STATE_DIR", str(defaults.state_dir))),
            collection_prefix=_text(env, "COLLECTION_PREFIX", defaults.collection_prefix),
            deepseek_api_key=_text(env, "DEEPSEEK_API_KEY", defaults.deepseek_api_key),
            deepseek_model=_text(env, "DEEPSEEK_MODEL", defaults.deepseek_model),
            deepseek_base_url=_text(env, "DEEPSEEK_BASE_URL", defaults.deepseek_base_url),
            doc2query_per_chunk=_int(
                env, "DOC2QUERY_PER_CHUNK", defaults.doc2query_per_chunk
            ),
            answer_sentences=_int(
                env, "ANSWER_SENTENCES", defaults.answer_sentences
            ),
        )

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import Callable

import requests

from src.config import Settings
from src.doc2query import QuestionGenerator
from src.domain import QUESTION_TYPE, Chunk, FetchedPage, IndexReport, ProblemPage
from src.embeddings import Embedder
from src.errors import FetchError
from src.pages import PageFetcher, build_session, extract_content
from src.sitemap import SitemapReader
from src.sparse import SparseEmbedder, get_sparse_embedder
from src.state import PageState
from src.store import VectorStore
from src.text import chunk_text
from src.urls import is_skipped, redirected_to_index, unique_urls

LOGGER = logging.getLogger(__name__)

MIN_TEXT_CHARS = 200


def sitemap_pages(
    settings: Settings, *, session: requests.Session | None = None
) -> list[str]:
    session = session or build_session(settings.user_agent)
    reader = SitemapReader(
        session,
        timeout=settings.request_timeout,
        rewrite_from=settings.url_rewrite_from,
        rewrite_to=settings.url_rewrite_to,
    )
    return unique_urls(
        settings.add_pages,
        [
            url
            for url in reader.urls(settings.sitemap_url)
            if not is_skipped(url, settings.skip_patterns)
        ],
    )


class Indexer:
    def __init__(
        self,
        *,
        settings: Settings,
        embedder: Embedder,
        store: VectorStore,
        state: PageState,
        session: requests.Session | None = None,
        fetcher: PageFetcher | None = None,
        sitemap: SitemapReader | None = None,
        sparse: SparseEmbedder | None = None,
        questions: QuestionGenerator | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._store = store
        self._state = state
        self._sleep = sleep
        self._sparse = sparse or get_sparse_embedder(settings.sparse_model)
        self._questions = questions or QuestionGenerator(
            settings.deepseek_api_key,
            model=settings.deepseek_model,
            base_url=settings.deepseek_base_url,
            per_chunk=settings.doc2query_per_chunk,
        )
        self._session = session or build_session(settings.user_agent)
        self._fetcher = fetcher or PageFetcher(self._session, timeout=settings.request_timeout)
        self._sitemap = sitemap or SitemapReader(
            self._session,
            timeout=settings.request_timeout,
            rewrite_from=settings.url_rewrite_from,
            rewrite_to=settings.url_rewrite_to,
        )

    def run(self, *, force: bool = False, limit: int = 0) -> IndexReport:
        settings = self._settings
        effective_limit = limit or settings.max_pages

        LOGGER.info("sitemap: %s", settings.sitemap_url)
        LOGGER.info("model: %s, chunk: %d symbols", settings.model_name, settings.chunk_chars)

        all_urls = [
            url
            for url in self._sitemap.urls(settings.sitemap_url)
            if not is_skipped(url, settings.skip_patterns)
        ]
        all_urls = unique_urls(settings.add_pages, all_urls)
        report = IndexReport(pages_total=len(all_urls))
        urls = all_urls[:effective_limit] if effective_limit else all_urls
        if effective_limit:
            LOGGER.info("pages total: %d, indexing first %d", report.pages_total, len(urls))
        else:
            LOGGER.info("pages total: %d", report.pages_total)

        alive: set[str] = set()
        for number, url in enumerate(urls, 1):
            alive.add(url)
            self._process(url, number=number, total=len(urls), force=force, report=report)
        report.processed = len(urls)
        
        if not effective_limit:
            report.removed = self._remove_missing(alive)

        report.points = self._store.count()
        return report

    def _process(
        self,
        url: str,
        *,
        number: int,
        total: int,
        force: bool,
        report: IndexReport,
    ) -> None:
        prefix = f"[{number}/{total}]"
        try:
            try:
                page = self._fetcher.fetch(url)
            except FetchError as error:
                report.failed += 1
                report.problems.append(ProblemPage(url=url, reason=str(error)))
                LOGGER.warning("%s err: %s - %s", prefix, url, error)
                return

            if redirected_to_index(url, page.final_url):
                report.empty += 1
                report.problems.append(ProblemPage(url=url, reason="redirect"))
                LOGGER.info("%s redirect: %s", prefix, url)
                return

            text, title = extract_content(page.html)
            if not text or len(text) < MIN_TEXT_CHARS:
                report.empty += 1
                report.problems.append(ProblemPage(url=url, reason="empty"))
                LOGGER.info("%s empty: %s", prefix, url)
                return

            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if not force and self._state.digest(url) == digest:
                report.unchanged += 1
                self._state.touch(url, page.final_url)
                return

            pieces = self._index_page(page, text=text, title=title, digest=digest)
            report.updated += 1
            report.chunks += pieces
            LOGGER.info("%s ok: %s (chunks: %d)", prefix, url, pieces)
        finally:
            self._sleep(self._settings.sleep_between_requests)

    def _index_page(self, page: FetchedPage, *, text: str, title: str, digest: str) -> int:
        settings = self._settings
        pieces = chunk_text(
            text, max_chars=settings.chunk_chars, overlap=settings.chunk_overlap
        )
        questions = self._questions_for(page.url, digest, pieces)
        page_title = title or page.final_url

        texts = [f"{title}\n{piece}" if title else piece for piece in pieces]
        chunks = [
            Chunk(url=page.final_url, title=page_title, text=piece) for piece in pieces
        ]
        for index, items in enumerate(questions):
            for question in items:
                chunks.append(
                    Chunk(
                        url=page.final_url,
                        title=page_title,
                        text=pieces[index],
                        question=question,
                        kind=QUESTION_TYPE,
                    )
                )
                texts.append(f"{title}\n{question}" if title else question)

        vectors = self._embedder.encode_passages(texts)
        sparse = self._sparse.encode_passages(texts)

        self._store.delete_url(page.url)
        if page.final_url != page.url:
            self._store.delete_url(page.final_url)

        self._store.upsert(chunks, vectors, sparse)
        self._state.save(page.url, page.final_url, digest)
        return len(pieces)

    def _questions_for(
        self, url: str, digest: str, pieces: list[str]
    ) -> list[list[str]]:
        empty = [[] for _ in pieces]
        if not self._questions.enabled:
            return empty

        settings = self._settings
        config = f"{settings.chunk_chars}:{settings.chunk_overlap}"
        cached = self._state.questions(url)
        if cached is not None:
            cached_digest, cached_config, items = cached
            if (
                cached_digest == digest
                and cached_config == config
                and len(items) == len(pieces)
            ):
                return items

        items = self._questions.for_chunks(pieces)
        self._state.save_questions(url, digest, config, items)
        LOGGER.info("questions: %d для %s", sum(len(item) for item in items), url)
        return items

    def _remove_missing(self, alive: set[str]) -> int:
        removed = 0
        for url, final_url in self._state.entries():
            if url in alive:
                continue
            self._store.delete_url(final_url or url)
            self._state.remove(url)
            removed += 1
            LOGGER.info("удалено: %s", url)
        return removed

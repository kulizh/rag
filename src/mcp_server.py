from __future__ import annotations

import argparse
import logging
from collections.abc import Mapping
from typing import Any

from mcp.server.fastmcp import FastMCP

from src.config import Settings
from src.errors import UnknownProject
from src.logging_setup import configure_logging
from src.projects import Registry
from src.runtime import build_backends
from src.search import SearchBackend
from src.text import snippet

LOGGER = logging.getLogger(__name__)

SERVER_NAME = "ai-rag"
MAX_LIMIT = 50
MAX_PER_URL = 20
MAX_CHARS = 4000
MIN_SCORE = 0.40
WEAK_SCORE = 0.55
DEFAULT_CHARS = 800

BASE_INSTRUCTIONS = """\
Смысловой поиск по страницам сайтов компании. Возвращает фрагменты текста со ссылками.

Как пользоваться:

1. Параметр project — ключ сайта, его передаёт вызывающая система. Не угадывай ключ и не
   придумывай его: если ключ неизвестен, скажи об этом.
2. Составной вопрос разбей на отдельные темы и сделай по одному search на каждую
   («есть ли рассрочка и военная ипотека» → два вызова: "рассрочка", "военная ипотека").
   Один запрос — одна тема; длинная фраза с тремя вопросами размывает выдачу.
3. Запрос формулируй как вопрос человека, без операторов, кавычек и БУЛЕВОЙ логики.
4. Отвечай только по полю text из results. Каждое утверждение сопровождай ссылкой url
   из того же результата. Ссылок нет в выдаче — ссылку не придумывай.
5. score — косинусная близость: 0.70+ прямое попадание, 0.55–0.70 по теме,
   ниже 0.55 слабо. Если в ответе есть hint с «результаты слабые» — сначала
   переформулируй запрос, и только потом говори, что не нашлось.
   Если results пуст или hint говорит «подходящих фрагментов нет» — скажи прямо,
   что на сайте этого нет.
6. Поиск не даёт точных цифр (цены, наличие квартир, ставки): не экстраполируй и не
   выдумывай числа, даже если тема найдена.
"""
def tool_search(
    backends: Mapping[str, SearchBackend],
    project: str,
    query: str,
    *,
    limit: int = 5,
    per_url: int = 2,
    chars: int = DEFAULT_CHARS,
    min_score: float = MIN_SCORE,
) -> dict[str, Any]:
    backend = backends.get(project)
    if backend is None:
        raise UnknownProject("Такого проекта нет")
    if not 1 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit должен быть в диапазоне 1..{MAX_LIMIT}")
    if not 0 <= per_url <= MAX_PER_URL:
        raise ValueError(f"per_url должен быть в диапазоне 0..{MAX_PER_URL}")
    if not 0.0 <= min_score <= 1.0:
        raise ValueError("min_score должен быть в диапазоне 0..1")

    hits = backend.search(query, limit=limit, per_url=per_url)
    relevant = [hit for hit in hits if hit.score >= min_score]
    answer_fn = getattr(backend, "answer", None)
    answer = answer_fn(query, relevant) if answer_fn else None

    result: dict[str, Any] = {
        "project": project,
        "query": query,
        "answer": (
            {
                "text": answer.text,
                "title": answer.title,
                "url": answer.url,
                "score": round(answer.score, 4),
            }
            if answer
            else None
        ),
        "results": [
            {
                "score": round(hit.score, 4),
                "title": hit.chunk.title,
                "url": hit.chunk.url,
                "text": snippet(hit.chunk.text, query, chars),
            }
            for hit in relevant
        ],
    }
    if not relevant:
        best = max((hit.score for hit in hits), default=0.0)
        result["hint"] = (
            f"подходящих фрагментов нет (лучший score {best:.3f} ниже порога {min_score}). "
            "Скажи, что на сайте этого нет; не придумывай ответ и не подставляй ссылки."
        )
    elif max(hit.score for hit in relevant) < WEAK_SCORE:
        best = max(hit.score for hit in relevant)
        result["hint"] = (
            f"результаты слабые: лучший score {best:.3f} (< {WEAK_SCORE}). Скорее всего это не "
            "ответ на вопрос. Переформулируй запрос один раз; если лучше не стало — скажи, "
            "что точного ответа на сайте нет."
        )
    return result


def create_server(
    backends: Mapping[str, SearchBackend],
    *,
    name: str = SERVER_NAME,
    host: str = "127.0.0.1",
    port: int = 8010,
) -> FastMCP:
    server = FastMCP(name, instructions=BASE_INSTRUCTIONS, host=host, port=port)

    @server.tool()
    def search(
        project: str,
        query: str,
        limit: int = 5,
        per_url: int = 2,
        chars: int = DEFAULT_CHARS,
        min_score: float = MIN_SCORE,
    ) -> dict[str, Any]:
        """Смысловой поиск по страницам сайта.

        Находит фрагменты текста, близкие по смыслу к вопросу, и возвращает их со
        ссылками. Это не база данных: точных цифр (цены, наличие квартир, ставки)
        здесь нет — для них нужен отдельный источник.

        Составной вопрос вызывай несколько раз: один вызов — одна тема.

        Args:
            project: ключ проекта; его передаёт вызывающая система, не угадывай его.
            query: вопрос на естественном языке, по-русски, одна тема.
            limit: сколько фрагментов вернуть (1..50).
            per_url: не больше фрагментов с одной страницы (0 — без ограничения).
            chars: сколько символов текста фрагмента отдавать.
            min_score: порог отсечения мусора, 0..1 (по умолчанию 0.40).

        Возвращает {"project", "query", "results": [{score, title, url, text}]}.
        score — косинусная близость: 0.70+ прямое попадание, 0.55–0.70 по теме,
        ниже 0.55 слабо. Фрагменты с score ниже min_score не отдаются вовсе.
        В ответе может быть "hint": либо результатов нет совсем, либо они слабые —
        в обоих случаях не выдумывай ответ, а переформулируй или скажи, что не нашлось.
        """
        return tool_search(
            backends,
            project,
            query,
            limit=limit,
            per_url=per_url,
            chars=chars,
            min_score=min_score,
        )

    return server


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mcp_server", description="MCP-сервер смыслового поиска"
    )
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    settings = Settings.from_env()
    # Логи идут в stderr: stdout при stdio-транспорте занят протоколом MCP.
    configure_logging(settings.log_level)

    registry = Registry.load(settings.projects_dir)
    backends = build_backends(settings, registry)
    if not backends:
        LOGGER.warning("нет доступных проектов — инструмент search вернёт ошибку")

    server = create_server(backends, host=args.host, port=args.port)
    LOGGER.info(
        "MCP-сервер %s: проектов %d, транспорт %s",
        SERVER_NAME,
        len(backends),
        args.transport,
    )
    server.run(transport=args.transport)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

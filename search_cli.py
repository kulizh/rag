from __future__ import annotations

import argparse
import json
import sys
import time

from src.answers import Answer
from src.config import Settings
from src.domain import ScoredChunk
from src.embeddings import Embedder
from src.errors import AiRagError, CollectionNotReady
from src.logging_setup import configure_logging
from src.projects import Registry, resolve_one
from src.search import Searcher
from src.store import VectorStore
from src.text import snippet

PROG = "search_cli.py"
MIN_SCORE = 0.40
WEAK_SCORE = 0.55


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=PROG)
    parser.add_argument("words", nargs="*", metavar="QUERY")
    parser.add_argument("-q", "--query", default="", metavar="TEXT")
    parser.add_argument("-p", "--project")
    parser.add_argument("-k", "--limit", type=int, default=5)
    parser.add_argument(
        "-u",
        "--per-url",
        type=int,
        default=2,
    )
    parser.add_argument(
        "-c", "--chars", type=int, default=400
    )
    parser.add_argument("--min-score", type=float, default=MIN_SCORE)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args(argv)


def render_hits(hits: list[ScoredChunk], query: str, chars: int) -> str:
    if not hits:
        return "no hits"
    lines: list[str] = []
    for number, hit in enumerate(hits, 1):
        lines.append("")
        lines.append(f"{number}. {hit.score:.3f}  {hit.chunk.title or '-'}")
        lines.append(f"   {hit.chunk.url or '-'}")
        lines.append(f"   {snippet(hit.chunk.text, query, chars)}")
    return "\n".join(lines)


def render_json(
    project: str,
    query: str,
    hits: list[ScoredChunk],
    took_ms: int,
    chars: int,
    hint: str = "",
    answer: Answer | None = None,
) -> str:
    payload = {
        "project": project,
        "query": query,
        "took_ms": took_ms,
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
            for hit in hits
        ],
    }
    if hint:
        payload["hint"] = hint
    return json.dumps(payload, ensure_ascii=False, indent=2)


def score_hint(hits: list[ScoredChunk], min_score: float) -> str:
    if not hits:
        return (
            f"no answer: score >= {min_score:.2f}. "
        )
    best = max(hit.score for hit in hits)
    if best < WEAK_SCORE:
        return f"answers weak: best score {best:.3f} (< {WEAK_SCORE:.2f})"
    return ""


def run_query(
    searcher: Searcher,
    project: str,
    query: str,
    args: argparse.Namespace,
    total: int,
) -> None:
    started = time.perf_counter()
    hits = searcher.search(query, limit=args.limit, per_url=args.per_url)
    took_ms = int((time.perf_counter() - started) * 1000)
    relevant = [hit for hit in hits if hit.score >= args.min_score]
    hint = score_hint(relevant, args.min_score)
    answer = searcher.answer(query, relevant)

    if args.json:
        print(
            render_json(
                project, query, relevant, took_ms, args.chars, hint=hint, answer=answer
            )
        )
        return

    print(f"project: {project}, query: {query}")
    print(f"({took_ms / 1000:.2f} sec, total: {total})")
    if answer:
        print(f"answer: {answer.text}")
        print(f"source: {answer.url}")
    print(render_hits(relevant, query, args.chars))
    if hint:
        print(f"\n{hint}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging("WARNING")

    try:
        settings = Settings.from_env()
    except AiRagError as error:
        print(f"err: {error}", file=sys.stderr)
        return 2

    try:
        registry = Registry.load(settings.projects_dir)
        spec = resolve_one(registry, args.project)
        project_settings = spec.settings(settings)
    except AiRagError as error:
        print(error, file=sys.stderr)
        return 2

    store = VectorStore.from_settings(project_settings)
    try:
        store.require_collection()
    except CollectionNotReady as error:
        print(error, file=sys.stderr)
        return 1

    total = store.count()
    searcher = Searcher(embedder=Embedder.from_settings(project_settings), store=store)

    query = (args.query or " ".join(args.words)).strip()
    if query:
        try:
            run_query(searcher, spec.key, query, args, total)
        except (AiRagError, ValueError) as error:
            print(f"serach err: {error}", file=sys.stderr)
            return 1
        return 0

    print(f"project: {spec.key} ({spec.title}), total: {total}")
    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        try:
            run_query(searcher, spec.key, line, args, total)
        except Exception as error:
            print(f"err: {error}")


if __name__ == "__main__":
    raise SystemExit(main())

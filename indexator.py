from __future__ import annotations

import argparse
import re
import sys
from dataclasses import replace
from urllib.parse import urlparse

import requests

from src.config import Settings
from src.embeddings import EmbedderPool
from src.errors import AiRagError, LockBusy
from src.indexing import Indexer, sitemap_pages
from src.locks import FileLock
from src.logging_setup import configure_logging
from src.projects import ProjectSpec, Registry
from src.state import PageState
from src.store import VectorStore

PROG = "indexator.py"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog=PROG)
    parser.add_argument(
        "--project",
        action="append",
        default=[],
        metavar="KEY",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--sitemap", default="", metavar="URL")
    parser.add_argument(
        "--limit", type=int, default=0, metavar="N"
    )
    args = parser.parse_args(argv)
    if args.limit < 0:
        parser.error("--limit should be >0")
    if args.sitemap and not args.dry_run:
        parser.error("--sitemap works only with --dry-run; use ./index.sh")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        settings = Settings.from_env()
    except AiRagError as error:
        print(f"err: {error}", file=sys.stderr)
        return 2

    configure_logging(settings.log_level)

    if args.dry_run:
        return _dry_run(args, settings)

    try:
        registry = Registry.load(settings.projects_dir)
        specs = _select_specs(registry, args.project)
    except AiRagError as error:
        print(f"registry err: {error}", file=sys.stderr)
        return 2

    if not specs:
        print("no enabled projects", file=sys.stderr)
        return 2

    pool = EmbedderPool()
    failed = 0
    skipped = 0

    for spec in specs:
        outcome = _run_project(spec, settings, pool, force=args.force, limit=args.limit)
        failed += outcome == "failed"
        skipped += outcome == "skipped"
    return 1 if failed else 0


def _run_project(
    spec: ProjectSpec,
    base: Settings,
    pool: EmbedderPool,
    *,
    force: bool,
    limit: int,
) -> str:
    try:
        settings = spec.settings(base)
    except AiRagError as error:
        print(f"[{spec.key}] err: {error}", file=sys.stderr)
        return "failed"

    lock = FileLock(settings.state_db.with_suffix(".lock"))

    try:
        with lock:
            embedder = pool.get(settings)
            store = VectorStore.from_settings(settings)
            store.ensure_collection()
            with PageState(settings.state_db) as state:
                indexer = Indexer(
                    settings=settings,
                    embedder=embedder,
                    store=store,
                    state=state,
                )
                report = indexer.run(force=force, limit=limit)
    except LockBusy as error:
        print(f"[{spec.key}] skipped: {error}", file=sys.stderr)
        return "skipped"
    except AiRagError as error:
        print(f"[{spec.key}] idx err: {error}", file=sys.stderr)
        return "failed"

    print(report.format())
    return "failed" if report.failed else "ok"


def _select_specs(registry: Registry, keys: list[str]) -> list[ProjectSpec]:
    if keys:
        return [registry.get(key) for key in keys]
    return registry.enabled()


def _sitemap_host(value: str) -> str:
    host = urlparse(value).hostname or ""
    return host[4:] if host.startswith("www.") else host


def _host_keys(host: str) -> set[str]:
    if not host:
        return set()

    def clean(value: str) -> str:
        return re.sub(r"[^a-z0-9_-]+", "-", value).strip("-")

    return {clean(host.split(".")[0]), clean(host)}


def _match_sitemap(registry: Registry, url: str) -> ProjectSpec | None:
    host = _sitemap_host(url)
    keys = _host_keys(host)
    for spec in registry.specs():
        if spec.sitemap == url:
            return spec
        if host and _sitemap_host(spec.sitemap) == host:
            return spec
        if spec.key in keys:
            return spec
    return None


def _dry_run(args: argparse.Namespace, base: Settings) -> int:
    registry: Registry | None = None
    registry_error = ""
    try:
        registry = Registry.load(base.projects_dir)
    except AiRagError as error:
        registry_error = str(error)

    if args.sitemap:
        spec = _match_sitemap(registry, args.sitemap) if registry else None
        if spec is None:
            targets = [("", replace(base, sitemap_url=args.sitemap))]
        else:
            if spec.sitemap != args.sitemap:
                print(
                    f"[{spec.key}] индексация по sitemap из проекта: {spec.sitemap}",
                    file=sys.stderr,
                )
            targets = [(spec.key, spec.settings(base))]
    else:
        if registry is None:
            print(f"registry err: {registry_error}", file=sys.stderr)
            return 2
        try:
            specs = _select_specs(registry, args.project)
        except AiRagError as error:
            print(f"registry err: {error}", file=sys.stderr)
            return 2
        if not specs:
            print("no enabled projects", file=sys.stderr)
            return 2
        targets = [(spec.key, spec.settings(base)) for spec in specs]

    failed = 0
    for key, settings in targets:
        try:
            pages = sitemap_pages(settings)
        except (AiRagError, requests.RequestException) as error:
            print(f"[{key or settings.sitemap_url}] err: {error}", file=sys.stderr)
            failed += 1
            continue
        limit = args.limit or settings.max_pages
        if limit:
            pages = pages[:limit]
        print(f"[{key or '-'}] {settings.sitemap_url} ({len(pages)})")
        for url in pages:
            print(url)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

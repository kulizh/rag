from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model_lock import DEFAULT_LOCK_PATH, ModelLock, diff_files  # noqa: E402

UA = "Mozilla/5.0 (compatible; model-downloader/1.0)"
TIMEOUT = (20, 120)
_CHUNK = 1 << 20


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="update_model.py"
    )
    parser.add_argument(
        "--apply", action="store_true"
    )
    parser.add_argument(
        "--revision",
        metavar="SHA",
    )
    return parser.parse_args(argv)


def api_url(repo: str, revision: str | None) -> str:
    if revision:
        return f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true"
    return f"https://huggingface.co/api/models/{repo}?blobs=true"


def fetch_metadata(session: requests.Session, repo: str, revision: str | None) -> dict:
    response = session.get(api_url(repo, revision), timeout=TIMEOUT)
    if response.status_code == 404:
        raise SystemExit(f"{repo}: revision {revision or 'main'} not found")
    response.raise_for_status()
    return response.json()


def lfs_checksums(metadata: dict) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for sibling in metadata.get("siblings") or []:
        lfs = sibling.get("lfs") or {}
        digest = lfs.get("sha256")
        if digest:
            checksums[str(sibling["rfilename"])] = str(digest).lower()
    return checksums


def download_sha256(
    session: requests.Session, repo: str, revision: str, filename: str
) -> str:
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{filename}"
    digest = hashlib.sha256()
    with session.get(url, stream=True, timeout=TIMEOUT) as response:
        response.raise_for_status()
        for block in response.iter_content(_CHUNK):
            if block:
                digest.update(block)
    return digest.hexdigest()


def collect_checksums(
    session: requests.Session,
    lock: ModelLock,
    revision: str,
    lfs: dict[str, str],
) -> dict[str, str]:
    checksums: dict[str, str] = {}
    for name in lock.files:
        if name in lfs:
            checksums[name] = lfs[name]
            continue
        try:
            checksums[name] = download_sha256(session, lock.repo, revision, name)
        except requests.HTTPError:
            continue
    return checksums


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    lock = ModelLock.load()
    session = requests.Session()
    session.headers["User-Agent"] = UA

    print(f"model: {lock.repo}")
    print(f"existing: {lock.revision}")

    metadata = fetch_metadata(session, lock.repo, args.revision)
    revision = str(metadata.get("sha") or "")
    if not revision:
        print("empty revision (or not sha)", file=sys.stderr)
        return 1
    print(f"need:   {revision}")

    checksums = collect_checksums(session, lock, revision, lfs_checksums(metadata))
    changed, missing = diff_files(lock.files, checksums)

    if missing:
        for name in missing:
            print(f"  {name}")
        print("Update cancelled 1")
        return 1

    if revision == lock.revision and not changed:
        print("\nAlready last revision")
        return 0

    if changed:
        print(f"\nwould change ({len(changed)}):")
        for name in changed:
            print(f"  {name}")
    else:
        print("\nno files changed")

    if not args.apply:
        print("\no changes, use --apply")
        return 0

    new_lock = ModelLock(repo=lock.repo, revision=revision, files=checksums)
    DEFAULT_LOCK_PATH.write_text(new_lock.to_yaml(), encoding="utf-8")
    print(f"\nmodel.lock updated: {lock.revision} → {revision}")
    print("use:")
    print("  tools/parallel_download.py   # or tools/fetch_model.sh")
    print("  tools/verify_model.py")
    print("  indexator.py --force         # if need updated collection")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

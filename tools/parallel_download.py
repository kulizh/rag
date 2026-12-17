"""
С моим инетом не качается, пришлось параллелить
"""

import os
import shutil
import sys
import threading
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model_lock import ModelLock, sha256_file  # noqa: E402

UA = "Mozilla/5.0 (compatible; model-downloader/1.0)"
TIMEOUT = (20, 120)


def resolve(url):
    resp = requests.get(
        url, allow_redirects=False, timeout=TIMEOUT, headers={"User-Agent": UA}
    )
    if resp.status_code in (301, 302, 303, 307, 308):
        return resp.headers["Location"]
    resp.raise_for_status()
    return url


def total_size(url):
    resp = requests.get(
        url, headers={"Range": "bytes=0-0", "User-Agent": UA}, timeout=TIMEOUT
    )
    resp.raise_for_status()
    content_range = resp.headers.get("Content-Range", "")
    if "/" not in content_range:
        raise RuntimeError("empty size")
    return int(content_range.split("/")[-1])


def fetch_stream(url: str, target: str) -> None:
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    tmp = target + ".tmp"
    with requests.get(url, stream=True, timeout=TIMEOUT, headers={"User-Agent": UA}) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as handle:
            for block in resp.iter_content(1 << 16):
                handle.write(block)
    os.replace(tmp, target)


class Downloader:
    def __init__(self, page_url, target, parts, pending):
        self.page_url = page_url
        self.target = target
        self.parts = parts
        self.pending = pending
        self.url = resolve(page_url)
        self.size = total_size(self.url)
        self.parts_dir = target + ".parts"
        self.lock = threading.Lock()
        self.done = threading.Event()

    def refresh_url(self):
        with self.lock:
            self.url = resolve(self.page_url)

    def part_path(self, index):
        return os.path.join(self.parts_dir, f"{index:03d}")

    def fetch_part(self, index, start, end):
        path = self.part_path(index)
        wanted = end - start + 1
        for attempt in range(1, 61):
            have = os.path.getsize(path) if os.path.exists(path) else 0
            if have >= wanted:
                return
            headers = {"Range": f"bytes={start + have}-{end}", "User-Agent": UA}
            try:
                with requests.get(
                    self.url, headers=headers, stream=True, timeout=TIMEOUT
                ) as resp:
                    if resp.status_code == 416:
                        return
                    if resp.status_code in (401, 403):
                        self.refresh_url()
                        raise RuntimeError(f"url not accessible({resp.status_code})")
                    resp.raise_for_status()
                    with open(path, "ab") as handle:
                        for block in resp.iter_content(1 << 20):
                            if block:
                                handle.write(block)
            except Exception:
                time.sleep(min(attempt, 10))

    def report(self):
        previous = 0
        while not self.done.wait(10):
            have = 0
            if os.path.isdir(self.parts_dir):
                for name in os.listdir(self.parts_dir):
                    have += os.path.getsize(os.path.join(self.parts_dir, name))
            speed = (have - previous) / 10 / 1024 / 1024
            previous = have
            percent = 100 * have / self.size
            print(
                f"   {have / 1048576:.0f} / {self.size / 1048576:.0f} МБ "
                f"({percent:.1f}%), {speed:.2f} МБ/с",
                flush=True,
            )

    def run(self):
        if os.path.exists(self.target) and os.path.getsize(self.target) == self.size:
            print("Already downloaded")
            return
        os.makedirs(os.path.dirname(self.target) or ".", exist_ok=True)
        os.makedirs(self.parts_dir, exist_ok=True)

        step = self.size // self.parts + 1
        ranges = [
            (index, index * step, min(self.size - 1, (index + 1) * step - 1))
            for index in range(self.parts)
        ]

        threading.Thread(target=self.report, daemon=True).start()

        queue = list(ranges)
        queue_lock = threading.Lock()

        def worker():
            while True:
                with queue_lock:
                    if not queue:
                        return
                    index, start, end = queue.pop()
                self.fetch_part(index, start, end)

        threads = [
            threading.Thread(target=worker, daemon=True) for _ in range(self.pending)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.done.set()

        with open(self.target, "wb") as output:
            for index, _, _ in ranges:
                with open(self.part_path(index), "rb") as part:
                    shutil.copyfileobj(part, output)

        got = os.path.getsize(self.target)
        if got != self.size:
            raise SystemExit(f"not downliaded: {got} из {self.size}")
        shutil.rmtree(self.parts_dir, ignore_errors=True)
        print(f"готово: {self.target} ({got / 1048576:.0f} МБ)")


def main():
    model_dir = os.getenv("MODEL_NAME", "data/model/bge-m3")

    if len(sys.argv) < 2:
        lock = ModelLock.load()
        os.makedirs(model_dir, exist_ok=True)
        print(f"{lock.repo} @ {lock.revision} -> {model_dir}")
        for name, digest in sorted(lock.files.items()):
            target = os.path.join(model_dir, name)
            if os.path.isfile(target) and sha256_file(Path(target)) == digest:
                print(f"есть: {name}")
                continue
            url = lock.url(name)
            if name == "pytorch_model.bin":
                Downloader(url, target, 12, 12).run()
            else:
                print(f"качаю: {name}")
                fetch_stream(url, target)
        problems = lock.verify(model_dir)
        if problems:
            raise SystemExit("\n".join(problems))
        print(f"готово: {len(lock.files)} файлов = model.lock")
        return

    if len(sys.argv) < 3:
        raise SystemExit(__doc__)

    url, target = sys.argv[1], sys.argv[2]
    parts = int(sys.argv[3]) if len(sys.argv) > 3 else 8

    pending = int(sys.argv[4]) if len(sys.argv) > 4 else parts
    Downloader(url, target, parts, pending).run()

    actual = sha256_file(Path(target))
    checksum = ModelLock.load().expected(os.path.basename(target))
    if checksum and actual != checksum:
        raise SystemExit(f"sha256 != locked : {actual}, ожидался {checksum}")
    print(f"готово: {target}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from huggingface_hub import snapshot_download  # noqa: E402

from src.model_lock import ModelLock  # noqa: E402


def main() -> int:
    lock = ModelLock.load()
    raw = os.getenv("MODEL_ALLOW_PATTERNS", "")
    patterns = [item.strip() for item in raw.split(",") if item.strip()]

    print(f"загружаю {lock.repo} @ {lock.revision}")
    path = snapshot_download(
        lock.repo,
        revision=lock.revision,
        allow_patterns=patterns or None,
    )
    print("готово:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

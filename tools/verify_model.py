from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Settings  # noqa: E402
from src.errors import AiRagError  # noqa: E402
from src.logging_setup import configure_logging  # noqa: E402
from src.model_lock import ModelLock  # noqa: E402


def main() -> int:
    configure_logging()
    try:
        settings = Settings.from_env()
        lock = ModelLock.load()
    except AiRagError as error:
        print(f"err: {error}", file=sys.stderr)
        return 2

    directory = Path(settings.model_name)
    print(f"model: {lock.repo} @ {lock.revision}")
    print(f"dir:  {directory}")

    if not directory.is_dir():
        print("no dir, loading from HuggingFace")
        return 0

    problems = lock.verify(directory)
    if problems:
        print(f"err: ({len(problems)}):")
        for problem in problems:
            print(f"  {problem}")
        return 1

    print(f"ok: {len(lock.files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

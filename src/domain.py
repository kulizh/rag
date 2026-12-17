from __future__ import annotations

from dataclasses import dataclass, field

PAGE_TYPE = "page"
QUESTION_TYPE = "question"


@dataclass(frozen=True, slots=True)
class Chunk:
    url: str
    title: str
    text: str
    question: str = ""
    kind: str = PAGE_TYPE


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class FetchedPage:
    url: str
    final_url: str
    html: str


@dataclass(frozen=True, slots=True)
class ProblemPage:
    url: str
    reason: str


@dataclass(slots=True)
class IndexReport:
    pages_total: int = 0
    processed: int = 0
    updated: int = 0
    chunks: int = 0
    unchanged: int = 0
    empty: int = 0
    failed: int = 0
    removed: int = 0
    points: int = 0
    problems: list[ProblemPage] = field(default_factory=list)

    def format(self) -> str:
        lines = [
            "--- result ---",
            f"pages: {self.processed}",
            f"updated: {self.updated} ({self.chunks} chunks)",
            f"not updated: {self.unchanged}",
            f"empty: {self.empty}, errors: {self.failed}",
            f"idx removed: {self.removed}",
            f"pts: {self.points}",
        ]
        if self.problems:
            lines.append("")
            lines.append("problem pages:")
            lines.extend(f"  {problem.url} — {problem.reason}" for problem in self.problems)
        return "\n".join(lines)

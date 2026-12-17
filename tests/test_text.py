from __future__ import annotations

import pytest

from src.text import chunk_text, clean_query, compact, extract_title, hard_split, snippet


def test_chunk_text_keeps_short_text_whole() -> None:
    chunks = chunk_text("короткий текст", max_chars=100, overlap=10)
    assert chunks == ["короткий текст"]


def test_chunk_text_respects_max_chars() -> None:
    text = "\n".join(["фраза номер один. " * 30, "фраза номер два. " * 30])
    chunks = chunk_text(text, max_chars=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(chunk) <= 300 for chunk in chunks)


def test_chunk_text_adds_overlap_between_chunks() -> None:
    first = "А" * 400
    second = "Б" * 400
    chunks = chunk_text(f"{first}\n{second}", max_chars=600, overlap=100)
    assert len(chunks) == 2
    # хвост первого куска попал в начало второго
    assert chunks[1].startswith("А" * 100)


def test_chunk_text_skips_blank_lines() -> None:
    assert chunk_text("\n\n  \n", max_chars=10, overlap=1) == []


def test_chunk_text_rejects_bad_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_text("текст", max_chars=10, overlap=10)


def test_hard_split_prefers_sentence_end() -> None:
    text = "Первое предложение. Второе предложение. Третье предложение."
    parts = hard_split(text, 40)
    assert parts[0].endswith(".")
    assert "".join(parts).replace(" ", "") == text.replace(" ", "")
    assert all(len(part) <= 40 for part in parts)


def test_compact_collapses_spaces_and_truncates() -> None:
    assert compact("  много   пробелов  ", 100) == "много пробелов"
    truncated = compact("слово " * 20, 10)
    assert truncated.endswith("…")
    assert len(truncated) == 11


def test_clean_query_removes_invisible_chars() -> None:
    assert clean_query("военная\u00a0ипотека\u200b") == "военная ипотека"


def test_extract_title_from_title_tag() -> None:
    html = "<html><head><title> ЖК Первая линия\n </title></head></html>"
    assert extract_title(html) == "ЖК Первая линия"


def test_extract_title_without_title_tag() -> None:
    assert extract_title("<html><body>нет заголовка</body></html>") == ""


def test_snippet_keeps_short_text() -> None:
    assert snippet("короткий текст", "текст", 100) == "короткий текст"


def test_snippet_finds_query_window() -> None:
    text = "раз " * 200 + "рассрочка на пять лет без переплат " + "шум " * 200
    result = snippet(text, "рассрочка", 80)
    assert "рассрочка" in result
    assert result.startswith("…")
    assert result.endswith("…")
    assert len(result) <= 82


def test_snippet_without_terms_truncates_from_start() -> None:
    text = "абв " * 100
    result = snippet(text, "я", 20)
    assert result == compact(text, 20)

from __future__ import annotations

from src.answers import make_answer
from src.domain import Chunk, ScoredChunk
from src.text import query_terms, sentence_score, sentences


def hit(text: str, *, url: str = "https://site.example/page/", score: float = 0.8) -> ScoredChunk:
    return ScoredChunk(chunk=Chunk(url=url, title="Заголовок", text=text), score=score)


def test_make_answer_picks_sentence_with_query_terms() -> None:
    chunks = [
        hit(
            "Мы строим дома. Застройщику «Пример» уже 19 лет. "
            "Покупатели — наши партнеры."
        )
    ]
    answer = make_answer(chunks, "Сколько лет застройщику?")
    assert answer is not None
    assert answer.text == "Застройщику «Пример» уже 19 лет."
    assert answer.url == "https://site.example/page/"
    assert answer.score == 0.8


def test_make_answer_skips_low_score_hits() -> None:
    chunks = [hit("Застройщику «Пример» уже 19 лет.", score=0.2)]
    assert make_answer(chunks, "Сколько лет застройщику?") is None


def test_make_answer_returns_none_without_matching_terms() -> None:
    chunks = [hit("Застройщику «Пример» уже 19 лет.")]
    assert make_answer(chunks, "ипотека") is None
    assert make_answer(chunks, "я") is None
    assert make_answer(chunks, "сколько лет застройщику", max_sentences=0) is None


def test_make_answer_joins_neighbour_sentences() -> None:
    chunks = [
        hit(
            "Застройщику «Пример» уже 19 лет. "
            "Застройщик работает в городе. Прочий текст без совпадений."
        )
    ]
    answer = make_answer(chunks, "застройщик Пример городе лет", max_sentences=2)
    assert answer is not None
    assert answer.text.startswith("Застройщику «Пример» уже 19 лет.")
    assert "Застройщик работает в городе." in answer.text


def test_sentences_and_terms_helpers() -> None:
    text = "Первое предложение. Второе предложение! Третье?"
    assert sentences(text) == ["Первое предложение.", "Второе предложение!", "Третье?"]
    assert sentences("") == []
    terms = query_terms("Сколько лет застройщику?")
    assert terms == {"сколько", "лет", "застройщику"}
    assert sentence_score("Застройщику уже 19 лет.", terms) == 2

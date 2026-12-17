from __future__ import annotations

from src.urls import is_skipped, normalize_url, redirected_to_index, unique_urls

PATTERNS = ("/choose/apartments/*", "/tools/*")


def test_is_skipped_by_pattern() -> None:
    assert is_skipped("https://site.example/choose/apartments/123/", PATTERNS)
    assert not is_skipped("https://site.example/complex/", PATTERNS)


def test_is_skipped_drops_query_params() -> None:
    assert is_skipped("https://site.example/complex/?utm_source=yandex", PATTERNS)


def test_is_skipped_drops_urls_with_spaces() -> None:
    assert is_skipped("https://site.example/плохой адрес", PATTERNS)


def test_is_skipped_without_patterns_keeps_clean_url() -> None:
    assert not is_skipped("https://site.example/complex/", ())


def test_normalize_url_replaces_host() -> None:
    url = "http://old.example/complex/"
    assert normalize_url(url, rewrite_from="old.example", rewrite_to="site.example") == (
        "http://site.example/complex/"
    )


def test_normalize_url_keeps_url_without_rewrite() -> None:
    url = "https://site.example/complex/"
    assert normalize_url(url) == url


def test_redirected_to_index_detects_soft_404() -> None:
    assert redirected_to_index("https://site.example/missing/", "https://site.example/")
    assert not redirected_to_index("https://site.example/", "https://site.example/")


def test_redirected_to_index_ignores_inner_redirect() -> None:
    assert not redirected_to_index(
        "https://site.example/old/", "https://site.example/new/"
    )


def test_unique_urls_puts_extras_first_and_drops_duplicates() -> None:
    extras = ("https://site.example/about/",)
    sitemap = ["https://site.example/about/", "https://site.example/complex/"]
    assert unique_urls(extras, sitemap) == [
        "https://site.example/about/",
        "https://site.example/complex/",
    ]


def test_unique_urls_keeps_order_without_extras() -> None:
    urls = ["https://site.example/a", "https://site.example/b"]
    assert unique_urls((), urls) == urls

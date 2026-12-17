from __future__ import annotations


class AiRagError(Exception):
    """Application error"""


class ConfigError(AiRagError, ValueError):
    """Config error."""


class UnknownProject(AiRagError):
    """Project not found in registry."""


class LockBusy(AiRagError):
    """Indexing is in progress."""


class SitemapError(AiRagError):
    """Sitemap is not readable."""


class FetchError(AiRagError):
    """Page is unavailable."""


class CollectionNotReady(AiRagError):
    """Index not built."""

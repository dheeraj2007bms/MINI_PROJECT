"""Grounded remedy lookup (isolated, non-generative).

Maps a *verified* coffee-leaf disease diagnosis key to static, citation-backed management guidance
from ``knowledge_base.json``. No LLM / text generation, no inference from SPAD or from the
unverified coffee 0/1 ``health_label_raw`` column. Anything that is not a recognised verified
disease key returns ``remedy_available: False`` and ``remedy: None``.

Not wired into the Phase 5 pipeline or Streamlit app. Importing this package loads only the
standard library (no torch / transformers, no split or test files).
"""

_EXPORTS = ("STATUS_HEALTHY", "STATUS_LOW_CONFIDENCE", "STATUS_MATCHED", "STATUS_NO_DIAGNOSIS",
            "STATUS_UNSUPPORTED", "SUPPORTED_DISEASES", "get_remedy", "load_knowledge_base", "normalize_diagnosis")
__all__ = list(_EXPORTS)


def __getattr__(name):  # lazy re-export (keeps `python -m leaf_health.remedies.lookup` warning-free)
    if name in _EXPORTS:
        from leaf_health.remedies import lookup
        return getattr(lookup, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

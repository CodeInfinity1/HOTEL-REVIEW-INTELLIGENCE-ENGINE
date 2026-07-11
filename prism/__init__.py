"""PRISM — Personalized Review Intelligence with Statistical Meaning.

Phase P1 exposes the data foundation (``prism.data_io``) and the forensic
oracle (``prism.forensics``). Shared constants live in ``prism.config`` and
logging in ``prism.logging_utils``. Downstream phases (evidence, credibility,
beliefs, decision, narrative) build strictly on top of these; nothing here
imports from a later layer.
"""
from __future__ import annotations

__version__ = "0.1.0"
__all__ = ["config", "logging_utils", "data_io", "forensics", "__version__"]

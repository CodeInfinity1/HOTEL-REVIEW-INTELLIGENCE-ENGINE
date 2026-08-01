"""Shared pytest fixtures for the PRISM Phase P1 test suite.

Ensures the package is importable without installation and provides:
  * ``oracle``           — the loaded canonical oracle (session scope),
  * ``sample_raw_reviews`` — a small, hand-built, internally consistent corpus,
  * ``real_reviews_df``   — the full normalized corpus if the raw file is
                            present, else the dependent tests skip.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Make the source checkout importable when running from a bare `pytest`.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Force the optional LLM reasoning layer (prism.reasoning / Phase P6) off for
# the entire test session, unconditionally -- BEFORE prism.config is first
# imported (its module-level HF_MODEL/HF_TOKEN constants are bound once, at
# import time, from os.environ; prism.config's own load_dotenv() call would
# otherwise re-populate them from a developer's prism/.env). Without this, a
# real HF_MODEL/HF_TOKEN left in the environment or a .env file makes
# prism.decision.build_decisions's default reasoner auto-detection issue
# real network calls during collection/tests that don't explicitly pass
# reasoner=None -- silently violating "no network access during tests" and,
# empirically, turning a ~2s build into a 10+ minute hang (each failed call
# waits out config.HF_TIMEOUT_SECONDS). Tests that specifically exercise the
# reasoning layer inject a hand-written mock Reasoner directly and never
# depend on this environment state either way.
os.environ["HF_MODEL"] = ""
os.environ["HF_TOKEN"] = ""

from prism import config, data_io, forensics  # noqa: E402


@pytest.fixture(scope="session")
def oracle() -> forensics.Oracle:
    return forensics.load_oracle()


@pytest.fixture
def sample_raw_reviews() -> list[dict]:
    """Four internally consistent reviews spanning positive/negative/zero sums.

    Every sentence is a verbatim template so the corpus is fully covered.
    Ratings match the aspect-polarity sign, so there are no contradictions.
    """
    return [
        {
            "review_id": "T001",
            "hotel_id": "H999",
            "hotel_name": "Test Grand, Lisbon",
            "hotel_category": "5-star",
            "rating": 5,
            "review_date": "2024-06-15",
            "review_text": (
                "Booked this for a short trip. "
                "Spotlessly clean room and an immaculate bathroom. "
                "Staff went above and beyond — genuinely warm, attentive service throughout. "
                "Would book again without hesitation."
            ),
            "verified": True,
            "traveler_type": "couple",
        },
        {
            "review_id": "T002",
            "hotel_id": "H999",
            "hotel_name": "Test Grand, Lisbon",
            "hotel_category": "5-star",
            "rating": 2,
            "review_date": "2024-07-20",
            "review_text": (
                "We had high hopes for this stay. "
                "WiFi kept dropping during calls, which was frustrating for work. "
                "Front desk was rude and unhelpful whenever we asked for anything. "
                "Not sure I'd come back."
            ),
            "verified": True,
            "traveler_type": None,
        },
        {
            "review_id": "T003",
            "hotel_id": "H999",
            "hotel_name": "Test Grand, Lisbon",
            "hotel_category": "5-star",
            "rating": 3,
            "review_date": "2024-08-05",
            "review_text": (
                "Spotlessly clean room and an immaculate bathroom. "
                "Constant street noise made it hard to sleep."
            ),
            "verified": False,
            "traveler_type": "business",
        },
        {
            "review_id": "T004",
            "hotel_id": "H999",
            "hotel_name": "Test Grand, Lisbon",
            "hotel_category": "5-star",
            "rating": 5,
            "review_date": "2025-01-11",
            "review_text": (
                "Pure luxury from check-in to checkout — utterly indulgent. "
                "The beach was a 20-minute drive away, not 'on the beach' as advertised."
            ),
            "verified": True,
            "traveler_type": "leisure",
        },
    ]


@pytest.fixture(scope="session")
def real_reviews_df():
    """Full normalized corpus, or skip if the raw file is not present."""
    if not config.RAW_REVIEWS_PATH.exists():
        pytest.skip(f"Raw reviews not present at {config.RAW_REVIEWS_PATH}")
    raw = data_io.load_raw_reviews()
    return data_io.normalize_reviews(raw)

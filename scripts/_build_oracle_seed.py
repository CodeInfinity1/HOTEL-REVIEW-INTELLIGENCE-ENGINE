#!/usr/bin/env python3
"""Author the canonical forensic oracle (``prism/resources/oracle_map.csv``).

Provenance / one-time authoring tool. The 87 template sentences were
enumerated from the corpus by frequency, then each was hand-verified for role
(opener / closer / aspect), aspect label (one of the 15), polarity, and the
optional ``claim_gap`` subtype. Those verified labels are encoded below and
written to CSV. Runtime code (``prism.forensics.load_oracle``) reads only the
CSV; this script is how the CSV is (re)generated and reviewed.

Empirically validated against all 50,000 reviews: these 87 sentences cover
100% of the corpus with zero unmatched sentences, and the sign of the
aspect-polarity sum perfectly partitions ratings {1,2} / {3} / {4,5}.

Run:  python scripts/_build_oracle_seed.py [--out PATH]
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prism import config  # noqa: E402
from prism.logging_utils import configure_logging, get_logger  # noqa: E402

logger = get_logger("prism.oracle_seed")

# Context-setting openers. Polarity 0; never contribute to the rating sum.
OPENERS: tuple[str, ...] = (
    "Second time staying at this property.",
    "Stayed here for a few nights.",
    "Stopped here on a longer trip.",
    "We had high hopes for this stay.",
    "Booked this for a short trip.",
    "Chose this hotel based on the reviews.",
)

# Closing sentiment. Polarity is descriptive only: verified against the data,
# closer sentiment does NOT affect the star rating (identical rating
# distributions across closer polarities at aspect-sum 0). Never summed.
CLOSERS: tuple[tuple[str, int], ...] = (
    ("Would book again without hesitation.", config.POLARITY_POSITIVE),
    ("Overall a solid choice.", config.POLARITY_POSITIVE),
    ("Would consider returning.", config.POLARITY_POSITIVE),
    ("Decent for one night, not for longer.", config.POLARITY_NEGATIVE),
    ("Mixed feelings overall but mostly positive.", config.POLARITY_NEUTRAL),
    ("Not sure I'd come back.", config.POLARITY_NEGATIVE),
)

# Aspect sentences: (sentence, aspect, polarity, subtype). These drive rating.
_P = config.POLARITY_POSITIVE
_N = config.POLARITY_NEGATIVE
_CLAIM = config.SUBTYPE_CLAIM_GAP

ASPECT_SENTENCES: tuple[tuple[str, str, int, str], ...] = (
    # luxury
    ("The level of refinement and personal service was world-class.", "luxury", _P, ""),
    ("Impeccable five-star service, every tiny detail considered.", "luxury", _P, ""),
    ("Pure luxury from check-in to checkout — utterly indulgent.", "luxury", _P, ""),
    ("Called itself five-star but the service felt distinctly mid-range.", "luxury", _N, _CLAIM),
    ("Didn't live up to its luxury billing at all.", "luxury", _N, _CLAIM),
    # spa
    ("The spa was a highlight — incredible massages and a serene relaxation pool.", "spa", _P, ""),
    ("Wonderful wellness facilities; the sauna and treatments left us completely refreshed.", "spa", _P, ""),
    ("A proper retreat: yoga in the morning and an excellent spa in the afternoon.", "spa", _P, ""),
    ("Wellness facilities were tired and the pool was often closed.", "spa", _N, ""),
    ("The spa was small and underwhelming for a property of this class.", "spa", _N, ""),
    # wifi_work
    ("The business center and conference facilities were excellent, ideal for work trips.", "wifi_work", _P, ""),
    ("Great setup for business travel: fast reliable internet and a proper desk.", "wifi_work", _P, ""),
    ("Meeting rooms were well-equipped and the WiFi was rock solid for video calls.", "wifi_work", _P, ""),
    ("No proper workspace and the internet was far too slow for business.", "wifi_work", _N, ""),
    ("WiFi kept dropping during calls, which was frustrating for work.", "wifi_work", _N, ""),
    # culture
    ("Loved that it sat in a genuine local neighborhood, not a tourist bubble.", "culture", _P, ""),
    ("Great base for experiencing the real culture — artisans and street food all around.", "culture", _P, ""),
    ("Steps away from authentic local markets and family-run eateries.", "culture", _P, ""),
    ("Felt like a generic tourist zone with no local character at all.", "culture", _N, ""),
    ("Very touristy strip; hard to find anything authentic or local nearby.", "culture", _N, ""),
    # service_staff
    ("Front desk was friendly and incredibly helpful with every request.", "service_staff", _P, ""),
    ("The team remembered our names and anticipated everything we needed.", "service_staff", _P, ""),
    ("Staff went above and beyond — genuinely warm, attentive service throughout.", "service_staff", _P, ""),
    ("Service was indifferent and slow throughout the stay.", "service_staff", _N, ""),
    ("Front desk was rude and unhelpful whenever we asked for anything.", "service_staff", _N, ""),
    # value
    ("Excellent value for the price — far better than I expected for the rate.", "value", _P, ""),
    ("Affordable and comfortable, a smart choice for a tighter budget.", "value", _P, ""),
    ("Great bang for your buck; you really get a lot for what you pay.", "value", _P, ""),
    ("Overpriced for what you actually get.", "value", _N, ""),
    ("Far too expensive for such an average, no-frills experience.", "value", _N, ""),
    # cleanliness
    ("Spotlessly clean room and an immaculate bathroom.", "cleanliness", _P, ""),
    ("Everything was sparkling clean, clearly very well maintained.", "cleanliness", _P, ""),
    ("Housekeeping was impeccable; the room was fresh every single day.", "cleanliness", _P, ""),
    ("Room wasn't clean on arrival — found hair in the bathroom.", "cleanliness", _N, ""),
    ("Housekeeping was inconsistent and the carpets looked grubby.", "cleanliness", _N, ""),
    # accessibility
    ("Fully step-free with a spacious, well-designed accessible room.", "accessibility", _P, ""),
    ("Getting around was easy with my wheelchair; ramps and lifts everywhere.", "accessibility", _P, ""),
    ("Excellent accessibility — wide doorways, roll-in shower, and helpful staff.", "accessibility", _P, ""),
    ("Not accessible — no ramps and the lift didn't reach all floors.", "accessibility", _N, ""),
    ("Step-heavy layout made it very difficult with reduced mobility.", "accessibility", _N, ""),
    # beach
    ("Just steps from a beautiful stretch of beach with loungers ready.", "beach", _P, ""),
    ("Direct beach access made the whole stay feel like a proper getaway.", "beach", _P, ""),
    ("Woke up to the sea every morning — the beachfront setting was perfect.", "beach", _P, ""),
    ("The beach was a 20-minute drive away, not 'on the beach' as advertised.", "beach", _N, _CLAIM),
    ("No real beach access — just a rocky shore you couldn't use.", "beach", _N, ""),
    # location
    ("You can't beat the location — everything was a short stroll away.", "location", _P, ""),
    ("Right in the heart of the city, so easy to get everywhere on foot.", "location", _P, ""),
    ("Perfect central location, walking distance to all the main sights.", "location", _P, ""),
    ("The location was far from everything and required long, expensive taxi rides.", "location", _N, ""),
    ("Felt quite isolated — nothing within walking distance.", "location", _N, ""),
    # nightlife
    ("Great bars and clubs right around the corner, perfect for a night out.", "nightlife", _P, ""),
    ("Buzzing area after dark with plenty of lively spots within walking distance.", "nightlife", _P, ""),
    ("The rooftop bar was packed and fun, and the nightlife nearby was excellent.", "nightlife", _P, ""),
    ("Don't come here for nightlife — everything shuts early and it's sleepy.", "nightlife", _N, ""),
    ("Dead quiet at night with nothing to do in the area.", "nightlife", _N, ""),
    # food
    ("On-site restaurant was a highlight — beautifully prepared local dishes.", "food", _P, ""),
    ("The breakfast spread was extensive and genuinely delicious.", "food", _P, ""),
    ("Outstanding dining; we never felt the need to eat elsewhere.", "food", _P, ""),
    ("The restaurant was disappointing and the menu was very limited.", "food", _N, ""),
    ("Breakfast was overpriced at $45 and surprisingly basic.", "food", _N, ""),
    # quiet
    ("Soundproofing was superb, not a peep from the street.", "quiet", _P, ""),
    ("Slept beautifully — very quiet despite being central.", "quiet", _P, ""),
    ("Room was wonderfully peaceful and the blackout curtains were perfect.", "quiet", _P, ""),
    ("Room was noisy due to nearby construction and thin walls.", "quiet", _N, ""),
    ("Constant street noise made it hard to sleep.", "quiet", _N, ""),
    # family
    ("Plenty for children to do and the family suite had loads of space.", "family", _P, ""),
    ("The kids loved the pool and the staff were wonderful with our toddler.", "family", _P, ""),
    ("Fantastic for families — connecting rooms, a kids' club, and high chairs at breakfast.", "family", _P, ""),
    ("Cramped rooms and nothing for the little ones to do.", "family", _N, ""),
    ("Not great for kids — no facilities and the staff seemed annoyed by children.", "family", _N, ""),
    # safety
    ("Quiet, safe neighborhood — I never once felt uncomfortable coming back late.", "safety", _P, ""),
    ("As a solo traveler I felt very secure here, both in the hotel and the surrounding streets.", "safety", _P, ""),
    ("Felt completely safe walking back alone at night; the area is well-lit and security was attentive.", "safety", _P, ""),
    ("The neighborhood felt sketchy after dark and I didn't feel safe coming back alone.", "safety", _N, ""),
    ("Poorly lit surroundings made me uneasy walking back at night.", "safety", _N, ""),
)

CSV_HEADER = ("sentence_text", "role", "aspect", "polarity", "subtype", "notes")


def build_rows() -> list[tuple[str, str, str, int, str, str]]:
    """Assemble the full oracle as CSV-ready rows."""
    rows: list[tuple[str, str, str, int, str, str]] = []
    for text in OPENERS:
        rows.append((text, config.ROLE_OPENER, "", config.POLARITY_NEUTRAL, "",
                     "context opener; not counted in rating sum"))
    for text, polarity in CLOSERS:
        rows.append((text, config.ROLE_CLOSER, "", polarity, "",
                     "closing sentiment; descriptive only, not counted in rating sum"))
    for text, aspect, polarity, subtype in ASPECT_SENTENCES:
        note = "marketing-claim-vs-reality" if subtype == _CLAIM else ""
        rows.append((text, config.ROLE_ASPECT, aspect, polarity, subtype, note))
    return rows


def validate_rows(rows: list[tuple[str, str, str, int, str, str]]) -> None:
    """Self-check the authored oracle before writing it."""
    texts = [r[0] for r in rows]
    if len(texts) != len(set(texts)):
        raise ValueError("Duplicate sentence(s) in the authored oracle.")
    aspects_used = {r[2] for r in rows if r[1] == config.ROLE_ASPECT}
    if aspects_used != set(config.ASPECTS):
        missing = set(config.ASPECTS) - aspects_used
        extra = aspects_used - set(config.ASPECTS)
        raise ValueError(f"Aspect coverage mismatch. missing={missing} extra={extra}")
    if len(rows) != config.EXPECTED_ORACLE_ROWS:
        raise ValueError(
            f"Authored {len(rows)} rows, expected {config.EXPECTED_ORACLE_ROWS}."
        )
    logger.info(
        "Oracle self-check passed: %d rows, %d aspects, %d openers, %d closers.",
        len(rows), len(aspects_used), len(OPENERS), len(CLOSERS),
    )


def write_csv(rows: list[tuple[str, str, str, int, str, str]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)
    logger.info("Wrote oracle map (%d rows) to %s", len(rows), out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Author the canonical forensic oracle CSV.")
    parser.add_argument("--out", type=Path, default=config.ORACLE_MAP_PATH)
    parser.add_argument("--log-level", default=config.DEFAULT_LOG_LEVEL)
    args = parser.parse_args(argv)

    configure_logging(args.log_level)
    rows = build_rows()
    validate_rows(rows)
    write_csv(rows, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

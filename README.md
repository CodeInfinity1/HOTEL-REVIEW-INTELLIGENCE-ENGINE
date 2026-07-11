# PRISM — Hotel Review Intelligence Engine

**P**ersonalized **R**eview **I**ntelligence with **S**tatistical **M**eaning.

PRISM replaces the misleading single hotel star rating with a live,
personalized, credibility-weighted belief — telling each traveler which hotel,
*when*, *why*, with *how much confidence*, and on *what evidence*. See
`WINNING_STRATEGY.md` for the product vision and `EXECUTION_PLAN.md` for the
full engineering roadmap.

This repository currently implements **Phase P1 — Data Foundation & Forensic
Oracle**. Later phases (evidence store, credibility, belief engine, decision
engine, narrative, UI) build strictly on top of this layer.

## What Phase P1 delivers

1. A typed, validated, normalized review table (`reviews.parquet`).
2. The **forensic oracle** — a hand-verified map of the 87 template sentences
   that compose the corpus to `(role, aspect, polarity, subtype)` across 15
   aspects.
3. A **forensic audit** proving the oracle covers 100% of the corpus and that
   the star rating is a deterministic function of aspect-sentence polarity —
   the internal evaluation oracle the Phase P3 classifier will be scored
   against.

## Requirements

- Python 3.10–3.12 (developed and verified on 3.12).
- Dependencies in `requirements.txt`: pandas, numpy, pyarrow, pytest.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# or, for an editable install exposing the `prism` package:
pip install -e ".[dev]"
```

## Data

Place the toolkit files in `data/raw/` (already done in this checkout):

```
data/raw/hotel_reviews.json     (~50,000 reviews)
data/raw/user_profiles.json     (50 profiles)
```

## Running the pipeline

```bash
# Stage 01 — ingest & normalize -> data/processed/reviews.parquet
python scripts/01_ingest.py

# Stage 02 — validate oracle coverage & audit rating consistency
python scripts/02_forensics.py --emit-inventory

# (Re)author the canonical oracle CSV from the verified labels
python scripts/_build_oracle_seed.py
```

Outputs:

| artifact | path |
|----------|------|
| normalized reviews | `data/processed/reviews.parquet` |
| profiles passthrough | `data/processed/profiles_raw.json` |
| oracle map | `prism/resources/oracle_map.csv` |
| forensic audit | `evaluation/reports/forensics_audit.md` / `.json` |
| sentence inventory | `data/processed/sentence_inventory.csv` |

## Tests

```bash
pytest
```

40 tests covering config invariants, data normalization/validation, parquet
round-trips, sentence splitting, oracle loading, review decomposition, coverage
validation, and the rating-consistency audit — including integration checks
that assert 100% coverage and zero contradictions on the full corpus.

## Verified results (this dataset)

- 50,000 reviews · 120 hotels · 20 cities · dates 2024-01-01 → 2025-12-31.
- `traveler_type` missing for ~60% of reviews (preserved, not imputed).
- Oracle: 87 sentences = 6 openers + 6 closers + 75 aspect sentences (15
  aspects, 3 `claim_gap`).
- Coverage: **100%** (136,451/136,451 sentences, 0 unmatched).
- Rating consistency: **0 contradictions**; mean rating rises across polarity
  buckets (negative 1.88 → zero 3.31 → positive 4.37).

## Repository layout

```
prism/            library: config, logging, data_io (M1), forensics (M2)
prism/resources/  oracle_map.csv (hand-verified, committed)
scripts/          numbered CLI stages + oracle authoring tool
tests/            pytest unit + integration suite
data/raw/         input JSON (immutable)
data/processed/   generated artifacts (regenerable)
evaluation/       audit reports
docs/             interface schemas (docs/interfaces.md)
```

## Assumptions (Phase P1)

- The corpus is template-composed; the 87-sentence oracle is exhaustive for
  this dataset (empirically verified at 100% coverage). Out-of-template
  sentences are handled gracefully (role `unknown`) rather than crashing, so
  the pipeline is robust to future data.
- The star rating is generated from aspect-sentence polarity; opener/closer
  sentiment is descriptive and does not affect the rating (verified).
- `hotel_id` maps to exactly one `hotel_category` and one city.

## Limitations (Phase P1)

- Extraction here is exact-match against the oracle. The *general* embedding
  classifier — and the accuracy metric comparing it to this oracle — is Phase
  P3, not P1.
- No aspect scoring, temporal analysis, credibility weighting, personalization,
  or UI yet: those are later phases per `EXECUTION_PLAN.md`.

## Future work

Phase P2 (evidence store) is the immediate next step; its output schema is
already specified in `docs/interfaces.md`.

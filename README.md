# PRISM — Hotel Review Intelligence Engine

**P**ersonalized **R**eview **I**ntelligence with **S**tatistical **M**eaning.

## 1. Project Overview

PRISM turns 50,000 raw hotel reviews and 50 traveler profiles into a
personalized, evidence-backed hotel recommendation system. Instead of a
single star rating, every hotel gets a per-aspect, time-aware, credibility-weighted
belief; every traveler gets a top-5 list scored against their own priorities,
with a plain-English, citation-verified explanation for each pick.

## 2. Problem Statement

A star rating hides three things travelers actually need: **which aspect**
drove it (cleanliness? location? noise?), **whether it's still true**
(hotels change over time — renovations, management turnover, seasonal
staffing), and **whether the reviewer can be trusted** (verified stay vs.
not). A single number also can't be personalized — a nightlife seeker and a
rest seeker want opposite things from the same hotel.

## 3. Solution Overview

PRISM is a pipeline of nine idempotent, independently re-runnable batch
stages, each reading/writing typed artifacts (Parquet/JSON) so any stage can
be swapped or rebuilt without touching the others:

1. **Forensic oracle + ingestion** — normalizes the raw corpus and
   hand-verifies the template sentences that compose every review.
2. **Evidence store** — decomposes every review into aspect-level
   (aspect, polarity, subtype) evidence rows, ~91k rows.
3. **General classifier** — a sentence-transformer + nearest-centroid model
   that reproduces the oracle's labels and generalizes to unseen phrasing,
   as an optional drop-in replacement for the hand-verified oracle.
4. **Credibility layer** — down-weights unverified reviews at hotels where
   verified vs. unverified ratings diverge significantly.
5. **Belief engine** — a time-decayed Beta posterior per hotel × aspect,
   with changepoint, trend, seasonality, and short-horizon forecasting.
6. **Profile parser + decision engine** — deterministic keyword parsing of
   traveler profiles into weighted preferences and hard constraints, then a
   transparent utility-based ranking into a schema-exact top 5.
7. **Narrative layer** — one evidence-cited, hallucination-checked sentence
   per relevant aspect for each recommended hotel; an optional LLM only
   rewords an already-decided claim and falls back to a deterministic
   template on any failure.
8. **Streamlit UI** — a presentation-only layer over the artifacts above; it
   computes nothing itself.

Every statistic and threshold in the pipeline (significance levels, minimum
sample sizes, effect-size gates) was derived by reproducing it against this
corpus, not assumed from a plan. Full schemas and derivations: `docs/interfaces.md`.

## 4. Repository Structure

```
prism/              core engine: config, data_io, forensics, evidence,
                     classifier, credibility, beliefs, profiles, decision,
                     reasoning, narrative
prism/resources/     oracle_map.csv, novel_benchmark.json
scripts/             numbered CLI pipeline stages (01_ingest.py … 09_narratives.py)
components/          Streamlit render helpers (data.py is the sole file reader)
pages/               Streamlit pages (native multipage navigation)
app.py               Streamlit entry point (redirects to Home)
tests/               pytest suite (one file per module)
data/raw/            input JSON (immutable)
data/processed/      generated Parquet/JSON artifacts (regenerable)
data/cache/          embedding cache + trained classifier (committed for offline demo)
outputs/             recommendations.json + evidence_appendix.json (the deliverable)
evaluation/reports/  forensics audit + classifier evaluation reports
docs/                interfaces.md (schema reference), screenshots/
assets/              pipeline diagram
archive/             superseded planning docs, kept for historical reference
```

## 5. Installation

Requires Python 3.10–3.12.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Optional extras:

```bash
pip install -e ".[dev,classifier]"   # sentence-transformer classifier (scripts/04_train_eval.py)
pip install -r requirements-ui.txt   # Streamlit UI
```

`requirements-lock.txt` is an exact-pinned snapshot for full reproducibility.

## 6. Setup

Raw inputs are already checked into `data/raw/`:

```
data/raw/hotel_reviews.json     (~50,000 reviews)
data/raw/user_profiles.json     (50 profiles)
```

The optional LLM narrative elaborator reads `HF_MODEL` / `HF_TOKEN` /
`HF_PROVIDER` from the environment (or a local `prism/.env`, gitignored).
Leaving `HF_MODEL` unset is the default and fully supported — see
Assumptions below.

## 7. Running the Complete Pipeline

```bash
python scripts/01_ingest.py                # reviews.parquet
python scripts/02_forensics.py --emit-inventory
python scripts/03_extract.py --backend oracle   # evidence.parquet
python scripts/04_train_eval.py             # optional: classifier + eval reports
python scripts/05_credibility.py            # trust_flags.parquet, cred_weight
python scripts/06_beliefs.py                # beliefs/events/seasonality.parquet
python scripts/07_parse_profiles.py         # profiles_parsed.json
python scripts/08_recommend.py              # outputs/recommendations.json + evidence_appendix.json
python scripts/09_narratives.py             # data/cache/narratives.json
```

Every stage is idempotent — re-running it reproduces the same output from
the same inputs.

## 8. Running the Streamlit UI

```bash
pip install -r requirements-ui.txt
streamlit run app.py
```

The UI only reads artifacts the pipeline already produced; it degrades to a
friendly message (naming the script to run) for any missing artifact
instead of crashing.

| page | reads |
|---|---|
| Home | overview + repo/test statistics |
| Hotel Explorer | reviews, evidence, beliefs, events, seasonality, trust flags, narratives |
| Profile Recommendations | parsed profiles, recommendations, evidence appendix, narratives |
| Narrative Cards | narratives, evidence appendix |
| Executive Dashboard | corpus-wide aggregates across all of the above |

### Screenshots

![Home](docs/screenshots/01_home.png)
![Hotel Explorer](docs/screenshots/02_hotel_explorer.png)
![Profile Recommendations](docs/screenshots/03_recommendations.png)
![Narrative Cards](docs/screenshots/04_narrative_cards.png)
![Executive Dashboard](docs/screenshots/05_executive_dashboard.png)

## 9. Running Tests

```bash
pytest
```

430 tests covering every module: config invariants, data validation, the
evidence/classifier/credibility/belief/decision/narrative contracts, parquet
and JSON round-trips, golden facts reproduced against the real corpus, and
Streamlit smoke tests for every page. The classifier's tests run without
`sentence-transformers` installed (a dependency-free hashing embedder
substitutes for it); tests needing the real model skip automatically when
it's unavailable.

## 10. Outputs Generated

| artifact | path |
|---|---|
| normalized reviews | `data/processed/reviews.parquet` |
| evidence store | `data/processed/evidence.parquet` |
| trust flags | `data/processed/trust_flags.parquet` |
| beliefs / events / seasonality | `data/processed/{beliefs,events,seasonality}.parquet` |
| parsed profiles | `data/processed/profiles_parsed.json` |
| **recommendations (deliverable)** | `outputs/recommendations.json` |
| evidence appendix | `outputs/evidence_appendix.json` |
| narrative cards | `data/cache/narratives.json` |
| classifier metrics + plots | `evaluation/reports/` |
| forensic audit | `evaluation/reports/forensics_audit.{md,json}` |

## 11. Technologies Used

- **Core**: Python 3.12, pandas, numpy, pyarrow, scipy (significance tests,
  OLS, Beta posteriors).
- **Classifier** (optional): sentence-transformers (`all-MiniLM-L6-v2`),
  matplotlib (evaluation plots).
- **UI**: Streamlit, Altair (transitive).
- **LLM narrative elaboration** (optional): Hugging Face Inference API via
  `huggingface_hub` — no model name hardcoded, configured entirely by
  environment variable.
- **Tooling**: pytest, ruff, mypy.

## 12. Assumptions

**Dataset** — the corpus is template-composed from a fixed set of sentence
templates; the 87-sentence forensic oracle is exhaustive for it (verified at
100% coverage). Out-of-template sentences are handled gracefully (tagged
`role=unknown`) rather than crashing. `hotel_id` maps to exactly one
`hotel_category` and one city.

**Review quality** — a review's star rating is a deterministic function of
its aspect-sentence polarity (verified); `verified`/`unverified` stay status
is the only credibility signal available, so the credibility layer treats
verification status, not review text style, as the trust signal.

**Traveler profiles** — profile descriptions follow this corpus's
~13-archetype generative structure closely enough that a closed-vocabulary
keyword parser recovers the same structured preferences an LLM would, at
zero cost and fully deterministically. This is a corpus-specific
substitution, not a general natural-language-understanding claim.

**Time** — reviews span a fixed window (2024-01-01 to 2025-12-31); all
temporal analysis (changepoints, trend, seasonality, forecasting) is scoped
to this window on a monthly grid.

**LLM** — the narrative elaboration model is entirely optional. Every
ranking, scoring, and hard-constraint decision is made before any LLM call
and never depends on one; an LLM call only rewords an already-decided claim
and falls back to a deterministic template on any failure, timeout, or
missing configuration.

**Offline** — with `HF_MODEL` unset (the default), the pipeline and test
suite make zero network calls. The classifier's sentence embeddings for
this corpus are precomputed and committed (`data/cache/embeddings/`), so
even the optional classifier path runs offline after the first cold run.

## 13. Limitations

- **Classifier generalization is modest, not state-of-the-art**: 79.2%
  full (aspect+polarity) accuracy on a 120-sentence novel benchmark
  (Wilson 95% CI 71–85%), reported honestly rather than substituting the
  much higher (100%) in-corpus oracle-fidelity number.
- **Statistical thresholds (significance levels, minimum sample sizes,
  effect-size gates) are derived from this specific corpus.** They are not
  guaranteed to transfer to a differently-sized or differently-distributed
  dataset without re-deriving them.
- **No multiple-testing correction** across per-hotel and per-aspect
  significance tests (credibility flags, changepoints, seasonality); these
  are screening signals, not corrected significance claims.
- **Single changepoint per series** — the belief engine detects at most one
  regime break per hotel × aspect; multi-regime segmentation isn't
  implemented.
- **The forecast is a linear extrapolation**, not a fitted predictive
  distribution.
- **Profile parsing won't generalize past this corpus's archetype
  vocabulary** — a genuinely different, freer-text profile set would need
  the LLM-based parsing path this pipeline deliberately substitutes for a
  deterministic one.
- **The persona-valence contradiction detector is scoped to one planted
  duality** (quiet ↔ nightlife); other latent persona conflicts in the data
  aren't detected.
- **Narrative citation coverage is capped** at 5 evidence ids per claim
  regardless of how much evidence actually exists for that hotel × aspect.
- **The LLM narrative path is unverified against a live model** in this
  environment (no network access here); it is covered by a mocked-inference
  test suite exercising every failure mode, but not a real model's output
  quality.

## 14. Future Improvements

- Continuous ingestion of new reviews instead of a fixed, one-time corpus.
- Real-time / streaming belief updates as new reviews arrive, instead of a
  full batch re-run.
- Multi-language review support (the oracle and classifier are English-only).
- Richer, freer-text traveler profiling (an LLM-based parser) beyond the
  closed archetype vocabulary this corpus's profiles use.
- Multi-regime changepoint segmentation and a fitted forecasting model.
- A/B evaluation of recommendation quality against real traveler outcomes.
- Online deployment (a served API/UI backed by a live, incrementally
  updated pipeline instead of local batch artifacts).


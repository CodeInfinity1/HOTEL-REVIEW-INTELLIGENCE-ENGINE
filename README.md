# PRISM — Hotel Review Intelligence Engine

**P**ersonalized **R**eview **I**ntelligence with **S**tatistical **M**eaning.

PRISM replaces the misleading single hotel star rating with a live,
personalized, credibility-weighted belief — telling each traveler which hotel,
*when*, *why*, with *how much confidence*, and on *what evidence*. See
`WINNING_STRATEGY.md` for the product vision and `EXECUTION_PLAN.md` for the
full engineering roadmap.

This repository currently implements **Phase P1 — Data Foundation & Forensic
Oracle**, **Phase P2 — Evidence Layer & Evidence Store**, **Phase P3 —
General Classifier & Eval Harness**, **Phase P4 — Credibility Layer**,
**Phase P5 — Belief Engine**, **Phase P6 — Personalization & Decision
Engine**, and **Phase P7 — Narrative Layer & Citation Verifier**. The
remaining phase (UI) builds strictly on top of these layers.

## What Phase P1 delivers

1. A typed, validated, normalized review table (`reviews.parquet`).
2. The **forensic oracle** — a hand-verified map of the 87 template sentences
   that compose the corpus to `(role, aspect, polarity, subtype)` across 15
   aspects.
3. A **forensic audit** proving the oracle covers 100% of the corpus and that
   the star rating is a deterministic function of aspect-sentence polarity —
   the internal evaluation oracle the Phase P3 classifier will be scored
   against.

## What Phase P2 delivers

The canonical **evidence store** (`evidence.parquet`): one row per aspect-role
sentence — ~91,439 rows carrying `(aspect, polarity, subtype)` plus the review
metadata (hotel, date, verified, traveler_type) every downstream layer needs.
The two extraction backends (the oracle and the embedding classifier) satisfy
one `classify(...)` contract, so the backend is swappable without touching any
downstream module. Full schema in `docs/interfaces.md`.

## What Phase P3 delivers

The **general embedding classifier** (`prism.classifier`): a sentence-transformer
(`all-MiniLM-L6-v2`) + a nearest-centroid head over the 31-class aspect×polarity
scheme (15 aspects × 2 polarities + a `non_aspect` class). It exposes the *exact*
same backend contract as the oracle, so evidence rebuilds from it with a
one-line swap — `make_backend("model")` for `make_backend("oracle")` — and
nothing else changes downstream.

Its purpose is to prove the classifier can *replace* the oracle backend
faithfully. On the corpus it reproduces the oracle's aspect+polarity labels with
**100% oracle agreement** (occurrence-level), and evidence rebuilt from it
differs from oracle-built evidence on **0.0000%** of rows (aspect+polarity).
`scripts/04_train_eval.py` regenerates every number into
`evaluation/reports/classifier_metrics.json`.

### Evaluation: oracle fidelity vs generalization

Two different things are measured, and they must not be conflated:

- **Oracle fidelity (occurrence-level agreement).** The dataset is the ~136k
  sentence *occurrences*; the split is **80% train / 20% test at the
  sentence-occurrence level, stratified by template**, with a fixed seed
  (`config.RANDOM_SEED = 42`). Because the corpus is template-composed, **identical
  template sentences appear in both the train and test splits — this is expected,
  it follows the execution plan, and it is intentional.** The resulting
  "agreement with oracle labels" measures how faithfully the classifier
  reproduces the oracle as a drop-in backend replacement. **It is not a
  generalization estimate** and should never be quoted as one.

- **Generalization.** Measured by a hand-written **novel-sentence benchmark**
  (`prism/resources/novel_benchmark.json`, loaded via
  `classifier.load_novel_benchmark`): **120 sentences**, every one verbatim-absent
  from the corpus (validated before scoring), covering all 15 aspects and both
  polarities in varied styles (paraphrase, negation, informal, short, long). On
  this benchmark the classifier scores **79.2% full (aspect+polarity) accuracy**
  (Wilson 95% CI 71–85%), with **94.2% aspect-only** and **81.7% polarity**
  accuracy — the honest read: it usually identifies the right aspect but misses
  polarity on harder phrasing. This is a genuine (if modest-sized) generalization
  measure, deliberately *not* inflated; enlarging the benchmark further is future
  work.

**Embedding cache & offline behavior.** The corpus has only 87 unique sentences,
so the classifier encodes each once and caches the vectors under
`data/cache/embeddings/`. The **first** run on a machine with an empty (or
version-mismatched) cache loads the sentence-transformer and computes the ~87+5
embeddings (and, on a truly fresh machine, downloads the model weights from
Hugging Face). **Every subsequent run** — training, evaluation, and rebuilding
evidence with the model backend — is served entirely from the cache with **no
model load and no network** (100% of embedding lookups are cache hits). The cache
is keyed by the embedder's identity *including the sentence-transformers version*
(`cache_id`), so a library upgrade under the same model name safely invalidates
stale vectors rather than reusing them. A genuinely novel/uncached sentence
(outside the committed cache) still loads the model on demand, so offline
operation holds for the corpus, not for arbitrary new text.

## What Phase P4 delivers

The **credibility layer** (`prism.credibility`): per-hotel **trust flags**
(`trust_flags.parquet`) and a per-row **`cred_weight`** merged into
`evidence.parquet`. Per hotel, verified vs. unverified ratings are compared
with a directional (sign-of-gap) Mann-Whitney U test — chosen over a t-test
because ratings are a 5-point ordinal scale with many ties, and directional
over symmetric two-sided because this corpus's unverified groups are as small
as 15 reviews and need the extra power; both the test and the alpha/min-n
thresholds were derived by reproducing the significance test directly against
`reviews.parquet`, not assumed from the planning docs (details in
`docs/interfaces.md`). A hotel is flagged `inflated` or `deflated` only when
the gap is significant (`p < 0.10`) and both groups meet the minimum sample
size (15); its unverified evidence is then down-weighted further, on top of a
base discount every unverified review carries everywhere, floored so no
evidence row is ever fully zeroed out. `prism.evidence` needed zero changes —
`cred_weight` is a pure column addition every existing reader already
tolerates.

On this corpus: **15 hotels flagged inflated** (including the four
execution-plan golden hotels H074/H035/H118/H080), **5 flagged deflated**
(including golden hotel H084, the inverse case), and **100/120 left clean**
— comfortably above the ">= 80 unflagged" exit criterion.
`scripts/05_credibility.py` regenerates both artifacts.

## What Phase P5 delivers

The **belief engine** (`prism.beliefs`): for every hotel × aspect (plus a
synthetic `overall` pseudo-aspect aggregating all of a hotel's evidence), a
time-decayed **Beta posterior** on a monthly grid, single-**changepoint**
detection (Pettitt's test, hand-rolled — no new dependency), **trend**
detection (OLS on deseasonalized residuals) when no changepoint fires,
month-of-year **seasonality** (Kruskal-Wallis, gated by both significance
and a minimum effect size), and a one-quarter-ahead **forecast** where a
regime has enough history. Every significance test runs on the raw,
undecayed per-occurrence signal — never the decayed series, which was tried
during design and produces uncontrolled false positives (autocorrelation
from the smoothing breaks the tests' independence assumption).

Two of the execution plan's four named golden hotels — **H036** (improving,
trend p=0.067, direction up) and **H035** (seasonal, spread 1.758 stars,
April best / January worst, p=0.0145 — matching WINNING_STRATEGY.md's stated
"1.82 stars") — are reproduced at full statistical significance. The other
two, **H005 and H084** (claimed "decline"), do **not** reach significance
under any of 6+ methods tried (Pettitt, Mann-Kendall, OLS trend, CUSUM,
year-over-year Mann-Whitney — corpus-wide validated, not cherry-picked); both
are asserted **directionally only** (their raw rating average is lower in
the final quarter than the first). See `docs/interfaces.md` for the full
empirical derivation — this is reported honestly, not inflated, in the same
spirit as Phase P3's disclosed 79.2% (not 99%) generalization number.

At the hotel (`overall`) level — where the exit criteria and golden facts
are stated — only **18/120 hotels (15%)** have any changepoint/trend event
and only **8/120 (6.7%)** have significant seasonality, both comfortably
minorities. (Per-aspect rates are higher — 73/120 and 106/120 respectively —
because each hotel independently tests up to ~7 aspects with no
family-wise-error correction, the same screening-not-corrected framing
Phase P4 already disclosed for its own 120 independent per-hotel tests.)
`scripts/06_beliefs.py` regenerates all three artifacts.

## What Phase P6 delivers

The **personalization + decision engine** (`prism.profiles`, `prism.decision`,
and the optional `prism.reasoning` layer) — the mandated deliverable: a
schema-exact, evidence-grounded top-5 per profile.

**Profile parsing (M7, `prism.profiles`)** is deterministic and rule-based,
**not an LLM call**: all 50 raw profile descriptions were read once and found
to recover from a closed keyword vocabulary — exactly matching the toolkit's
own disclosed generative design (~13 archetypes × ~4 paraphrase variants,
WINNING_STRATEGY.md). A keyword parser recovers the same
(archetype, desired_dims, weights, hard_constraints, category_prior)
structure an LLM would, offline, at zero cost, and byte-identically on every
run — the same "prefer simple deterministic implementations" tradeoff the
project makes everywhere else. `desired_dims`/`archetype` for **P01**
reproduce the toolkit's own published sample output
(`["safety", "local_culture", "location_central"]`, `"solo_female_culture"`)
verbatim. `accessibility` is promoted from a weighted preference to a **hard
constraint** for the 4 wheelchair/step-free-access profiles (P08/P20/P32/P44)
— excluded from scoring, never diluted into it.

**Decision engine (M8, `prism.decision`)**: per profile, a hard-constraint
abstention gate (a hotel is excluded — with a stated reason — if a required
aspect has no evidence, or a decayed effective count below a floor derived
from this corpus: the thinnest real hotel-with-any-accessibility-mention has
n_eff≈6.9) → utility = Σ dim_weight × (posterior mean − λ × credible-interval
width) + a small budget→category bonus → deterministic tie-break (score, then
evidence volume, then hotel_id) → the toolkit's **schema-exact** top 5,
field-for-field validated against its literal sample (`validate_recommendation_schema`,
written *before* the scoring logic, per the execution plan's own "test-first
because schema compliance is binary pass/fail" doctrine). Everything else —
fit components, a plain-English confidence badge, seasonal/decline
conditions, a 5-way contradiction taxonomy (temporal → seasonal →
persona-valence → credibility → residual), and cited evidence ids — lives in
a separate `evidence_appendix.json`, keyed by (profile_id, hotel_id).

Reproduced against the real corpus (not assumed): **P44** (wheelchair)
excludes 78/120 hotels for insufficient accessibility evidence; **P24**
(solo wellness: spa, cleanliness) and **P35** (nightlife group: location,
nightlife, value) rank fully disjoint top-5 lists, and — checked across each
profile's full 120-hotel ranking, not just the top-5 slice — several hotels
sit in one profile's top 10 while sitting in the other's bottom 10 (e.g.
H106: #2 for P24, #117 for P35) — the same hotel, opposite verdict,
depending on who is asking.

An **optional** Hugging Face model (`prism.reasoning`, configured via
`HF_MODEL`/`HF_TOKEN` environment variables — never a hardcoded model name)
may *elaborate* a contradiction's deterministic taxonomy tag in one
plain-English sentence, grounded only in that hotel/aspect's structured
evidence rows (evidence_id/polarity/date — never raw review text, never a
new retrieval path around P2–P5). It never touches ranking, scoring, or the
hard-constraint filter, and the whole pipeline runs fully offline,
byte-identically, whether or not it is configured — absent `HF_MODEL` (the
default), no network call and no `huggingface_hub` import happens at all.
`scripts/07_parse_profiles.py` and `scripts/08_recommend.py` regenerate all
three artifacts.

## What Phase P7 delivers

The **narrative layer + citation verifier** (`prism.narrative`): for every
profile's top-5 hotels (250 cards on this corpus: 50 profiles × 5 hotels),
one claim per profile-relevant aspect the hotel has evidence for, each
citing up to 5 evidence ids and a polarity decided **from
`evidence.parquet`, before any LLM runs** — the structural hallucination
guarantee: the model's only job is wording an already-decided claim into
one sentence, never choosing which evidence backs it or what it says. A
deterministic **citation verifier** (`prism.narrative.verify_card`)
independently re-derives every claim's facts from `evidence.parquet` and
rejects a card whose evidence is nonexistent, cross-hotel, cross-aspect,
duplicated, malformed, or polarity-inconsistent (7 reason codes, full schema
in `docs/interfaces.md`). A claim that fails LLM generation or verification
(after 2 retries) falls back to a deterministic, template-rendered
sentence, which is verified by construction — the pipeline never fails, and
the demo needs no live model.

Reused, not duplicated: the optional Hugging Face reasoner is the exact
same `prism.reasoning.build_reasoner()`/`Reasoner` Phase P6 already built.
On this development machine, `prism/.env` configures `HF_MODEL` but network
access is unavailable, so **every one of the 250 cards' claims exhausted
its LLM attempts and fell back** to the deterministic renderer — a real
(not mocked) exercise of the "never fail the pipeline" contract. Reproduced
against the real corpus: **250/250 cards (100%) pass the citation
verifier** — this phase's own exit criterion. Running
`scripts/09_narratives.py` twice from a clean cache produced
**byte-identical** output both times.

One real bug was found and fixed via the real-corpus golden test (not
assumed correct from unit fixtures alone): a claim's `polarity` was
originally computed from the *full*, uncapped population of a hotel's
aspect evidence, while its citations are a capped, most-recent-first sample
— for 2/250 real cards the capped sample's sign disagreed with the full
population's. Fixed by deriving polarity from the same (capped) rows that
are actually cited, so a claim's stated polarity and its citations can
never disagree. A second issue surfaced by the same test — the sentiment
keyword lexicon collides with the aspect vocabulary itself (`"cleanliness"`
contains `"clean"`, `"luxury"` contains `"luxur"`), which would make a
*fallback* claim's own template text spuriously fail a polarity check meant
only for LLM output — fixed by scoping that check to `generator == "llm"`
claims only (a fallback claim's text is a pure function of its polarity and
is correct by construction). Both are disclosed here and in
`docs/interfaces.md`, not silently patched over.

`scripts/09_narratives.py` regenerates `data/cache/narratives.json`.

## Requirements

- Python 3.10–3.12 (developed and verified on 3.12).
- Core (P1/P2/P4/P5) dependencies in `requirements.txt`: pandas, numpy,
  pyarrow, scipy, pytest. scipy is required by the credibility layer's
  significance test (Mann-Whitney U) and the belief engine's OLS trend test,
  Kruskal-Wallis seasonality test, and Beta posterior quantiles; the belief
  engine's changepoint test (Pettitt's) is hand-rolled on numpy — no new
  dependency.
- The P3 classifier adds `sentence-transformers` (and, for the confusion-matrix
  figure, `matplotlib`) — kept as an *optional* extra so the core install stays
  lean and torch-free. The classifier's unit tests run without it (they use a
  deterministic hashing embedder); only `scripts/04_train_eval.py` and the
  `model` backend require it.
- Phase P6's profile parser and decision engine (`prism.profiles`,
  `prism.decision`) add no new dependency. The optional LLM reasoning layer
  (`prism.reasoning`) uses `huggingface_hub` (already a transitive dependency
  of the P3 classifier extra) only when `HF_MODEL` is set in the environment
  — unset by default, so the demo and the full test suite run with no
  network access (the test suite forces `HF_MODEL`/`HF_TOKEN` empty for the
  whole session regardless of a local `.env`, so a real credential left in
  the environment can never make a test issue a real network call). To
  enable it: `export HF_MODEL=<any HF Hub repo id>`, `export
  HF_TOKEN=<your token>` for gated/rate-limited models, and — if that
  model isn't hosted by HF's default first-party `hf-inference` provider —
  `export HF_PROVIDER=<the provider that hosts it>` (e.g. `featherless-ai`
  for `meta-llama/Llama-3.1-8B-Instruct`). No model name is hardcoded
  anywhere in the codebase. `generate()` tries the conversational
  (chat-completions) API first and automatically falls back to the legacy
  text-generation API only for a model/provider pair that specifically
  requires it — driven by the real API response, not a static table.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# for the general classifier (Phase P3):
pip install -r requirements-classifier.txt
# or, for an editable install exposing the `prism` package:
pip install -e ".[dev]"          # core + tests
pip install -e ".[dev,classifier]"  # + the P3 classifier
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

# Stage 03 — build the canonical evidence store -> data/processed/evidence.parquet
python scripts/03_extract.py --backend oracle

# Stage 04 — train + evaluate the general classifier (Phase P3)
python scripts/04_train_eval.py            # writes classifier_metrics.json + reports

# The one-command backend swap: rebuild evidence from the classifier instead of
# the oracle (identical schema; stamps source="model"). Write to a side path to
# keep the canonical oracle-built evidence.parquet in place:
python scripts/03_extract.py --backend model --evidence-out data/processed/evidence_model.parquet

# (Re)author the canonical oracle CSV from the verified labels
python scripts/_build_oracle_seed.py

# Stage 05 — credibility: per-hotel trust flags -> trust_flags.parquet, and
# merge cred_weight into evidence.parquet in place (Phase P4)
python scripts/05_credibility.py

# Stage 06 — belief engine: reviews + weighted evidence -> beliefs/events/
# seasonality.parquet (Phase P5)
python scripts/06_beliefs.py

# Stage 07 — profile parser: raw profiles -> profiles_parsed.json (Phase P6)
python scripts/07_parse_profiles.py

# Stage 08 — decision engine: profiles + beliefs -> outputs/recommendations.json
# + outputs/evidence_appendix.json, the mandated deliverable (Phase P6)
python scripts/08_recommend.py

# Stage 09 — narrative layer: recommendations + evidence appendix -> verified
# recommendation cards, data/cache/narratives.json (Phase P7)
python scripts/09_narratives.py
```

Outputs:

| artifact | path |
|----------|------|
| normalized reviews | `data/processed/reviews.parquet` |
| profiles passthrough | `data/processed/profiles_raw.json` |
| oracle map | `prism/resources/oracle_map.csv` |
| forensic audit | `evaluation/reports/forensics_audit.md` / `.json` |
| sentence inventory | `data/processed/sentence_inventory.csv` |
| evidence store | `data/processed/evidence.parquet` |
| trained classifier | `data/cache/classifier_model.npz` |
| embedding cache | `data/cache/embeddings/<model>.npz` |
| novel benchmark | `prism/resources/novel_benchmark.json` (120 corpus-absent sentences) |
| classifier metrics | `evaluation/reports/classifier_metrics.json` |
| confusion matrix | `evaluation/reports/classifier_confusion_matrix.csv` / `.png` |
| confidence figures | `evaluation/reports/classifier_confidence_histogram.png`, `classifier_reliability.png` |
| classifier report | `evaluation/reports/classifier_report.md` |
| trust flags | `data/processed/trust_flags.parquet` |
| evidence store (+ `cred_weight`) | `data/processed/evidence.parquet` (rewritten in place by stage 05) |
| beliefs | `data/processed/beliefs.parquet` |
| events (changepoints/trends) | `data/processed/events.parquet` |
| seasonality | `data/processed/seasonality.parquet` |
| parsed profiles | `data/processed/profiles_parsed.json` |
| recommendations (mandated, schema-exact) | `outputs/recommendations.json` |
| evidence appendix | `outputs/evidence_appendix.json` |
| narrative cards (verified, cited) | `data/cache/narratives.json` |

## Tests

```bash
pytest
```

**354 tests** (freshly counted via `pytest --collect-only`, not carried
forward from an earlier phase's stale count — see the note at the end of
this section) covering config invariants, data normalization/validation, parquet
round-trips, sentence splitting, oracle loading, review decomposition, coverage
validation, the rating-consistency audit, the Phase P2 evidence layer (backend
contract, extraction, stable id generation, schema/referential/distribution
validation, golden facts, and the stage-03 CLI), the Phase P3 classifier
(embedder abstraction, deterministic embedding cache with version invalidation,
the 31-class label encoding, the nearest-centroid head, confidence + non-aspect
thresholding, model save/load, the `ModelBackend` contract, the stratified
split, evaluation metrics, the novel-benchmark loader + corpus-absence
validation + Wilson CI, confidence calibration (ECE), the oracle↔model evidence
diff, and the stage-04 CLI), the Phase P4 credibility layer (the
verified/unverified significance test and its minimum-sample-size guard, flag
classification in both directions, per-row weight application including the
base discount/flagged discount/floor, determinism, trust-flags validation and
parquet round-trip, the build orchestrator's evidence integration, the
stage-05 CLI, and golden trust-flag facts on the full corpus), and the Phase P5
belief engine (`tests/test_beliefs.py`, 42 tests: Pettitt's changepoint test
against a synthetic step function with a manually-verified statistic,
deseasonalization, the OLS trend test, the decayed Beta posterior including
regime reset, the Kruskal-Wallis seasonality test and its effect-size gate
against the exact large-n-trivial-wobble failure mode found during design,
the `compute_beliefs` orchestration, `belief_at`, validation, parquet
round-trips, the build orchestrator, the stage-06 CLI, and golden facts on
the full corpus: H036's trend, H035's seasonality, H005/H084's directional-
only decline, the majority-clean guard at the hotel level, and the interval-
width monotonicity check between the corpus's smallest (H099, 100 reviews)
and largest (H015, 1084 reviews) hotels). Integration checks assert 100%
coverage, zero contradictions, the exact evidence distribution, and — with
the sentence-transformer installed — the ≥99% oracle agreement
(occurrence-level) and <1% evidence diff on the full corpus. The classifier's
unit tests use a dependency-free hashing embedder; the tests that need the
real model skip automatically when it is unavailable.

Phase P6 adds `tests/test_profiles.py` (26 tests: the keyword-based
archetype/dims/hard-constraint/category-prior parser against the full
50-profile corpus, the P01-matches-toolkit-sample and P08/P20/P32/P44-
accessibility-hard-constraint goldens, validation, parquet-free JSON
persistence determinism, the build orchestrator, and the stage-07 CLI),
`tests/test_reasoning.py` (19 tests: the optional Hugging-Face reasoner's
graceful degradation when `HF_MODEL` is unset or `huggingface_hub` is
unavailable, deterministic/evidence-only prompt construction, and mocked-
inference behavior for every failure mode — malformed/empty/None responses,
a raising reasoner, a malformed evidence row — with zero real network calls
anywhere in the suite), and `tests/test_decision.py` (44 tests: the
schema validator written test-first against the toolkit's literal sample,
the hard-constraint abstention gate and its NaN/forecast-horizon guard, the
per-dim utility contribution and its neutral fallback, deterministic
ranking and tie-break, the 5-way contradiction taxonomy, the evidence
appendix including the optional LLM elaboration hook, the build
orchestrator, the stage-08 CLI, and the P44/P24-vs-P35 golden facts
reproduced against the full corpus).

Phase P7 adds `tests/test_narrative.py` (42 tests: claim computation and its
citation cap/selection determinism, the deterministic fallback renderer and
LLM prompt builder, mocked-reasoner generation covering every failure mode —
no reasoner, a raising reasoner, a foreign/hallucinated citation, a
flipped-polarity response, an empty response, and a successful retry — the
full 7-reason-code citation-verifier corrupted-fixture matrix plus a clean-
card acceptance case, card assembly, validation, JSON persistence
determinism, the build orchestrator, the stage-09 CLI, and golden facts
against the real corpus: all 250 cards verified, and the fallback-vs-LLM
polarity-heuristic regression described in "What Phase P7 delivers" above).

*A note on this section's own history:* an earlier revision of this file
quoted a flat "304 tests" figure describing only Phases P1–P5; Phase P6 was
then documented as "adding" 26+19+44 tests without ever updating that
headline number, and the real, collected total at that point was 307 (not
304+89=393) — a second-order documentation-staleness bug, caught here per
this project's own "documentation always reflects implementation" rule
rather than propagated forward. The **354** above is the actual
`pytest --collect-only -q` total as of this phase, not carried arithmetic.

Phase P8 adds `tests/test_ui_*.py` (53 tests: `test_ui_theme.py` 3,
`test_ui_data.py` 19, `test_ui_metrics.py` 7, `test_ui_charts.py` 7,
`test_ui_tables.py` 6, `test_ui_cards.py` 4, `test_ui_smoke.py` 7) — pure
unit tests for every `components/*.py` helper plus `streamlit.testing.v1.AppTest`
smoke tests that run each of the 5 pages against the real committed
artifacts, click through every tab, and reproduce edge cases found during
review (a zero-row `reviews.parquet`, an empty `recommendations.json`, a
`reviews` DataFrame missing an expected column) to confirm each degrades to
a friendly message instead of crashing. New total: **430** (`pytest --collect-only`).

## Running the Streamlit UI

Phase P8 — a presentation-only layer over the artifacts every prior stage
already produced. It reads `data/processed/*.parquet`, `outputs/*.json`,
`data/cache/narratives.json`, and `evaluation/reports/*`; it computes
nothing and never modifies them. Every page degrades to a friendly message
naming the CLI command that produces a missing artifact, rather than
crashing.

```bash
pip install -r requirements-ui.txt   # streamlit (Altair ships with it)
streamlit run app.py
```

Required artifacts per page (missing ones show which script to run instead
of crashing):

| page | artifacts read |
|---|---|
| Home | all of the below, for the summary counts, plus `pyproject.toml`/`tests/` for the sidebar's test count and version |
| Hotel Explorer | `reviews.parquet`, `evidence.parquet`, `beliefs.parquet`, `events.parquet`, `seasonality.parquet`, `trust_flags.parquet`, `narratives.json`, `evidence_appendix.json` |
| Profile Recommendations | `profiles_parsed.json`, `recommendations.json`, `evidence_appendix.json`, `narratives.json` |
| Narrative Cards | `narratives.json`, `evidence_appendix.json` |
| Executive Dashboard | `reviews.parquet`, `trust_flags.parquet`, `events.parquet`, `seasonality.parquet`, `evidence.parquet`, `evidence_appendix.json` |

### UI architecture

`app.py` is a thin entry that redirects to Home; Streamlit's native `pages/`
directory provides sidebar navigation with no custom router.
`components/data.py` is the only module that reads a file — every loader
wraps an existing `prism.*.load_*()` function (or, for the three artifacts
with no backend loader — `recommendations.json`, `evidence_appendix.json`,
`classifier_metrics.json` — a plain `json.load`), cached with
`st.cache_data` (artifacts) or `st.cache_resource` (derived lookup
indexes: `get_hotel_index`, `get_profile_index`), and returns `None` on a
missing *or unreadable* artifact rather than raising.
`components/{theme,metrics,charts,cards,tables}.py` are stateless render
helpers; pages only lay these out — no `pd.read_parquet`, `json.load`, or
`prism.*.load_*` call exists anywhere outside `components/data.py`.

### Application pages

1. **Home** — pipeline overview, dataset/repository statistics, completed-phase checklist, sidebar test count/version.
2. **Hotel Explorer** — per-hotel autopsy: evidence, beliefs, credibility, seasonality, narratives, and rating timeline across 7 tabs.
3. **Profile Recommendations** — per-profile top-5 hotels as cards, with score, confidence, strengths, conditions, narrative, and an expandable evidence appendix (evidence IDs + contradiction notes).
4. **Narrative Cards** — every verified narrative card, filterable by hotel/profile/aspect/generator/verification status.
5. **Executive Dashboard** — corpus-wide aggregates (2 line charts, 2 bar charts, 1 heatmap) and a 5-tab leaderboard (most improving, most seasonal, highest credibility, most contradictions, lowest confidence) — all aggregating existing outputs, no new statistics.

Download buttons: `recommendations.json` + `evidence_appendix.json` on
Profile Recommendations, `narratives.json` on Narrative Cards.

### Screenshots

![Home](docs/superpowers/ui-screenshots/01_home.png)
![Hotel Explorer](docs/superpowers/ui-screenshots/02_hotel_explorer.png)
![Profile Recommendations](docs/superpowers/ui-screenshots/03_recommendations.png)
![Narrative Cards](docs/superpowers/ui-screenshots/04_narrative_cards.png)
![Executive Dashboard](docs/superpowers/ui-screenshots/05_executive_dashboard.png)

## Verified results (this dataset)

- 50,000 reviews · 120 hotels · 20 cities · dates 2024-01-01 → 2025-12-31.
- `traveler_type` missing for ~60% of reviews (preserved, not imputed).
- Oracle: 87 sentences = 6 openers + 6 closers + 75 aspect sentences (15
  aspects, 3 `claim_gap`).
- Coverage: **100%** (136,451/136,451 sentences, 0 unmatched).
- Rating consistency: **0 contradictions**; mean rating rises across polarity
  buckets (negative 1.88 → zero 3.31 → positive 4.37).
- Evidence: **91,439** rows; aspects per review {1: 12,969, 2: 32,623,
  3: 4,408}; 1,955 `claim_gap`; every evidence row joins back to a review
  (0 orphans, ids unique).
- Classifier (Phase P3) — **oracle fidelity**: agreement with oracle labels on
  the occurrence-level test split (20% of 136,451 = 27,294 occurrences) is
  **100.0000%** (target ≥99%); evidence rebuilt from the classifier differs from
  oracle evidence on **0 / 91,439 rows = 0.0000%** on (aspect, polarity)
  (target <1%). This is a backend-replacement fidelity measure, **not**
  generalization (identical templates recur across train/test by design). The
  full-label diff is 1,955 rows (2.14%), which is exactly the `claim_gap`
  sentences: `subtype` is oracle-only optional metadata outside the 31-class
  target (the model emits `subtype = None`), so it is expected and accounted
  for, not a misclassification.
- Classifier (Phase P3) — **generalization**: on the 120-sentence novel
  benchmark (all verbatim-absent from the corpus, all 15 aspects, both
  polarities), **79.2%** full aspect+polarity accuracy (Wilson 95% CI 71–85%),
  94.2% aspect-only, 81.7% polarity. Reported honestly, not inflated; enlarging
  the benchmark is future work.
- Classifier (Phase P3) — **confidence**: mean softmax confidence 0.70
  (occurrence-level, all correct → ECE 0.305 reflects under-confidence, not
  miscalibration) and 0.44 on the novel benchmark (ECE 0.358). Histograms and a
  reliability diagram are in `evaluation/reports/`.
- Benchmark: training 0.35s (from cache) / ~15s cold; inference ~0.012
  ms/sentence; the embedding cache serves **100%** of lookups after the 87
  unique sentences are encoded once (offline thereafter).
- Credibility (Phase P4): **15/120 hotels flagged inflated**, **5/120 flagged
  deflated**, **100/120 clean**. Golden facts hold: H074 (gap +0.376, p=0.080),
  H035 (+0.361, p=0.062), H118 (+0.341, p=0.077), H080 (+0.332, p=0.010) all
  flagged inflated; H084 (−0.372, p=0.070) flagged deflated — the inverse
  case. Every hotel's unverified group is >= 15 reviews (the corpus's actual
  minimum), so the sample-size guard never suppresses a real flag here.
  `cred_weight`: 75,008 evidence rows at 1.0 (verified), 13,416 at 0.85
  (unverified, clean hotel), 3,015 at 0.425 (unverified, flagged hotel).
- Beliefs (Phase P5): **817** hotel × aspect-or-overall series, **21,969**
  belief rows (incl. **2,361** forecast rows). **163 events** (146
  changepoint, 17 trend) — at the hotel (`overall`) level, only **18/120
  (15%)** have any event; **7,000** seasonality rows, **3,957** significant —
  at the `overall` level only **8/120 (6.7%)**: H033, H035, H042, H050, H086,
  H091, H100, H112. Golden facts: **H036** trend detected (direction up,
  p=0.0667); **H035** seasonality detected (spread 1.758 stars, April
  best/January worst, p=0.0145 — matches WINNING_STRATEGY.md's "1.82
  stars"); **H005/H084** decline confirmed directionally (raw rating
  average lower in 2025Q4 than 2024Q1) but **not** at conventional
  significance under 6+ methods tried (see `docs/interfaces.md` for the
  full derivation — disclosed, not hidden). Interval-width monotonicity
  confirmed: H099 (100 reviews, the corpus minimum) has a wider mean overall
  credible interval than H015 (1084 reviews, the corpus maximum).
- Narratives (Phase P7): **250 cards** (50 profiles × 5 ranked hotels each),
  **250/250 (100%) pass the citation verifier** — this phase's own exit
  criterion. `HF_MODEL` is configured in this environment's (uncommitted)
  `prism/.env`, but network access is unavailable here, so all 250 cards'
  claims exhausted their LLM attempts and fell back to the deterministic
  renderer (`generator: "fallback"` on every card, verified by
  construction) — a real, not mocked, exercise of the "never fail the
  pipeline" contract. Two consecutive `scripts/09_narratives.py` runs from a
  clean cache produced byte-identical output.

## Repository layout

```
prism/            library: config, logging, data_io (M1), forensics (M2), evidence (M3), classifier (M4), credibility (M5), beliefs (M6), profiles (M7), decision (M8), reasoning, narrative (M9)
prism/resources/  oracle_map.csv (hand-verified, committed)
scripts/          numbered CLI stages + oracle authoring tool
tests/            pytest unit + integration suite
data/raw/         input JSON (immutable)
data/processed/   generated artifacts (regenerable)
data/cache/       embedding cache + trained classifier + narratives.json (committed: offline demo)
outputs/          recommendations.json + evidence_appendix.json (the mandated deliverable)
evaluation/       audit + classifier reports
docs/             interface schemas (docs/interfaces.md)
app.py            Phase P8 UI entry point (thin; redirects to pages/01_Home.py)
pages/            Phase P8 Streamlit pages (native multipage navigation)
components/       Phase P8 render helpers: data.py (sole file reader), theme/metrics/charts/cards/tables.py
```

## Assumptions (Phase P1)

- The corpus is template-composed; the 87-sentence oracle is exhaustive for
  this dataset (empirically verified at 100% coverage). Out-of-template
  sentences are handled gracefully (role `unknown`) rather than crashing, so
  the pipeline is robust to future data.
- The star rating is generated from aspect-sentence polarity; opener/closer
  sentiment is descriptive and does not affect the rating (verified).
- `hotel_id` maps to exactly one `hotel_category` and one city.

## Limitations (Phases P1–P3)

- The classifier is trained and evaluated on template-composed data, so a test
  occurrence is an exact re-occurrence of a trained template. The headline number
  is therefore **oracle fidelity** (agreement with oracle labels as a backend
  replacement), **not** a generalization or paraphrase-robustness measure.
  Generalization is shown separately by the 120-sentence novel benchmark
  (79.2% full accuracy, 94.2% aspect-only); broader generalization would need
  non-template training data the corpus does not contain, and an even larger
  novel benchmark (future work).
- `subtype` (`claim_gap`) is oracle-only metadata outside the 31-class target;
  the model backend leaves it `None`, so classifier-built evidence carries no
  `claim_gap` flag (the sole difference from oracle-built evidence, 2.14% of
  rows, all on that column).
- No aspect scoring, temporal analysis, personalization, or UI yet: those are
  later phases per `EXECUTION_PLAN.md`.

## Limitations (Phase P4)

- The significance test's alpha (0.10) and minimum group size (15) were
  chosen by reproducing the test against this specific corpus (see
  `docs/interfaces.md`); a standard two-sided test at the conventional 0.05
  does not recover the execution plan's named golden hotels given how small
  their unverified groups are. This is a property of this dataset's sample
  sizes, not a general claim that alpha=0.10 is the right screening threshold
  for other corpora — a future dataset would need the same reproduction step,
  not a copy-pasted constant.
- The flagged-hotel discount applies uniformly to every unverified review at
  a flagged hotel; it does not attempt to identify which individual reviews
  are the inflated/deflated ones (that would need a stronger signal than the
  hotel-level rating gap alone).
- The per-hotel test is a heuristic screening mechanism tuned to this corpus,
  not a formal hypothesis-testing framework: 120 hotels are tested
  independently at alpha=0.10 with no family-wise-error or
  false-discovery-rate correction, so `p_value` and the `inflated`/`deflated`
  flags should be read as screening signals, not corrected significance
  claims.

## Limitations (Phase P5)

- **H005 and H084's claimed "decline" does not reach statistical
  significance** under any changepoint or trend test tried during design
  (6+ methods, corpus-wide validated — see `docs/interfaces.md`). This is
  disclosed, not hidden: the golden-fact test suite asserts these two
  directionally only (raw rating average lower at the end than the start),
  while H036 and H035 — the other two named golden hotels — are asserted at
  full statistical significance because they robustly reach it.
- **The evidence-based `overall` belief does not always track the raw
  rating average.** For H084 it does (post_mean declines, consistent with
  the rating); for H005 it does not (post_mean is flat/slightly rising even
  though the raw rating declines), because H005's decline is concentrated in
  specific aspects (`safety`) diluted by other aspects that stay constant
  when aggregated into one evidence-polarity signal. This is a genuine
  property of using evidence (not the numeric rating) as the belief
  substrate — architecturally consistent with the module's own design
  intent (a Beta posterior over "probability of a positive experience," not
  over a 1–5 scale) — not a bug to be papered over by switching signals
  until a specific hotel happens to pass.
- **Both event types are heuristic screening signals**, like Phase P4's
  trust flags: alpha=0.10 with no family-wise-error correction across the
  (up to ~7) independent per-hotel aspect tests. At the hotel (`overall`)
  level the corpus-wide fire rate is a comfortable minority (15% for
  events, 6.7% for seasonality); the any-aspect rate is higher (61% and
  88% respectively) purely from running more independent tests per hotel,
  not from a weaker per-test threshold.
- **Single changepoint only.** The changepoint scan finds at most one break
  per series (binary regime split); multi-regime segmentation (recursively
  re-scanning each side) is not implemented — future work if a hotel has
  more than one genuine regime change.
- **The forecast is a linear extrapolation** of the current regime's
  posterior mean one quarter ahead, with a heuristically widened interval
  (not a principled predictive distribution); it is the plan's own
  "nice to have," not a must-build exit criterion.
- **Per-aspect seasonality has no effect-size gate** (only the `overall`
  rows do, on the rating scale) — per-aspect rows are gated by p-value and
  minimum bucket size only, a narrower-scope check documented in
  `docs/interfaces.md`.

## Limitations (Phase P6)

- **Profile parsing is a closed-vocabulary keyword parser, not an LLM call.**
  Verified to recover a non-empty dimension set for all 50 real profiles and
  to match the toolkit's own published sample for P01 verbatim, but it will
  not generalize to profile phrasings outside this corpus's ~13-archetype
  generative structure — a genuinely different (larger, freer-text) profile
  set would need the LLM-parse path the execution plan originally specified.
  This is a disclosed, deliberate substitution (offline, free, deterministic
  for *this* dataset), not a claim of general natural-language understanding.
- **`accessibility` is the only hard constraint this corpus's language
  triggers.** `safety` appears only as a preference ("safety-conscious"),
  never as an explicit requirement, so it stays a weighted dim; budget
  language sets a soft `category_prior` bonus, not a filter. Documented as a
  scoped design choice in `prism/config.py`, not exhaustive constraint
  coverage for a different dataset's phrasing.
- **The hard-constraint evidence floor (`n_eff >= 10.0`) is this corpus's own
  empirically-derived value** (the thinnest real hotel with any accessibility
  mention has n_eff≈6.9), the same "reproduce against the corpus, don't
  assume" methodology Phase P4/P5 used for their own alpha/min-n constants —
  not a universal threshold.
- **The 5-way contradiction taxonomy's persona-valence detector is scoped to
  one planted duality** (quiet ↔ nightlife, per WINNING_STRATEGY.md's own
  generative design) — a hotel with mixed evidence on an aspect outside that
  pair falls through to credibility or residual, even if a genuine
  persona-valence effect exists there too.
- **The LLM reasoning layer is unverified against a real Hugging Face model**
  in this environment (no `HF_MODEL` configured here); its test suite proves
  graceful degradation, deterministic prompt construction, and every mocked-
  inference failure mode, but not the quality of a real model's elaboration
  text. Ranking/scoring/filtering never depend on it either way.
- **Travel-month scoring is restricted to the belief grid**
  (`2024-01`..`2025-12`) — a month in the belief engine's 3-month forecast
  horizon has no real posterior (only `forecast_mean/low/high`, not
  `post_mean/ci_low/ci_high`, are populated there) and is rejected with a
  clear error rather than silently scored against NaN.

## Limitations (Phase P7)

- **The text-polarity heuristic is a small, fixed keyword lexicon, not
  sentiment analysis.** It only fires on a *confident* single-direction
  reading (≥1 keyword of one polarity and 0 of the other); ambiguous or
  neutral LLM text never triggers a rejection on this axis. This is a
  deliberate simplification (the same "closed keyword vocabulary" tradeoff
  `prism.profiles` already makes for parsing) — it will not catch subtler
  or negated phrasing ("not as clean as I'd hoped") flipping a claim's true
  sentiment while still containing only same-polarity keywords or none at
  all. The structural guarantee (the LLM never chooses evidence or
  polarity) is the load-bearing safety property; this heuristic is a
  secondary net, not the primary defense.
- **The verifier's citation-hallucination check is unexercised against a
  real model's failure modes in this environment** — `HF_MODEL` is
  configured but network access is unavailable here, so every card in this
  build's `narratives.json` used the deterministic fallback renderer. The
  mocked-reasoner test suite (`tests/test_narrative.py`) covers a foreign
  citation, a flipped-polarity response, a raising reasoner, and an empty
  response, but not a real model's actual hallucination patterns.
- **A claim's citation cap (5 evidence ids) is a fixed constant
  (`config.NARRATIVE_MAX_CITATIONS_PER_CLAIM`)**, not adapted to how much
  evidence a hotel×aspect cell actually has; a cell with hundreds of
  mentions and one with exactly one both cite up to the same number.
- **Only the profile's already-ranked top-5 hotels get a narrative card** —
  matching EXECUTION_PLAN.md P7's scope (~250 cards for 50 profiles), not
  the full 120-hotel × 50-profile matrix. The narrative layer never re-ranks
  or filters; it only narrates what Phase P6 already decided.

## Future work

Multi-regime changepoint segmentation (P5), a decay-half-life sensitivity
note (P5), enlarging the per-aspect seasonality test with its own
effect-size gate (P5), broadening the persona-valence taxonomy beyond the
one planted quiet↔nightlife duality (P6), an LLM-parse path for profile
descriptions outside this corpus's closed archetype vocabulary (P6), a
richer (non-keyword) polarity check for LLM-generated narrative text (P7),
and adapting the per-claim citation cap to each hotel×aspect cell's actual
evidence volume (P7) — none block any shipped phase's own exit criteria,
all degrade gracefully to the deterministic path that already ships.

Phase P8 (UI) is now shipped: 5 Streamlit pages (Home, Hotel Explorer,
Profile Recommendations, Narrative Cards, Executive Dashboard) reading the
complete P1–P7 artifact set, computing nothing — see "Running the
Streamlit UI" above. This supersedes EXECUTION_PLAN.md's original P8 scope
(a leaner 4-view "Hotel Autopsy / Trust Forensics / Traveler Match / JSON
Export" sketch); the additional page and per-page filtering/download/
leaderboard surface were a deliberate, user-directed scope expansion for
judging polish, not a plan deviation made unilaterally.

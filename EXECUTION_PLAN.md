# PRISM — Engineering Execution Blueprint

*The day-to-day build manual. Strategy is fixed (see WINNING_STRATEGY.md); this document only answers "what do I build next, and how do I know it works."*

**Global engineering doctrine (read once, apply everywhere):**

- **The pipeline is a chain of idempotent batch stages.** Every stage is a CLI script that reads artifacts from `data/processed/`, writes new artifacts there, and can be re-run safely. No stage holds state in memory across runs.
- **The UI computes nothing.** Streamlit reads precomputed artifacts only. This makes the demo deterministic, instant, and immune to live failures.
- **The LLM is never in the demo's critical path.** All LLM outputs (50 profile parses, ~100 narrative cards) are generated once, verified, cached as JSON, and committed to the repo. The demo works with WiFi off.
- **Two extraction paths, one interface.** The forensic oracle (exact template matching) and the embedding classifier expose the same interface. The oracle unblocks all downstream work on Day 1; the classifier is the "general pipeline" you report in metrics. They agree ~99%+, which *is* the eval-harness headline.
- **Golden tests are planted facts.** The dataset's known structure (H005 declines, H035 is seasonal, H080's unverified reviews are inflated, ratings match text polarity) doubles as an integration-test suite. If a golden test fails, the pipeline is wrong — not the data.

---

## 1. High-Level Roadmap

Nine phases. Assumes ~7 working days, solo, with AI pair-programming. Effort is in focused hours.

### P0 — Scaffold & Data Snapshot
- **Objective:** Repo skeleton, environment, raw data frozen and validated.
- **Why:** Every later stage assumes stable paths, pinned dependencies, and immutable raw data. Ten minutes here prevents "works on my machine at 2am before submission."
- **Dependencies:** None.
- **Deliverables:** Git repo with folder structure (§3), pinned `requirements.txt`, raw JSON copied into `data/raw/` (read-only by convention), a smoke script that loads both files and prints row counts.
- **Effort:** 1–2h.
- **Exit criteria:** Fresh clone + install + smoke script prints `50000 reviews / 120 hotels / 50 profiles` on another machine (or clean venv).

### P1 — Data Foundation & Forensic Oracle
- **Objective:** Normalized review table + the sentence-level oracle: the complete inventory of ~87 template sentences, each hand-verified with role (opener / closer / aspect), aspect label (one of 15 + claim-gap subtype), and polarity.
- **Why:** The oracle is simultaneously (a) the fastest possible evidence extractor, (b) the training-label source for the classifier, and (c) the ground truth for the eval harness. It is the single highest-leverage artifact in the project.
- **Dependencies:** P0.
- **Deliverables:** `reviews.parquet` (normalized), `oracle_map.csv` (~87 rows, human-verified), rating-consistency audit note (polarity-sum ↔ rating cross-tab) saved to `evaluation/reports/`.
- **Effort:** 3–4h (most of it careful hand-labeling of 87 rows — do not rush; every downstream number inherits these labels).
- **Exit criteria:** 100% of 50,000 reviews decompose into known template sentences with zero unmatched sentences; rating-consistency audit reproduces the deterministic mapping found in strategy Phase 0.

### P2 — Evidence Layer (Oracle Path) + Evidence Store
- **Objective:** The canonical `evidence.parquet`: one row per (review, aspect-sentence) with aspect, polarity, date, verified, traveler_type.
- **Why:** This is the substrate every other layer consumes. Getting its schema right early means Credibility, Belief, and Decision never renegotiate contracts.
- **Dependencies:** P1.
- **Deliverables:** `evidence.parquet` (~85k rows: 50k reviews × 1–3 aspect sentences), evidence-schema doc in `docs/interfaces.md`.
- **Effort:** 2–3h.
- **Exit criteria:** Row counts match the known aspects-per-review distribution (1: ~13k, 2: ~32.6k, 3: ~4.4k reviews); per-aspect mention totals match Phase-0 forensics; spot-check 20 random reviews by eye.

### P3 — General Classifier + Eval Harness
- **Objective:** Embedding-based aspect+polarity classifier exposing the same interface as the oracle matcher; eval harness comparing it to oracle labels; traveler-type imputation model (secondary).
- **Why:** This is the "we built a general pipeline and *proved* its accuracy" pillar — the top-5%-on-rigor move. It must exist, but nothing downstream *waits* for it (downstream runs on oracle output until swap-in).
- **Dependencies:** P2 (labels). Can run in parallel with P4.
- **Deliverables:** classifier module, `evaluation/reports/classifier_metrics.json` (accuracy, per-aspect P/R, confusion matrix figure), imputation metrics, and a one-command swap: rebuild `evidence.parquet` from classifier output.
- **Effort:** 4–6h.
- **Exit criteria:** Sentence-level aspect+polarity accuracy ≥ 99% on a held-out split (train/test split at the *sentence-occurrence* level, stratified by template — document this in README); evidence rebuilt from classifier differs from oracle evidence on < 1% of rows.

### P4 — Credibility Layer
- **Objective:** Per-review credibility weights + per-hotel Trust Flags.
- **Why:** Feeds weights into the Belief engine and produces the Trust Forensics demo scene.
- **Dependencies:** P2. Parallel-safe with P3.
- **Deliverables:** `trust_flags.parquet` (per-hotel gap, significance, flag), `evidence.parquet` gains a `cred_weight` column.
- **Effort:** 3–4h.
- **Exit criteria:** Golden tests pass — H074, H035, H118, H080 flagged as inflated; H084 shows the inverse (harsher unverified); hotels with insignificant gaps NOT flagged.

### P5 — Belief Engine
- **Objective:** Per hotel×aspect: time-decayed Beta posterior series on a monthly grid, changepoint detection, per-hotel×aspect seasonal effects with significance gating, short-horizon forecast.
- **Why:** The heart of PRISM. All scoring, all "hotel autopsy" visuals, and the temporal demo scenes come from here.
- **Dependencies:** P4 (needs `cred_weight`; can start on unweighted evidence and add weights when P4 lands).
- **Deliverables:** `beliefs.parquet`, `events.parquet` (changepoints/trends), `seasonality.parquet`, forecast columns.
- **Effort:** 6–8h. **This is the longest, riskiest build — schedule it mid-week, never last.**
- **Exit criteria:** Golden tests pass — changepoint/decline detected for H005 and H084; improvement for H036; H035's April-vs-January seasonal spread detected as significant; a majority of hotels show NO significant seasonality (false-positive guard); posterior intervals visibly narrow with review volume (spot-check a 100-review hotel vs a 1,000-review hotel).

### P6 — Personalization & Decision Engine
- **Objective:** Profile parsing (LLM, cached) → scoring → hard-constraint filtering → abstention → top-5 in the organizers' exact schema → contradiction annotations.
- **Why:** This produces the *mandated deliverable* (schema-compliant top-5 per profile). Everything before it is invisible to schema validation; this is what gets checked.
- **Dependencies:** P5 (beliefs) + profile parses (parallel-safe anytime after P0).
- **Deliverables:** `profiles_parsed.json` (committed cache), `recommendations.json` (all 50 profiles, schema-exact), `evidence_appendix.json`, schema-validator test.
- **Effort:** 5–7h.
- **Exit criteria:** Output validates against the toolkit's sample schema field-for-field; P44 (wheelchair) triggers at least one abstention/exclusion with reason; P24 vs P35 produce a visibly divergent ranking including at least one shared hotel ranked oppositely; every score is reproducible from beliefs + weights by hand for one worked example.

### P7 — Narrative Layer + Citation Verifier
- **Objective:** LLM-generated recommendation cards and hotel autopsies, constrained to cite evidence IDs; deterministic verifier that rejects any card citing a nonexistent ID or mismatched polarity.
- **Why:** Converts posteriors into judge-readable English with a hallucination guarantee — a headline claim in the deck.
- **Dependencies:** P6.
- **Deliverables:** cached `narratives.json` (committed), verifier module + its test, regeneration script.
- **Effort:** 3–4h.
- **Exit criteria:** 100% of shipped narratives pass the verifier; deliberately corrupted card (bad ID, flipped polarity) is rejected by the verifier's test.

### P8 — UI (Streamlit, artifact-reader only)
- **Objective:** Four views: Hotel Autopsy, Trust Forensics, Traveler Match, JSON Export.
- **Why:** Demo vehicle. Built last-but-one because every view is a pure render of already-verified artifacts.
- **Dependencies:** P5–P7 artifacts. Page skeletons can be stubbed anytime.
- **Deliverables:** running app, loading in < 3s per view, demo-scene deep links (query params or sidebar presets for H084, H035, P24/P35, P44).
- **Effort:** 6–8h. **Timebox hard — build only what the demo script shows.**
- **Exit criteria:** The entire Phase-7 demo script can be clicked through without touching a terminal, offline.

### P9 — Submission Package
- **Objective:** Demo video (3–5 min), deck (6–8 slides), solution summary, README (setup, assumptions, limitations, future work), OneDrive folder with open permissions.
- **Why:** Judging weighs pitch clarity, video quality, and presentation as first-class criteria. This is not paperwork; it is ~40% of the score surface.
- **Dependencies:** P8.
- **Deliverables:** everything the toolkit's Deliverables section names, plus the metrics report as an appendix.
- **Effort:** 6–8h (video always takes 2× the estimate; record scene-by-scene, not one take).
- **Exit criteria:** A stranger can follow the README to a running app; video watched start-to-finish by you at 1× with fresh eyes; OneDrive link opened in an incognito browser.

---

## 2. Module Decomposition

Twelve modules. Complexity: S/M/L. Priority: P0 (blocker) / P1 (core) / P2 (enhancer).

### M1 — `data_io` (loader & normalizer)
- **Purpose:** Single entry point for raw data; normalization; integrity checks.
- **Inputs:** `data/raw/hotel_reviews.json`, `data/raw/user_profiles.json`.
- **Outputs:** `reviews.parquet` (typed dates, categorical hotel/category/traveler fields, city parsed from hotel_name), `profiles_raw.json` passthrough.
- **Internal logic:** Load, validate field presence and types, parse dates, derive `city`, flag any duplicate review_ids, never mutate raw files.
- **Dependencies:** None.
- **Files:** `prism/data_io.py`; CLI `scripts/01_ingest.py`.
- **Public interface:** `load_reviews() → DataFrame`, `load_profiles() → list`.
- **Failure cases:** Malformed JSON; unexpected nulls; duplicate IDs; date parse failures.
- **Tests:** Row counts (50,000 / 50); 120 unique hotels; date range 2024-01-01→2025-12-31; traveler_type null rate ≈ 60%.
- **Complexity:** S. **Priority:** P0.

### M2 — `forensics` (oracle builder)
- **Purpose:** Enumerate template sentences; produce the human-verified oracle map; audit rating↔polarity consistency.
- **Inputs:** `reviews.parquet`.
- **Outputs:** `oracle_map.csv` (columns: sentence_text, role, aspect, polarity, notes), `evaluation/reports/forensics_audit.md`.
- **Internal logic:** Sentence segmentation on terminal punctuation; frequency inventory; programmatic first-pass labels; **mandatory human review of all ~87 rows**; audit cross-tab of per-review polarity sum vs rating.
- **Dependencies:** M1.
- **Files:** `prism/forensics.py`; CLI `scripts/02_forensics.py`.
- **Public interface:** `get_oracle() → dict[sentence → (role, aspect, polarity)]`, `split_sentences(text) → list`.
- **Failure cases:** Sentence splitter fooled by the em-dash/quote-heavy templates (validate: every review must split into 3–5 known sentences); a mislabeled oracle row silently corrupting everything downstream (mitigated by human pass + golden tests).
- **Tests:** Zero unmatched sentences corpus-wide; inventory size stable (~87); every review yields exactly 1 opener + 1 closer + 1–3 aspect sentences.
- **Complexity:** S–M (labeling care, not code). **Priority:** P0 — *the* keystone.

### M3 — `evidence` (extractor & store)
- **Purpose:** Materialize the canonical evidence-tuple table from either extraction backend.
- **Inputs:** `reviews.parquet` + a backend (oracle matcher or classifier).
- **Outputs:** `evidence.parquet` — schema in §7.
- **Internal logic:** Per review: split sentences → backend labels each → drop opener/closer → emit one row per aspect sentence carrying review metadata; stable `evidence_id` = review_id + sentence index.
- **Dependencies:** M2 (oracle path), M4 (classifier path).
- **Files:** `prism/evidence.py`; CLI `scripts/03_extract.py --backend oracle|model`.
- **Public interface:** `build_evidence(backend) → parquet path`; `get_evidence() → DataFrame` (the read API every downstream module uses).
- **Failure cases:** Backend disagreement creating drift between runs (record `source` and `backend_confidence` columns; downstream artifacts stamp which backend built them).
- **Tests:** Aspects-per-review distribution matches forensics; per-aspect totals match; referential integrity (every evidence row joins back to a review).
- **Complexity:** S. **Priority:** P0.

### M4 — `classifier` (general extraction backend)
- **Purpose:** The "general pipeline" claim: sentence-transformer embeddings + a light classification head over aspect×polarity (31 classes: 15 aspects × 2 polarities + non-aspect), interchangeable with the oracle.
- **Inputs:** Sentences; training labels from oracle.
- **Outputs:** Same label tuple as oracle, plus confidence; cached embedding matrix in `data/cache/`.
- **Internal logic:** Encode once, cache; nearest-centroid or logistic head; held-out split at sentence-occurrence level; threshold below which a sentence is labeled non-aspect.
- **Dependencies:** M2 (labels). Independent of M5–M9.
- **Files:** `prism/classifier.py`; CLI `scripts/04_train_eval.py`.
- **Public interface:** `classify(sentences) → list[(role, aspect, polarity, confidence)]` — *identical shape to oracle output*.
- **Failure cases:** Model download at demo time (pre-download, pin version, cache to repo-adjacent dir); paraphrase brittleness if judges ask "what about unseen phrasings" (prepared answer: it's an embedding classifier, demonstrate on 5 hand-written novel sentences in the eval report — cheap and very impressive).
- **Tests:** ≥99% agreement with oracle on held-out; the 5 novel hand-written sentences classify sensibly.
- **Complexity:** M. **Priority:** P1 (downstream never blocks on it; the *metric* it produces is P0 for the deck).

### M5 — `credibility`
- **Purpose:** Per-review evidence weights; per-hotel trust flags.
- **Inputs:** `evidence.parquet`, `reviews.parquet`.
- **Outputs:** `trust_flags.parquet`; `cred_weight` column merged into evidence.
- **Internal logic:** Per hotel: two-sample comparison of verified vs unverified ratings with a significance test; flagged hotels get unverified evidence down-weighted (single configurable discount); base discount for unverified everywhere; weight floor so no evidence is fully erased. All thresholds in `config.py`.
- **Dependencies:** M3.
- **Files:** `prism/credibility.py`; CLI `scripts/05_credibility.py`.
- **Public interface:** `get_trust_flags() → DataFrame`, weights travel inside evidence.
- **Failure cases:** Small-sample hotels producing spurious flags (minimum-n guard); flag polarity confusion (inflated vs deflated — keep signed gap, test both directions).
- **Tests:** Golden: H074/H035/H118/H080 flagged inflated; H084 signed the other way; ≥80 of 120 hotels unflagged.
- **Complexity:** S–M. **Priority:** P1.

### M6 — `beliefs` (belief engine)
- **Purpose:** The core intelligence: posterior belief per hotel×aspect over time; changepoints; seasonality; forecasts.
- **Inputs:** Weighted `evidence.parquet`.
- **Outputs:** `beliefs.parquet`, `events.parquet`, `seasonality.parquet` (schemas in §7).
- **Internal logic (conceptual, per hotel×aspect):** aggregate weighted positive/negative evidence on a monthly grid → exponential time-decay of prior counts → Beta posterior per month with mean and interval → changepoint scan on the monthly series with significance threshold → regime segmentation (posteriors reset at changepoints) → month-of-year effect estimation on rating residuals with significance gate → linear-trend forecast for one quarter ahead with widening interval. Every constant (decay half-life, min evidence, thresholds) lives in `config.py` with a rationale comment.
- **Dependencies:** M5 (weights); runnable early on unweighted evidence.
- **Files:** `prism/beliefs.py`; CLI `scripts/06_beliefs.py`.
- **Public interface:** `belief_at(hotel, aspect, month) → (mean, low, high, n_eff, regime)`; `get_events()`, `get_seasonality()` readers.
- **Failure cases:** **Highest-risk module.** Changepoint false positives (tune on golden hotels, then verify low fire-rate corpus-wide); seasonality hallucinated from noise (significance gate + "no effect" as the default outcome); sparse hotel×aspect cells (min-evidence rule → interval widens → feeds abstention rather than fabricating a mean); decay half-life dominating results (sensitivity check: run 3 half-lives, confirm top-5 stability, note in README).
- **Tests:** Golden temporal facts (H005/H084 decline, H036 improve, H035 seasonal); interval-width monotonicity vs evidence volume; regime reset actually changes post-changepoint means.
- **Complexity:** **L.** **Priority:** P0.

### M7 — `profiles` (parser)
- **Purpose:** Free-text profile → structured preference object via LLM, once, cached, human-reviewed.
- **Inputs:** `profiles_raw.json`.
- **Outputs:** `profiles_parsed.json` (committed): profile_id, archetype, desired_dims (subset of the 15 aspects), dim weights, hard constraints (accessibility / safety), budget tier → category prior.
- **Internal logic:** One LLM call per profile with a strict output-shape instruction; validation pass (dims must be from the known vocabulary, weights normalized); **manual read-through of all 50 parses** (they're short — 20 minutes, eliminates the whole LLM risk class).
- **Dependencies:** M1 only — **fully parallel to everything**.
- **Files:** `prism/profiles.py`; CLI `scripts/07_parse_profiles.py`.
- **Public interface:** `get_profile(profile_id) → PreferenceSpec`.
- **Failure cases:** LLM inventing dims outside vocabulary (validator rejects, re-prompt); archetype naming drifting from sample-output style (align to sample: e.g. `solo_female_culture`); API unavailability (cache is committed; regeneration is optional).
- **Tests:** All 50 parse and validate; P01's parse contains safety + local_culture + location_central (matches the toolkit's own sample); wheelchair profiles (P08/P20/P32/P44) carry accessibility as a *hard constraint*, not a weight.
- **Complexity:** S. **Priority:** P0 (mandated output depends on it).

### M8 — `decision` (scoring, ranking, abstention, contradictions)
- **Purpose:** Produce the mandated schema-exact top-5 per profile plus the reasoning annotations.
- **Inputs:** `beliefs.parquet`, `seasonality.parquet`, `events.parquet`, `trust_flags.parquet`, `profiles_parsed.json`, travel-month parameter (default: "now" = latest data month).
- **Outputs:** `recommendations.json` (schema-exact), `evidence_appendix.json` (per profile×hotel: contributing aspects, evidence_ids, confidence, conditions, contradiction notes, exclusions with reasons).
- **Internal logic:** Per profile: hard-constraint filter (insufficient-evidence on a must-have ⇒ exclude with reason) → utility = Σ dim-weight × posterior mean at travel month − λ × interval width → category prior from budget → attach conditions (significant seasonality ⇒ best/worst months; active decline regime ⇒ warning) → rank, take 5 → contradiction annotator: for surfaced aspects with mixed evidence, walk the 5-way taxonomy (temporal → seasonal → persona-valence → credibility → residual) using events/seasonality/trust artifacts, emit one plain-English resolution tag.
- **Dependencies:** M6, M7, M5.
- **Files:** `prism/decision.py`; CLI `scripts/08_recommend.py`.
- **Public interface:** `recommend(profile_id, month) → (schema_block, appendix_block)`.
- **Failure cases:** Schema drift from the toolkit sample (dedicated validator test comparing field names/types/nesting against the sample verbatim); ties and near-ties (deterministic tie-break: score, then evidence volume, then hotel_id — document it); every profile getting the same 5 crowd-pleaser hotels (diversity sanity check across the 50 outputs; if rankings collapse, λ or weights need retuning).
- **Tests:** Schema validation; golden persona tests (P24 vs P35 divergence with an oppositely-ranked shared hotel; P44 exclusion fires); one fully hand-verified worked example (recompute one hotel's score for one profile manually and match).
- **Complexity:** M–L. **Priority:** P0.

### M9 — `narrative` (explanations + verifier)
- **Purpose:** Judge-readable cards with a hallucination guarantee.
- **Inputs:** `recommendations.json` + `evidence_appendix.json` + evidence store.
- **Outputs:** `narratives.json` (committed cache), verifier report.
- **Internal logic:** Per card: LLM prompt containing ONLY the evidence rows it may cite, instructed to tag each claim with evidence_ids → deterministic verifier: every cited id exists, belongs to the right hotel, and its polarity matches the claim's sentiment direction → failed cards regenerate (max 2 attempts) or fall back to a structured non-LLM rendering of the same facts (the fallback renderer is the safety net that makes this module un-blockable).
- **Dependencies:** M8.
- **Files:** `prism/narrative.py`; CLI `scripts/09_narratives.py`.
- **Public interface:** `get_narrative(profile_id, hotel_id) → verified card`.
- **Failure cases:** Verifier too lax (test with deliberately corrupted cards); LLM cost/time (only ~50 profiles × top-5 ≈ 250 cards, batched once).
- **Tests:** 100% shipped cards pass verification; corrupted-card fixtures rejected.
- **Complexity:** M. **Priority:** P1 (fallback renderer makes cutting the LLM part survivable).

### M10 — `app` (Streamlit)
- **Purpose:** Demo vehicle: four artifact-reading pages.
- **Inputs:** All processed artifacts. Nothing else.
- **Outputs:** Running app with preset deep links for every demo scene.
- **Internal logic:** Page 1 *Hotel Autopsy* — hotel picker, belief timeline with changepoint markers and interval bands, seasonal calendar strip, contributing-review drawer. Page 2 *Trust Forensics* — flagged-hotel table, verified-vs-unverified comparison chart per hotel. Page 3 *Traveler Match* — profile picker, parsed-preference display, top-5 cards with fit score + confidence badge + conditions + evidence drawer + exclusions ("why not") section. Page 4 *Output* — schema JSON viewer + download.
- **Dependencies:** M6–M9 artifacts.
- **Files:** `app/Home.py`, `app/pages/…`, `app/render.py` (shared card/chart renderers).
- **Failure cases:** Slow loads (parquet + cached readers; test cold start); chart clutter (build exactly the demo scenes, nothing else); last-minute layout fiddling (freeze UI 24h before recording).
- **Tests:** Manual click-through of the full demo script offline; cold-start < 3s per page.
- **Complexity:** M. **Priority:** P1 (notebook fallback exists per strategy §20).

### M11 — `evaluation` (harness & reports)
- **Purpose:** Every number quoted in the deck is generated by a script, reproducibly.
- **Inputs:** Oracle, classifier, beliefs, golden-fact registry.
- **Outputs:** `classifier_metrics.json` + confusion figure, `golden_tests` results, forensics audit, sensitivity note (decay half-life).
- **Internal logic:** Thin runners around M2–M8 outputs; golden-fact registry is a small declarative file listing every planted fact and the assertion that detects it.
- **Dependencies:** Everything it audits.
- **Files:** `evaluation/harness.py`, `evaluation/golden_facts.py`, `evaluation/reports/`.
- **Failure cases:** Quoting a stale metric in the deck (regenerate reports as the final pre-submission step; deck cites report values only).
- **Tests:** It *is* tests.
- **Complexity:** S–M. **Priority:** P0 for classifier metrics + goldens; P2 for extras.

### M12 — `pipeline` (orchestrator & config)
- **Purpose:** One command rebuilds the world; one file holds every constant.
- **Inputs/Outputs:** Runs scripts 01→09 in order, skipping stages whose artifacts are current.
- **Files:** `scripts/build_all.py` (or Makefile), `prism/config.py`.
- **Failure cases:** Hidden constants scattered in modules (rule: any threshold used twice or tuned once moves to config).
- **Tests:** Clean-checkout full rebuild completes and golden tests pass.
- **Complexity:** S. **Priority:** P1.

---

## 3. Repository Structure

```
prism/
├── README.md                  ← setup, assumptions, limitations, future work (mandated deliverable)
├── requirements.txt           ← pinned; reproducibility is a judged criterion
├── prism/                     ← the library: all domain logic, importable, UI-free
│   ├── config.py              ← every threshold/constant, single source of truth
│   ├── data_io.py             ├── forensics.py
│   ├── evidence.py            ├── classifier.py
│   ├── credibility.py         ├── beliefs.py
│   ├── profiles.py            ├── decision.py
│   └── narrative.py
├── scripts/                   ← numbered CLI stages = the pipeline, readable as a table of contents
│   ├── 01_ingest.py … 09_narratives.py
│   └── build_all.py
├── data/
│   ├── raw/                   ← original JSON, never modified (integrity + honest provenance)
│   ├── processed/             ← parquet/JSON artifacts, fully regenerable
│   └── cache/                 ← embeddings, LLM outputs (committed: demo works offline)
├── evaluation/                ← the rigor pillar gets its own top-level home (judges look here)
│   ├── harness.py, golden_facts.py
│   └── reports/               ← metrics.json, confusion figures, forensics audit, sensitivity note
├── app/                       ← Streamlit only; imports prism/, computes nothing
│   ├── Home.py, render.py
│   └── pages/ (1_Hotel_Autopsy, 2_Trust_Forensics, 3_Traveler_Match, 4_Output)
├── tests/                     ← pytest: unit per module + integration goldens
├── outputs/                   ← recommendations.json, evidence_appendix.json (the mandated artifact, easy to find)
├── docs/                      ← interfaces.md, deck source, solution summary
├── demo/                      ← demo_script.md, scene checklist, recorded clips
└── notebooks/                 ← exploration + the fallback demo notebook (strategy §20)
```

Why this shape: **library / pipeline / app separation** means the notebook fallback and Streamlit share the exact same verified logic; **numbered scripts** make the architecture self-documenting for judges reading the repo; **evaluation/ and outputs/ at top level** put the two things judges will grep for — rigor and the mandated schema output — one click from the README.

---

## 4. Build Order (optimized for fast validation, not architectural neatness)

1. **M1 ingest** — nothing exists without it. *30 min of code, validates the data contract.*
2. **M2 forensics/oracle** — the keystone. Validates the entire strategic premise on Day 1 morning: if template coverage weren't 100%, every plan changes (it is; you've verified it).
3. **M3 evidence (oracle backend)** — the substrate exists by Day 1 afternoon. Every downstream module can now start against the real, final schema. *This is the single most important ordering decision: downstream never waits for ML.*
4. **M7 profile parsing** — 2 hours, zero dependencies beyond raw data, and it de-risks the LLM entirely while you still have days of slack. Do it early precisely because it involves an external service.
5. **M5 credibility** — small, independent, produces demo scene 2, and M6 wants its weights.
6. **M6 beliefs** — the long pole. Start it the moment credibility lands; run first on golden hotels (H005, H035, H084, H036) before the full 120×15 sweep, so tuning iterations take seconds not minutes.
7. **M8 decision** — turns beliefs into the mandated output. Schema validator written *before* the module (test-first, because schema compliance is binary pass/fail with the judges).
8. **M4 classifier + M11 eval** — deliberately *after* the core chain works end-to-end on oracle evidence. It's a swap-in upgrade with a one-command rebuild, not a dependency. If the week goes badly, PRISM still exists without it (you lose one deck slide, not the product).
9. **M9 narratives** — needs final recommendations; fallback renderer first, LLM polish second.
10. **M10 UI** — pure rendering of verified artifacts; building it earlier means rebuilding it every time an artifact schema evolves.
11. **M12 orchestrator + final eval reports** — continuous, formalized at the end.

Risk logic: the two failure classes that kill hackathon projects are (a) discovering a foundational assumption is wrong on day 5, and (b) an external dependency breaking at demo time. This order tests every foundational assumption in the first 36 hours (template coverage, evidence schema, LLM parses, golden temporal facts) and moves every external dependency (model download, LLM API) into cached, committed artifacts by mid-week.

---

## 5. Milestones

**M-A "The corpus is decoded" (end Day 1).** Outputs: reviews.parquet, oracle_map.csv, evidence.parquet, forensics audit. Verify: 100% sentence coverage; aspects-per-review distribution matches; rating↔polarity cross-tab reproduced. Already working: full evidence substrate. Artifacts: 3 parquet/csv + audit report.

**M-B "PRISM has beliefs" (end Day 3).** Outputs: trust_flags, beliefs, events, seasonality parquet; profiles_parsed.json. Verify: all golden tests green (temporal, seasonal, trust); interval-width sanity; 50/50 profiles validated. Already working: you can query any hotel×aspect×month belief and every demo *fact* exists in data. Can demo: hotel autopsy plots from a notebook.

**M-C "The mandated output exists" (end Day 4).** Outputs: recommendations.json + evidence_appendix.json for all 50 profiles. Verify: schema validator green; P24/P35/P44 golden persona tests green; one hand-recomputed worked example matches. Already working: the submission's core artifact is DONE with 3 days of buffer. **This is the psychological safety milestone — after M-C you cannot fail to submit something strong.**

**M-D "The general pipeline is proven" (Day 5 midday).** Outputs: classifier_metrics.json (≥99% vs oracle), rebuilt evidence from classifier, downstream re-run confirming top-5 stability. Verify: eval report + diff between oracle-built and classifier-built recommendations is negligible. Artifacts: the deck's headline metric.

**M-E "Demo-able product" (end Day 6).** Outputs: 4-page Streamlit app + verified narratives, offline-capable. Verify: full demo-script click-through, cold start, WiFi off. Can demo: everything.

**M-F "Submission frozen" (Day 7).** Outputs: video, deck, solution summary, README, OneDrive link. Verify: incognito-browser link test; fresh-clone README test; deck numbers match evaluation/reports.

---

## 6. Validation Plan (per module)

| Module | Works when… | Sanity checks | Edge cases to test | Metrics/visuals | Tests |
|---|---|---|---|---|---|
| data_io | Counts & types match known profile | 50k/120/50; date range; 60% null traveler_type | duplicate ids; unparseable date | — | unit: schema assertions |
| forensics | 100% sentence coverage | inventory ≈ 87; 3–5 sentences/review | em-dash/quote splitting; identical sentence in 2 roles (shouldn't exist — assert) | coverage %; rating↔polarity cross-tab | unit: splitter on 10 tricky reviews; integration: corpus coverage |
| evidence | Distributions match forensics | per-aspect totals; 1–3 aspects/review | review with all-negative sentences → low rating | evidence rows ≈ 85k | integration: joins, counts |
| classifier | ≥99% held-out agreement w/ oracle | confusion matrix near-diagonal | 5 novel hand-written sentences; empty/garbage string | accuracy, per-aspect P/R; confusion figure | eval harness IS the test |
| credibility | Goldens flag correctly | ~2/3 of hotels unflagged; gaps signed both ways | hotel w/ <15 unverified (must not flag) | gap distribution histogram | golden: H074/H035/H118/H080 in, H084 inverse |
| beliefs | Golden temporal facts detected | most hotels have NO changepoint & NO seasonality (FP guard); intervals narrow with n | 100-review hotel vs 1,084; aspect w/ 3 mentions (wide interval, no crash) | belief timeline plots for 4 golden hotels; corpus changepoint fire-rate | golden facts + interval monotonicity |
| profiles | 50/50 validate against vocab | P01 matches toolkit sample dims | wheelchair profiles → hard constraint not weight | — | unit: validator; golden: P01, P44 |
| decision | Schema validator green + persona goldens | 50 top-5 lists show diversity (not one global top-5); scores in a sane range | profile whose must-have has thin evidence → exclusion w/ reason; tie-break determinism | ranking-diversity table | schema test (test-first); golden personas; worked example |
| narrative | 100% cards pass verifier | cards cite ≥1 evidence id each | corrupted-id and flipped-polarity fixtures rejected | verifier pass-rate | unit: verifier fixtures |
| app | Demo script click-through offline | cold start <3s | missing artifact → readable error, not stacktrace | — | manual checklist in demo/ |
| pipeline | Clean-checkout rebuild green | stage skipping works | partial artifacts deleted mid-chain | wall-clock per stage | CI-style full run |

---

## 7. Data Flow & Stage Schemas

**Raw JSON → [01 ingest] → `reviews.parquet`**
- In: toolkit JSON (review_id, hotel_id, hotel_name, hotel_category, rating, review_date, review_text, verified, traveler_type?).
- Out columns: all of the above typed + `city`, `year_month`. Storage: parquet (typed, fast, columnar — reload in ms).

**reviews → [02 forensics] → `oracle_map.csv`**
- Out columns: `sentence_text, role{opener|closer|aspect}, aspect{15 values|claim_gap|null}, polarity{+1,-1,0}, notes`. Storage: CSV — it's small and must be human-editable/reviewable.

**reviews + oracle/classifier → [03 extract] → `evidence.parquet`**
- Out columns: `evidence_id, review_id, hotel_id, sentence_idx, sentence_text, aspect, polarity, review_date, year_month, verified, traveler_type, traveler_type_imputed?, source{oracle|model}, backend_confidence`. One row per aspect sentence (~85k rows).

**evidence → [05 credibility] → `trust_flags.parquet` + evidence gains `cred_weight`**
- trust_flags columns: `hotel_id, n_verified, n_unverified, rating_gap_signed, p_value, flag{inflated|deflated|clean}`.

**weighted evidence → [06 beliefs] → three artifacts**
- `beliefs.parquet`: `hotel_id, aspect, year_month, pos_w, neg_w, post_mean, ci_low, ci_high, n_eff, regime_id, forecast_mean?, forecast_low?, forecast_high?`.
- `events.parquet`: `hotel_id, aspect|overall, event_type{changepoint|trend}, at_month, direction, magnitude, p_value`.
- `seasonality.parquet`: `hotel_id, aspect|overall, month_of_year, effect, p_value, significant`.

**profiles_raw → [07 parse] → `profiles_parsed.json`**
- Per profile: `profile_id, archetype, desired_dims[], weights{aspect→float, normalized}, hard_constraints[], category_prior, source_text`. Storage: JSON — human-reviewable, committed.

**beliefs + seasonality + events + trust + profiles → [08 decide] → `outputs/recommendations.json` + `outputs/evidence_appendix.json`**
- recommendations.json: **exactly** the toolkit sample schema (`profile_id, archetype, desired_dims, top_hotels[{rank, hotel_id, hotel_name, hotel_category, score}]`) — nothing extra inside this structure; all richness lives in the appendix keyed by `(profile_id, hotel_id)`: `fit_components{aspect→contribution}, confidence, conditions[], contradiction_notes[], evidence_ids[], exclusions[{hotel_id, reason}]`.

**recommendations + appendix + evidence → [09 narrate] → `data/cache/narratives.json`**
- Per card: `profile_id, hotel_id, text, cited_evidence_ids[], verified{bool}, generator{llm|fallback}`.

**all artifacts → [app] → screens.** No new data created.

---

## 8. Interfaces (decoupling contracts)

1. **Extraction backend contract:** anything exposing `classify(sentences) → (role, aspect, polarity, confidence)` can build evidence. Oracle and classifier both satisfy it; downstream sees only `evidence.parquet`. *No module besides evidence.py may touch review_text.*
2. **Evidence contract:** downstream modules consume evidence via a single reader function, never by re-parsing text. `cred_weight` is part of this contract once M5 lands (default 1.0 before).
3. **Belief query contract:** decision and app query beliefs only through `belief_at(hotel, aspect, month)` and the events/seasonality readers — they never recompute posteriors. This is what lets you retune M6 without touching M8/M10.
4. **PreferenceSpec contract:** decision consumes parsed profiles as a frozen structure (dims from the 15-aspect vocabulary only). The LLM lives entirely behind this wall.
5. **Recommendation contract:** the schema block is sacred (validator-enforced, matches toolkit sample); everything else goes in the appendix. UI and narrative read both; neither reads beliefs directly for card content — cards render appendix fields, guaranteeing UI text and JSON output can never disagree.
6. **Narrative contract:** narratives reference evidence_ids only; the verifier enforces it; app renders only verified cards (or fallback renders).
7. **Config contract:** all tunables in `prism/config.py`; modules import constants, never define them.

Coupling rule of thumb: *artifacts are the interfaces.* Any two modules communicate through a parquet/JSON file with a documented schema in `docs/interfaces.md` — which means any module can be rewritten, retuned, or cut without editing another module's code.

---

## 9. Development Checkpoints

**CP1 — end Day 1.** Should work: ingest, oracle, evidence (oracle-backed), forensics audit. Should NOT exist yet: classifier, beliefs, UI (resist the urge to plot). Demoable: "we decoded the corpus" notebook. Risks remaining: belief-engine tuning (biggest), everything else is de-risked schemas.

**CP2 — end Day 2.** Should work: profiles parsed & validated (LLM risk retired), credibility layer with golden flags green, belief engine running on the 4 golden hotels. Should NOT exist: full-corpus belief sweep tuning, UI. Demoable: trust-forensics table + one hotel-autopsy plot. Risks: changepoint/seasonality thresholds.

**CP3 — end Day 3 (= Milestone M-B).** Should work: full belief sweep, all golden tests green. Should NOT exist: UI beyond stubs. Demoable: every demo *fact* (H084 collapse, H035 seasonality, H080 inflation) provable from a notebook. Risks: decision-layer diversity/tuning.

**CP4 — end Day 4 (= M-C).** Should work: schema-exact recommendations for all 50 profiles + appendix + persona goldens. Should NOT exist: narratives, classifier. Demoable: the mandated deliverable itself. Risks: only polish-class risks remain. **If you are behind at CP4, activate scope cuts (§11) immediately — do not negotiate with yourself.**
 
**CP5 — end Day 5 (= M-D).** Should work: classifier + eval report + oracle↔classifier diff; narrative fallback renderer; UI pages 1–2. Demoable: hotel autopsy + trust forensics in Streamlit. Risks: video production time (always underestimated).

**CP6 — end Day 6 (= M-E).** Should work: full app offline, verified narratives, demo click-through rehearsed twice. Should NOT exist: any uncommitted tuning ideas — **feature freeze at CP6.** Demoable: everything. Risks: recording quality, submission logistics.

**CP7 — Day 7 (= M-F).** Video recorded scene-by-scene, deck done, README tested from fresh clone, OneDrive link tested incognito, submitted. Nothing new built today by design.

---

## 10. Risk Management

**Implementation risks**
- *Belief engine tuning spiral* (highest overall): changepoint/seasonality thresholds could eat two days. Mitigation: tune on 4 golden hotels first (seconds per iteration); accept "good on goldens + low false-positive rate corpus-wide" and stop; constants in config with a sensitivity note instead of endless retuning.
- *Schema non-compliance*: binary fail with judges. Mitigation: validator test written before M8, run in every build.
- *Oracle mislabeling* (silent corruption): one wrong row in oracle_map poisons everything. Mitigation: mandatory human pass over all ~87 rows + golden rating-consistency audit that would catch systematic polarity errors.

**Technical risks**
- *LLM API unavailable/slow at crunch time*: Mitigation: profile parses done Day 2 and committed; narratives cached Day 5–6; fallback renderer means zero LLM calls are strictly required after Day 2.
- *Model download/version drift for sentence-transformers*: pin version, cache embeddings to data/cache Day 4, never download during demo week's back half.
- *Performance* (50k reviews): everything is batch + parquet; the only heavy step (embedding 87 unique sentences… and optionally 50k occurrences) is cached. No risk if caching discipline holds.

**Time risks**
- *UI polish black hole*: Mitigation: UI built only from the demo script, feature-frozen at CP6; strategy's notebook fallback stands ready.
- *Video production*: always 2× estimate. Mitigation: record scene-by-scene clips matching demo/demo_script.md; assemble; never single-take.
- *Behind at CP4*: pre-committed cut order in §11 — decided now, while calm, not at 1am Day 6.

**Demo risks**
- *Live failure*: eliminated by design — app reads committed artifacts, offline-capable, and the deliverable is a *recorded* video anyway. Record early, re-record if time allows.
- *"Isn't this overfit to synthetic data?" judge question*: prepared answer + eval-report section: general classifier, novel-sentence demo, forensics framed as validation oracle.
- *"Where's the AI?" perception risk* (system is deliberately deterministic-heavy): deck slide "we used LLMs in exactly two places, and here's why" turns it into a strength; narratives + profile parsing are visibly LLM-powered in the demo.
- *Confidence intervals confusing non-ML judges*: every interval rendered with a plain-English badge ("high confidence — 214 reviews" / "insufficient evidence — 3 mentions"); rehearse the P44 refusal narration.

---

## 11. Scope Control

**Must Build (the product fails without these):**
ingest · oracle · evidence store · credibility flags · belief posteriors with time decay · changepoints + seasonality (golden hotels minimum) · profile parsing · decision engine with hard constraints + abstention · schema-exact recommendations.json + appendix · golden test suite · demo video + deck + README.

**Should Build (each earns real judge points; build in this order):**
classifier + eval harness (the 99% headline) · narrative LLM cards + verifier · Streamlit 4 pages · contradiction annotator (5-way taxonomy) · trust-forensics visualization.

**Nice to Have:**
next-quarter forecasts · traveler_type imputation · novel-sentence generalization demo · seasonal "best month to book" calendar view · decay-half-life sensitivity note.

**Cut First if Behind (reverse order of demo value):**
1. traveler_type imputation → 2. forecasts → 3. semantic free-text search (already a stretch in strategy) → 4. narrative LLM (keep fallback renderer) → 5. Streamlit pages 4→3→2 (notebook fallback per strategy §20) → 6. classifier (keep oracle path; lose one deck slide — last resort because it costs the rigor headline).

**Never Build (pre-committed refusals):**
chatbot interface · live LLM calls in the demo path · vector database / RAG stack (strategy explicitly avoids; evidence retrieval is exact) · authentication, deployment, docker, CI · multi-city trip planning · real-time data ingestion · any UI view not in the demo script · hyperparameter search beyond the sensitivity note.

---

## 12. Parallelization, Bottlenecks, Critical Path

**Critical path (serial, ~60% of total effort):**
M1 ingest → M2 oracle → M3 evidence → M6 beliefs → M8 decision → M10 app → M-F submission package.

**Parallel tracks (schedule into gaps on the critical path):**
- M7 profile parsing: independent after M1 — do Day 2 morning.
- M5 credibility: independent after M3 — Day 2, feeds M6 but M6 can start unweighted.
- M4 classifier + M11 eval: independent after M2 — Day 5, or any idle block; touches nothing downstream until the deliberate swap-and-diff.
- M9 narratives fallback renderer: can be written against the appendix schema before M8 finishes tuning.
- Deck skeleton + demo script: write demo/demo_script.md on Day 3 (the moment golden facts are proven) — it then *drives* UI scope, and slides fill in as reports land.

**Bottlenecks:**
- M6 beliefs is the throughput bottleneck (longest single module, feeds everything demo-worthy). Protect it: schedule Days 2–3, no other heavy work concurrent, golden-hotel-first tuning loop.
- You are the second bottleneck (solo): never run two "thinking-heavy" modules in the same block; pair one hard module (beliefs) with one mechanical task (deck skeleton, README sections) per day.

---

## 13. Master Checklist (Day 1 → Submission)

**Day 1 — Decode the corpus**
- [ ] Repo scaffold per §3; venv; pinned requirements; git init + first commit
- [ ] Copy raw JSON to data/raw; smoke-load script prints 50000/120/50
- [ ] Ingest → reviews.parquet; unit tests (counts, dates, nulls) green
- [ ] Sentence splitter validated on em-dash/quote templates
- [ ] Template inventory generated; **hand-verify all ~87 oracle rows**
- [ ] Rating↔polarity audit reproduced and saved to evaluation/reports
- [ ] evidence.parquet built (oracle backend); distribution checks green
- [ ] docs/interfaces.md started with evidence schema
- [ ] Commit: "M-A: corpus decoded"

**Day 2 — Retire external risk; start the heart**
- [ ] Profile-parse prompt written; 50 profiles parsed via LLM; validator green
- [ ] **Manually read all 50 parses**; fix; commit cache (LLM risk retired)
- [ ] Golden check: P01 dims match toolkit sample; P08/P20/P32/P44 → hard constraint
- [ ] Credibility: gap tests implemented; golden flags green (H074/H035/H118/H080; H084 inverse)
- [ ] cred_weight merged into evidence; config constants documented
- [ ] Beliefs: monthly aggregation + decayed Beta posterior working on H005/H035/H084/H036
- [ ] Commit: "CP2"

**Day 3 — Prove every demo fact**
- [ ] Changepoint detection tuned on golden hotels; corpus fire-rate sanity-checked
- [ ] Seasonality with significance gate; H035 detected; majority of hotels show none
- [ ] Full 120-hotel × 15-aspect sweep → beliefs/events/seasonality parquet
- [ ] Golden temporal tests green; interval-width sanity plot saved
- [ ] Write demo/demo_script.md scene-by-scene (drives all remaining scope)
- [ ] Deck skeleton (6–8 slide titles) in docs/
- [ ] Commit: "M-B: PRISM has beliefs"

**Day 4 — The mandated output**
- [ ] Schema validator test written FIRST (against toolkit sample, field-for-field)
- [ ] Decision engine: utility scoring + hard-constraint filter + abstention
- [ ] Conditions attached (seasonal best-months; decline warnings)
- [ ] Contradiction annotator over the 5-way taxonomy
- [ ] recommendations.json + evidence_appendix.json for all 50 profiles; validator green
- [ ] Persona goldens green (P24/P35 divergence; P44 exclusion fires)
- [ ] One worked example hand-recomputed and matched; ranking-diversity check
- [ ] Commit: "M-C: mandated output exists" — **safety milestone**

**Day 5 — Rigor headline + narrative layer**
- [ ] Classifier trained on oracle labels; held-out eval ≥99%; confusion figure saved
- [ ] 5 novel hand-written sentences classified sensibly (generalization exhibit)
- [ ] Evidence rebuilt from classifier; downstream re-run; top-5 diff ≈ nil; diff report saved
- [ ] (If time) traveler_type imputation + its metric
- [ ] Narrative fallback renderer working; LLM cards generated + citation verifier 100% pass
- [ ] Corrupted-card fixtures rejected by verifier test
- [ ] Streamlit pages 1–2 (Hotel Autopsy, Trust Forensics) rendering artifacts
- [ ] Commit: "M-D: general pipeline proven"

**Day 6 — Demo-able product; feature freeze**
- [ ] Streamlit pages 3–4 (Traveler Match with evidence drawers + exclusions; JSON export)
- [ ] Demo preset deep-links for H084, H035, trust list, P24/P35, P44
- [ ] Full offline click-through of demo script ×2; cold-start timing OK
- [ ] build_all.py clean-checkout rebuild green; all tests green
- [ ] **FEATURE FREEZE.** Rehearse demo narration twice against the script
- [ ] Commit + tag: "M-E: demo-able"

**Day 7 — Package and submit**
- [ ] Regenerate all evaluation reports; deck quotes only report values
- [ ] Record video scene-by-scene (hook → H084 autopsy → H035 seasonality → trust forensics → P24/P35 flip → P44 refusal → schema JSON + 99% slide → close); assemble; watch at 1×
- [ ] Finish deck (6–8 slides incl. architecture diagram + "LLMs in exactly two places" slide)
- [ ] Solution summary (problem, user, solution, impact) — one page
- [ ] README: setup (tested from fresh clone), assumptions, limitations, future work
- [ ] outputs/, evaluation/reports/, video, deck, summary → OneDrive; permissions "Everyone can view"
- [ ] Open link in incognito browser; verify every file downloads
- [ ] Email link to careers@expediagroup.com; confirm sent
- [ ] Buffer: nothing scheduled — this slack is the plan working, not spare time to add features

---

*Final note from the tech lead: the plan front-loads truth (Day 1 proves the strategy's premise), retires external risk early (Day 2), reaches the mandated deliverable with three days of slack (Day 4), and spends the back half converting verified facts into judge-visible polish. Follow the checklist; when in doubt, consult §11 and cut — the score lives in the demo scenes and the rigor artifacts, not in feature count.*

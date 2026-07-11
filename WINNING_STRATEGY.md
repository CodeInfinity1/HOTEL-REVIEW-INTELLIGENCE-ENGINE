# Expedia Hotel Review Intelligence Engine — Winning Strategy

*Prepared from full analysis of the toolkit, 50,000 hotel reviews, and 50 user profiles.*

---

## Phase 0 — What the data forensics actually revealed (read this first)

Before any strategy, here is what a deep pass over the datasets found. **This changes everything**, because the dataset is synthetic with planted, recoverable structure:

1. **The entire review corpus is built from exactly 87 template sentences.** Every review = 1 opener + 1–3 aspect sentences + 1 closer. Every aspect sentence maps cleanly to one of **15 aspects** (cleanliness, staff service, luxury, WiFi/work, spa, nightlife, culture/authenticity, location centrality, safety, quiet, family, food, value, accessibility, beach) with unambiguous polarity.
2. **Ratings are deterministically generated from the text.** Polarity sum ≤ −1 → rating 1–2; sum = 0 → mostly 3; sum ≥ +1 → 4–5. Zero contradictions between text and rating in 50,000 reviews. The "ground truth" of the whole dataset lives in the sentences.
3. **120 hotels, each with a distinct latent aspect signature** (positive-share per aspect ranges from 0.0 to 1.0 across hotels). With 100–1,084 reviews per hotel, these signatures are recoverable with tight confidence intervals.
4. **Planted temporal drift**: e.g., H005 (The Royal Solana, Rome) declines from 3.62 → 2.92 average over 8 quarters; H036 (Hotel Heights, Bangkok) climbs 3.89 → 4.36. ~15 hotels have strong monotonic trends.
5. **Planted seasonality**: e.g., H035 (Casa Heights, San Francisco) swings **1.82 stars** between its best month (April) and worst (January). At least 10 hotels have >1.1-star seasonal spreads.
6. **Planted review-credibility signal**: `verified` is False for 18% of reviews, and for specific hotels (H074, H035, H118, H080…) unverified reviews average **+0.26 to +0.38 stars higher** than verified ones — synthetic "review inflation." For others (H084) unverified reviews are *harsher*.
7. **Planted expectation-gap sentences**: "The beach was a 20-minute drive away, not 'on the beach' as advertised", "Called itself five-star but the service felt distinctly mid-range" — marketing-claim-vs-reality signals.
8. **Planted persona-valence contradictions**: the same physical trait generates opposite-polarity reviews — "Dead quiet at night with nothing to do" (negative, nightlife seeker) vs "Slept beautifully — very quiet" (positive, rest seeker). A hotel isn't good or bad; it's good *for someone*.
9. **`traveler_type` is missing for 60% of reviews** — an explicit imputation opportunity.
10. **Profiles are ~13 archetypes × ~4 paraphrased variants**, and the sample output schema (`profile_id`, `archetype`, `desired_dims`, `top_hotels[5]` with rank/id/name/category/score) tells you the organizers *generated* profiles from archetype + desired-dimension configs and expect you to recover them.

**The strategic implication:** the challenge secretly contains its own answer key. Whoever recognizes that the corpus is a generator with latent hotel-aspect-time states — and builds a system that provably recovers those states — can demonstrate *measurable correctness*, which no LLM-summarizer team can.

**The strategic trap:** building on exact string-matching looks like overfitting to synthetic data. The winning move is to build a **general pipeline** (embedding-based aspect classification, statistical temporal inference) and use the recovered generator structure as an **internal evaluation oracle**: "our aspect extraction scores 99%+ against reconstructed ground truth." You get generality *and* provable accuracy.

---

## Phase 1 — Reverse-engineering the judges

Judging dimensions (from the toolkit): problem understanding & relevance · AI/data/reasoning approach · solution design & architecture · innovation & differentiation · prototype/demo evidence · pitch clarity & storytelling · demo video quality · presentation quality.

**What judges will see 50 times (instant genericity):**
- Streamlit app + sentiment pie charts + word clouds
- "We embedded reviews with sentence-transformers, stored in FAISS/Chroma, and RAG-chat over them"
- GPT/Llama summarizing each hotel's reviews into pros/cons
- A top-5 list with no explanation of *why* those five, no uncertainty, no time-awareness
- Line chart of average monthly rating (which is flat globally — teams that plot only the global trend will "find nothing")
- A chatbot as the entire product

**What judges actually care about (they're Expedia engineers/PMs):**
- *Does this person understand that reviews are noisy, gameable, stale evidence — not truth?* Review trust, freshness, and personalization are literally Expedia's production problems.
- *Is the AI doing reasoning, or paraphrasing?* "Actionable outputs instead of generic summaries" is written verbatim in the toolkit.
- *Did they handle the hard parts named in the brief* — temporal drift, contradictions, evidence-based outputs, the required output schema? (FAQ 6 says each recommendation "should follow the defined output schema, including all required fields" — many participants will skip this and lose points on validation.)
- *Can the participant defend every number on screen?* Provenance and confidence read as engineering maturity.

**What makes a project memorable after 50 demos:**
- A **falsifiable claim demonstrated live**: "This hotel's 3.8★ average is hiding a collapse — here's the changepoint, here are the 14 reviews that prove it, and here's why our system stopped recommending it in March 2025."
- A **refusal**: a system that says "insufficient evidence to assess accessibility here (3 mentions, wide interval) — not recommending for a wheelchair user" is something judges essentially never see and instantly respect.
- **Measured accuracy**: any team that shows an evaluation number for their own NLP pipeline is in the top 5% on rigor alone.

---

## Phase 2 — The data as a product (full inventory)

**Explicit information:** review id/date/rating/text, hotel id/name/city/category, verified flag, partial traveler_type; 50 free-text user profiles.

**Latent/inferrable information and who will miss it:**

| Signal | How to recover | % of teams who'll find it |
|---|---|---|
| 15-aspect hotel signature with exact polarity | Sentence-level classification (templates make it near-perfect) | ~40% partially, ~5% cleanly |
| Rating = f(text polarity) → dataset has an answer key | Polarity-sum vs rating cross-tab | <5% |
| Per-hotel temporal drift + changepoints | Slope tests / CUSUM per hotel (global trend is flat — a decoy) | ~20% |
| Per-hotel seasonality (month effects up to 1.8★) | Month-of-year deviation tests per hotel | ~15% |
| Unverified-review inflation per hotel | Verified-vs-unverified rating gap with significance test | <10% |
| Expectation-gap / false-advertising sentences | Dedicated claim-vs-reality aspect class | <5% |
| Persona-valence contradictions (quiet ↔ nightlife duality) | Cross-aspect correlation of opposing sentences | <10% |
| Reviewer-type imputation for the 60% missing | Classifier trained on the 40% labeled (aspects mentioned + phrasing) | <10% |
| Profile archetypes + desired_dims recovery | LLM parse of profile text → structured dims (validated by sample schema) | ~30% |
| Evidence chains: every score → exact review IDs | Store (hotel, aspect, polarity, date, weight, review_id) tuples | ~15% |
| Confidence: review volume per hotel varies 10× (100 vs 1,084) | Beta posteriors / Wilson intervals per aspect | <5% |

**Contradiction taxonomy the data supports** (this becomes a core product feature): a disagreement between two reviews is one of: (1) **temporal** — the hotel changed; (2) **seasonal** — both are right, in different months; (3) **persona-valence** — same fact, different needs; (4) **credibility** — one side is unverified/inflated; (5) **residual variance** — genuine inconsistency (itself a signal: "unreliable hotel").

---

## Phase 3 — Ten fundamentally different product directions

| # | Direction | Novelty | Tech depth | Biz value | Demo quality | Difficulty | Others build it | Judge impact |
|---|---|---|---|---|---|---|---|---|
| 1 | **Aspect-RAG recommender** (baseline done well) | Low | Med | Med | Med | Low | **Very high** | Low |
| 2 | **Hotel Reputation OS** (B2B dashboard for hoteliers: aspect scorecards, alerts, competitor benchmarks) | Med | Med | High | High | Med | Med | Med |
| 3 | **Review Credibility / Trust Engine** (fake-review forensics, credibility-weighted truth) | High | High | High (Expedia's real pain) | Med | Med | Low | Med-High |
| 4 | **Hotel Vital Signs / Early-Warning System** (changepoint detection, decline forecasting for Expedia supply teams) | High | High | High | High | Med | Low | High |
| 5 | **Expectation-Gap Engine** (marketing claims vs guest reality; "truth in advertising" score) | High | Med | High | High | Low-Med | **Very low** | High |
| 6 | **Traveler-Hotel Fit Score** ("credit score" for a match, with counterfactuals: "fit rises 0.8 if you go in April") | Med-High | Med | High | High | Med | Med | Med-High |
| 7 | **Decision Intelligence Engine** (per-user "book / don't book / book-but-in-March" verdicts with evidence chains and refusals) | High | High | High | **Very high** | Med-High | Low | **Very high** |
| 8 | **Hotel Trust Graph / Knowledge Graph** (entities: hotels, aspects, claims, reviewers; edges with confidence) | High | High | Med | Med (graphs demo poorly) | High | Low | Med |
| 9 | **Seasonal Booking Optimizer** ("when to book which hotel"; timing as first-class output) | Med | Med | Med | High | Low | Low | Med |
| 10 | **Belief Engine: Bayesian hotel state estimation over time** (posterior beliefs per hotel×aspect×time, credibility-weighted evidence, uncertainty quantification) | **Very high** | **Very high** | High | High | Med-High | **Near zero** | **Very high** |
| 11 | **Reviewer Archetype Lens** ("see this hotel through the eyes of a solo female traveler") | Med | Med | Med | High | Low | Med | Med |
| 12 | **Self-Evaluating Pipeline** (system that measures its own NLP accuracy against reconstructed ground truth) | High (as a component) | High | Med alone | Med alone | Low | **Zero** | High as garnish, weak as product |

---

## Phase 4 — Weighted decision matrix

Weights derived from the judging criteria (innovation 15, AI reasoning 15, tech sophistication 12, fit-with-criteria 12, demo wow 10, product thinking 10, business usefulness 8, storytelling 8, differentiation vs competitors 5, implementation risk 5 — risk scored inverted).

| Direction | Score /10 (weighted) | Notes |
|---|---|---|
| **10. Belief Engine** | **8.9** | Highest on reasoning, innovation, differentiation; moderate risk |
| **7. Decision Intelligence** | **8.7** | Best demo & story; needs #10 underneath to be substantive |
| 4. Vital Signs / Early Warning | 8.0 | Strong but frames as B2B-only; loses "personalization" points |
| 5. Expectation-Gap Engine | 7.6 | Brilliant garnish, thin as a whole product (limited claim types in data) |
| 3. Credibility Engine | 7.4 | Same — a layer, not a product |
| 6. Fit Score | 7.2 | Good, but without uncertainty/temporal depth it's a weighted average |
| 2. Reputation OS | 6.8 | Dashboard-heavy; judges have seen B2B scorecards |
| 9. Seasonal Optimizer | 6.3 | One-trick |
| 11. Archetype Lens | 6.1 | UI feature dressed as a product |
| 8. Trust Graph | 5.9 | High effort, demos poorly in 5 minutes |
| 12. Self-Eval Pipeline | 5.5 | Component, not product |
| 1. Aspect-RAG | 4.2 | Table stakes; guaranteed to blend in |

**Verdict:** the winner is a **fusion with one spine**: #10 (Belief Engine) as the substrate, #7 (Decision Intelligence) as the product face, with #3/#5 (credibility, expectation-gap) as evidence-weighting layers and #12 (self-eval) as the credibility kicker. This is not feature-stacking — they are literally the same computation viewed at different layers.

---

## Phase 5 — Kill every idea (judge-panel red team)

- **#1 Aspect-RAG:** "This is the 30th FAISS demo today. Next." *Dead.*
- **#2 Reputation OS:** "Pretty dashboard. Where's the AI reasoning? Also the brief asks for *personalized recommendations* — where are they?" Partially misses the problem statement. *Dead as a lead.*
- **#3 Credibility Engine alone:** "Nice forensics. But you built a fraud detector, and the problem statement asks for an intelligence + recommendation engine. Also your 'fake reviews' are a synthetic flag — how do you know this generalizes?" *Demoted to a layer.*
- **#4 Vital Signs alone:** "Impressive trend detection. But personalization — a core mandated component — is bolted on. And your early-warning claim needs ground truth you don't have in production." *Demoted to a layer.*
- **#5 Expectation-Gap alone:** "There are only ~4 claim-gap sentence types in this dataset; you built a whole product on 3% of the corpus." *Demoted to a feature.*
- **#6 Fit Score alone:** "A weighted dot product with branding. Where's the intelligence?" *Needs the belief substrate.*
- **#8 Trust Graph:** "You spent three days on graph plumbing and your demo is Neo4j screenshots. What question does this answer better than a table?" *Dead on demo economics.*
- **#9 Seasonal Optimizer:** "Cute. One insight, five minutes of demo padding." *Feature.*
- **#11 Archetype Lens:** "This is a dropdown." *Feature.*
- **#12 Self-eval:** "You graded your own homework using the answer key you found. Impressive forensics — but what's the product?" *Kicker slide, not the pitch.*
- **#10 Belief Engine alone:** the real risks: (a) *"Bayesian" as decoration* — if the posteriors don't visibly change decisions, judges smell math cosplay; must show a case where uncertainty flips a recommendation. (b) *Overfitting optics* — must lead with the general architecture, disclose the forensics as validation. (c) *Explainability* — posteriors need translation into plain English or the demo alienates non-ML judges. (d) *Time sink* — changepoints + seasonality + credibility + personalization is 4 subsystems; scope discipline required. All four risks are addressable (see Phases 6–10); none is structural. **Survives.**
- **#7 Decision Intelligence alone:** without #10 it degenerates into an LLM writing confident prose — exactly the "generic summarizer" the brief warns against. **Survives only on top of #10.**

---

## Phase 6 — The winning strategy: **PRISM**

**Product:** PRISM — *Personalized Review Intelligence with Statistical Meaning*. (Metaphor: a hotel's star rating is white light; PRISM splits it into its spectrum — 15 aspects × time × season × credibility × persona.)

**Core insight (the one-liner judges remember):**
> *"A hotel's average rating is the most misleading number in travel. It averages away WHEN you go, WHO you are, and WHETHER the reviewer can be trusted. PRISM replaces the static star with a live, personalized, evidence-backed belief — with a confidence interval and a paper trail."*

**Product vision:** For any (traveler, hotel, travel month), PRISM outputs a **verdict** — recommend / recommend-with-conditions ("book March–May, not January") / don't recommend / *insufficient evidence* — with a fit score, a confidence band, and a clickable evidence chain down to individual review sentences. For Expedia, the same substrate powers a supply-side early-warning feed (declining hotels, review-inflation suspects).

**Architecture (five layers, each consuming the one below):**

1. **Evidence layer (deterministic NLP).** Sentence segmentation → aspect + polarity classification via sentence-transformer embeddings + nearest-centroid/logistic head over the 15 aspects (+ claim-gap subtype). Output: evidence tuples `(hotel, aspect, polarity, date, review_id, verified, traveler_type)`. *Validated at ~99%+ against ground truth reconstructed from the generator's template structure — reported as a real evaluation metric.* Missing traveler_type imputed by a classifier trained on the 40% labeled rows (reported with its own accuracy, used with a discount weight).
2. **Credibility layer (statistical).** Per-review weight from: verified flag; hotel-level unverified-inflation test (two-sample test on verified vs unverified rating gap → hotels with significant gaps get unverified evidence down-weighted); burst/duplicate heuristics. Output: evidence weights ∈ (0,1], plus a per-hotel **Trust Flag** (H074, H035, H118, H080 get flagged — demo gold).
3. **Belief layer (Bayesian, the heart).** For every hotel × aspect: a **time-decayed Beta posterior** over "probability a guest has a positive experience on this aspect," updated with credibility-weighted evidence. On top: (a) **changepoint detection** (CUSUM/Pettitt per hotel×aspect) — beliefs reset at detected regime changes, so H005's collapse isn't diluted by its good past; (b) **seasonal decomposition** — month-of-year effects estimated per hotel×aspect, kept only when statistically significant (guards against hallucinated seasonality); (c) **short-horizon forecast** (trend extrapolation with widening intervals) for next-quarter aspect health.
4. **Decision layer (deterministic reasoning).** LLM parses each profile → archetype + `desired_dims` + dimension weights + **hard constraints** (accessibility, safety, budget→category prior) — parsed once, cached, human-readable. Score = Σ weightₐ × E[beliefₐ at travel time] − λ·uncertainty, with hard-constraint filtering and an **abstention rule**: if a must-have aspect has <k evidence items or an interval too wide, the hotel is excluded *and the exclusion is explained*. **Contradiction resolver:** when evidence for an aspect conflicts, a decision tree attributes it to temporal / seasonal / persona-valence / credibility / residual variance — each with a distinct, plain-English resolution shown in the UI. Output conforms **exactly to the required schema** (profile_id, archetype, desired_dims, top_hotels with rank/id/name/category/score), plus an evidence appendix.
5. **Narrative layer (the only other LLM).** Generates the recommendation card and hotel "autopsies," constrained to cite evidence tuple IDs; a deterministic verifier checks every cited review_id exists and matches the claimed polarity — hallucination-proof by construction.

**Why this wins on every judging axis:** temporal reasoning (changepoints, seasonality, forecasts — not a line chart), contradiction handling (a taxonomy, not a shrug), personalization (weights + hard constraints + abstention), evidence-based output (verifiable citations), pipeline design (five clean layers), actionability ("book in March," "avoid — declining since Q2"), and a measured accuracy number nobody else will have.

---

## Phase 7 — The 5-minute demo (recorded video)

**0:00–0:30 — Hook.** Screen shows one number: `★ 3.8`. Voiceover: "This hotel has a 3.8 average. Would you book it? You can't answer — because this number averages away everything that matters." The star shatters through a prism animation into 15 aspect bars.

**0:30–1:30 — The lie of the average.** Hotel autopsy of **H084 / Hotel del Sands, San Francisco**: yearly average looks acceptable; PRISM's timeline shows the changepoint and the slide from 4.33 → 3.64, with the exact reviews driving it highlighted. Then **H035 / Casa Heights** — the 1.8-star seasonal swing: "In April this is a 4.4 hotel. In January it's a 2.6 hotel. Same hotel. Every other system shows you 3.5."

**1:30–2:30 — Trust forensics.** Flip to the credibility layer: "For this hotel, unverified reviews run +0.38 stars hotter than verified ones — a statistically significant inflation pattern. PRISM down-weights them automatically." Show the Trust Flag list. (Judges from Expedia live this problem.)

**2:30–3:45 — Personalization + contradiction (the wow).** Pick P24 (solo wellness) and P35 (nightlife group). Same hotel appears as **#1 for one and excluded for the other** — and PRISM shows the *same two review sentences* ("dead quiet at night" / "slept beautifully") resolved oppositely per persona: "This is not a contradiction. It's the same fact, valued differently." Then the money moment — select P44 (wheelchair user) and a hotel with 3 accessibility mentions: PRISM **refuses**: "Insufficient evidence on step-free access (3 mentions, CI 0.21–0.86) — excluded from recommendations." Voiceover: "A system that knows what it doesn't know."

**3:45–4:30 — The output + the proof.** Show the schema-compliant top-5 JSON for a profile, each entry expanding into its evidence chain. Then one slide: "Our aspect extraction was validated at 99%+ — we reverse-engineered the dataset's generative structure and used it as an evaluation oracle. Full methodology in the README."

**4:30–5:00 — Close.** "PRISM turns 50,000 opinions into calibrated, personalized, auditable decisions. One substrate, two products: a traveler-facing fit engine and a supply-side early-warning feed. The star rating had a good run. It's time to split the light."

---

## Phase 8 — The Expedia VP test

What Expedia would actually productize tomorrow:
1. **Supply Health Score (B2B, internal):** the belief layer as a feed — declining-hotel alerts, review-inflation flags, seasonal quality calendars. Maps directly to marketplace-quality and partner-management teams. This is the most immediately monetizable layer.
2. **Traveler Fit Score (B2C):** "94% fit for you in April" badges with expandable evidence — a differentiated ranking signal that increases conversion and reduces post-stay complaints (fewer expectation gaps → fewer refunds).
3. **Evidence-grounded review summaries:** their GenAI summaries today are static; PRISM's are personalized, time-aware, and citation-verified — a drop-in upgrade with a hallucination guarantee.

Redesign implied by the VP lens (already reflected in Phase 6): keep the two-sided story explicit in the deck — the same belief substrate serves traveler UX *and* marketplace integrity. That dual-use framing is what makes it a platform, not a feature, and it's precisely what a VP would fund.

---

## Phase 9 — Where LLMs must NOT be used

| Component | Wrong (common) choice | Right choice | Why |
|---|---|---|---|
| Aspect + sentiment extraction | LLM per review (50k calls, unmeasurable) | Embedding classifier (deterministic, validated, ~seconds for 50k) | Measurable accuracy, reproducible, free |
| Trend / drift detection | "LLM, do you see a trend?" | Regression slope + CUSUM/Pettitt changepoints | Statistics with p-values beat vibes |
| Seasonality | LLM summarizing months | Month-effect estimation + significance test | Guards against hallucinated seasonality |
| Credibility scoring | LLM judging "does this look fake" | Two-sample tests on verified gaps, burst detection | Auditable, defensible |
| Scoring & ranking | LLM "pick the best 5 hotels" | Weighted expected-utility over posteriors | Deterministic, explainable, schema-exact |
| Contradiction classification | LLM adjudication | Decision tree over evidence metadata (time, season, persona, credibility) | The causes are structural, not semantic |
| Traveler-type imputation | LLM guessing | Supervised classifier on the 40% labeled | Has its own accuracy metric |
| **Profile → preference vector** | Regex/keywords | **LLM (once per profile, cached, human-reviewable)** | Genuine language understanding of free text |
| **Narrative explanations** | Templates (too robotic for judges) | **LLM constrained to cite evidence IDs + deterministic citation verifier** | Language generation is what LLMs are for |
| Semantic query intent (optional stretch) | — | LLM → structured aspect query | Only if time permits |

Total LLM surface: ~50 profile parses + a few hundred explanation generations. Everything numeric is classical. This is a *judging asset*: "we used LLMs in exactly two places, and here's why" is a slide that beats any amount of GPT glue.

---

## Phase 10 — Final blueprint

1. **Product name:** PRISM (Personalized Review Intelligence with Statistical Meaning).
2. **One-sentence pitch:** PRISM replaces the hotel star rating with a live, personalized, credibility-weighted belief — telling each traveler not just *which* hotel, but *when*, *why*, with *how much confidence*, and *on what evidence*.
3. **Core innovation:** treating reviews as weighted evidence in a Bayesian belief network over hotel×aspect×time states (with changepoints, seasonality, and credibility weighting), plus a self-evaluation harness that proves pipeline accuracy against the dataset's reconstructed generative structure.
4. **Architecture:** 5 layers — Evidence → Credibility → Belief → Decision → Narrative (each deterministic except profile parsing and narrative generation).
5. **AI components:** sentence-transformer embeddings for aspect classification; LLM for profile parsing (50 calls, cached) and citation-constrained explanations with deterministic verification.
6. **Classical ML/stats:** nearest-centroid/logistic aspect head; time-decayed Beta posteriors; CUSUM/Pettitt changepoints; month-effect seasonality with significance tests; two-sample credibility tests; supervised traveler-type imputation; expected-utility ranking with abstention.
7. **Data pipeline:** JSON → sentence split → classify → evidence tuples (parquet) → per-hotel×aspect time series → posterior store. Entire corpus processes in minutes on a laptop; fully re-runnable.
8. **Reasoning pipeline:** evidence → weighted posterior at travel date (changepoint-reset, season-adjusted) → utility per profile → constraint filter → abstention check → rank → contradiction annotations.
9. **Retrieval strategy:** retrieval serves *evidence*, not generation — every surfaced claim retrieves its supporting review sentences by ID (exact, not approximate). Optional semantic search over sentences for free-text queries (stretch).
10. **Recommendation strategy:** top-5 per profile in the organizers' exact schema; score = Σ dim-weight × posterior mean − λ·posterior width; hard constraints (accessibility, safety, budget→category) as filters, not weights; conditions attached ("best March–May").
11. **Temporal analysis:** per-hotel×aspect slopes, changepoint detection with before/after beliefs, seasonal calendars, next-quarter forecast with widening intervals.
12. **Contradiction handling:** 5-way taxonomy (temporal / seasonal / persona-valence / credibility / residual variance), resolved deterministically, surfaced in plain English.
13. **Confidence scoring:** Beta posterior intervals per aspect; abstention below evidence thresholds; confidence badge on every recommendation.
14. **Explainability:** every number traces to review IDs; LLM narratives are citation-verified; profile parses are human-readable and shown in the UI.
15. **UI:** Streamlit, 4 views — Hotel Autopsy (timeline + changepoints + seasonal calendar), Trust Forensics, Traveler Match (profile picker → top-5 cards with evidence drawers + refusals), and the schema-compliant JSON export. Polished-enough, not pixel-perfect (FAQ says UI is not mandatory).
16. **Demo:** the 5-minute script in Phase 7, recorded with H084/H035 (temporal/seasonal), a flagged-trust hotel, P24-vs-P35 contradiction flip, and the P44 refusal.
17. **Tech stack:** Python, pandas/numpy, sentence-transformers, scipy/statsmodels (or hand-rolled CUSUM), one LLM (any open model or API you have; usage is tiny), Plotly, Streamlit. No vector DB needed — FAISS optional for the stretch search.
18. **Development timeline (7 working days; compress proportionally if fewer):**
    - D1: data forensics writeup + aspect classifier + eval harness (the 99% number)
    - D2: evidence store + Beta posteriors + time decay
    - D3: changepoints + seasonality + forecasts
    - D4: credibility layer + contradiction resolver
    - D5: profile parsing + ranking + schema output + abstention
    - D6: Streamlit views + LLM narratives + citation verifier
    - D7: demo video, deck (6–8 slides), README (assumptions/limitations/future), buffer
19. **Biggest risks:** (a) scope creep in the UI — mitigate by building views only for demo scenes; (b) "Bayesian cosplay" perception — mitigate by demoing a case where uncertainty *changes the decision* (the P44 refusal); (c) overfit optics from the forensics — mitigate by framing: general classifier, forensics used only as validation; (d) changepoint/seasonality false positives — mitigate with significance thresholds and honest "no seasonal effect detected" outputs.
20. **Backup plan if behind:** the layers degrade gracefully. Minimum viable winner = Evidence + Belief (posteriors with time decay) + Decision (schema-exact top-5 with evidence chains) in a **notebook** with Plotly, plus the eval-harness slide. Cut in order: semantic search → forecasts → traveler-type imputation → Streamlit (fall back to notebook) → seasonal calendar (keep at least one seasonal chart). Never cut: schema-compliant output, evidence chains, the refusal demo, the accuracy number.
21. **Why this beats every other submission:** Everyone else retrieves and summarizes existing information; PRISM *creates new intelligence* — calibrated beliefs, detected regime changes, trust flags, and personalized verdicts that don't exist in any single review. It hits every explicitly named judging criterion (temporal ✓, contradictions ✓, personalization ✓, evidence ✓, pipeline design ✓, actionability ✓, schema ✓). It demonstrates judgment about *when not to use AI* — the rarest skill judges see. And it carries two proofs no other team will have: a measured accuracy number for its own NLP, and a system that visibly knows what it doesn't know. Judges won't remember the 30th RAG chatbot. They will remember the project that shattered the star rating into a spectrum and refused to guess.

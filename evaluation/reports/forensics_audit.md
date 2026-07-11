# Forensic Audit — PRISM Phase P1

Decoding of the hotel-review corpus against the hand-verified template oracle, and verification of the deterministic rating relationship.

## Oracle

- Entries: **87** (87 expected)
- Openers: 6 | Closers: 6 | Aspect sentences: 75
- Aspects: **15** — accessibility, beach, cleanliness, culture, family, food, location, luxury, nightlife, quiet, safety, service_staff, spa, value, wifi_work
- `claim_gap` sentences: 3

## Coverage

- Reviews analyzed: **50,000**
- Sentences: 136,451
- Coverage rate: **100.0000%**
- Unmatched unique sentences: **0**
- Fully covered: **True**

### Review structure (openers, closers, aspects) → count

| openers | closers | aspects | reviews |
|--------:|--------:|--------:|--------:|
| 0 | 0 | 1 | 3,885 |
| 0 | 0 | 2 | 9,831 |
| 0 | 0 | 3 | 1,301 |
| 0 | 1 | 1 | 2,656 |
| 0 | 1 | 2 | 6,557 |
| 0 | 1 | 3 | 924 |
| 1 | 0 | 1 | 3,784 |
| 1 | 0 | 2 | 9,691 |
| 1 | 0 | 3 | 1,342 |
| 1 | 1 | 1 | 2,644 |
| 1 | 1 | 2 | 6,544 |
| 1 | 1 | 3 | 841 |

## Rating consistency (the dataset's answer key)

- Reviews audited: **50,000**
- Contradictions (rating outside expected bucket): **0**
- Deterministic (sign of polarity sum partitions rating): **True**
- Monotonic (mean rating rises negative -> zero -> positive bucket): **True**
- Bucket mean ratings: negative=1.879, zero=3.307, positive=4.370

| aspect polarity sum | mean rating | n | rating distribution |
|--------------------:|------------:|--:|:--------------------|
| -2 | 1.882 | 3,027 | 1:356, 2:2,671 |
| -1 | 1.875 | 2,946 | 1:369, 2:2,577 |
| +0 | 3.307 | 19,474 | 3:15,090, 4:2,782, 5:1,602 |
| +1 | 4.368 | 14,431 | 4:9,121, 5:5,310 |
| +2 | 4.374 | 10,122 | 4:6,341, 5:3,781 |

**Interpretation.** Aspect-sentence polarity deterministically drives the star rating: a negative sum yields ratings 1–2, a zero sum yields mostly 3, and a positive sum yields 4–5, with zero contradictions. This recovered structure is used downstream only as an internal evaluation oracle; the production extraction path is the general embedding classifier (Phase P3).

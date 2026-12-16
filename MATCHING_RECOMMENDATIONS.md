# Downstream Track Ingestion & Matching Recommendations

> **Scope:** This document applies to downstream metadata/ingestion pipelines (such as Deezer 30-second preview lookup). **Sonicore** itself is a pure DSP/MIR engine and intentionally contains zero external API or Deezer dependencies.

## Observed Problem

In a 530-track MusicPlus evaluation set, 45 tracks (`8.5%`) returned `not_found` during Deezer preview matching. Missing audio inputs cannot be compensated for by the DSP engine; improving match recall without introducing false-positive matches requires a staged metadata resolution pipeline.

## Recommended Matching Pipeline

1. **Preserve Original Metadata**
   - Keep raw `title`, `artist`, `album`, `isrc`, and `duration_ms` immutable for auditability and downstream reporting.

2. **Stage 1 — Exact & ISRC Matching**
   - **ISRC Match (`isrc_match`):** Query by ISRC first whenever available. Verify duration plausibility if duration metadata exists.
   - **Exact Match (`exact_match`):** Match exact normalized artist + title when ISRC is absent.

3. **Stage 2 — Deterministic Text Normalization (`high_confidence_normalized_match`)**
   - Unicode NFKC normalization, case folding, and punctuation/whitespace cleanup.
   - Strip nonessential version labels from titles into a secondary matching key (e.g. `(Remastered 2023)`, `- Radio Edit`, `[Explicit]`, `(Deluxe Edition)`), while retaining remix/live/acoustic/sped-up qualifiers when distinguishing different audio recordings.
   - Normalize artist strings and parse featuring credits (`feat.`, `ft.`, `&`, `x`, `,`) into primary + featured artist lists so multi-artist tracks (e.g. `UZI & Motive`) match regardless of separator formatting.

4. **Stage 3 — Staged Fuzzy Matching & Ambiguity Guard**
   - Run fuzzy string similarity (e.g. token-set + Levenshtein) **only** as a separate fallback stage after exact and normalized stages fail.
   - Never silently associate a track with an uncertain match.

## Required Match Status Taxonomy

Every ingestion record should emit one of five explicit statuses:

- `isrc_match` — Matched via verified ISRC identifier.
- `exact_match` — Matched on exact artist and title.
- `high_confidence_normalized_match` — Matched after deterministic title/artist/featuring normalization above a strict similarity and duration-tolerance threshold.
- `ambiguous_match` — Multiple plausible candidates or borderline similarity; hold for review or exclude rather than silently attaching wrong audio.
- `no_match` — No candidate found; exclude from DSP feature aggregation and report separately from DSP failures.

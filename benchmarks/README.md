# Can the retriever find the original message?

For changing preferences, stale evidence, cross-session curation, latency and deletion, see the [revision and lifecycle experiments](evaluation/README.md), [v2 native Python results](results/v2/report.md) and [archived v1 (.NET bridge) results](results/v1/report.md). This page covers the earlier single-message experiment (originally measured on v1 and re-verified with identical ranks on the current native Python builds and Hermes 1.1.2).

Each question in [cases.py](cases.py) has one intended user message and a related distractor. All pairs are shuffled together with seed 44. Exact references, paraphrases and English–Portuguese queries have equal representation. Each system sees the same user text. A hit requires the intended original in the top one or three results. MRR@3 gives reciprocal rank for hits and zero for misses.

## Results (stub assistant reply `"OK."`)

| Set | System | Top 1 | Top 3 | MRR@3 |
| --- | --- | ---: | ---: | ---: |
| Development, 48 messages | Hermes 1.1.1 native (`search_messages`, `limit=3`) | 8/24 | 10/24 | 0.375 |
| | Ellie keyword-only (`prefetch` / `ellie_search`, user top-3) | 8/24 | 8/24 | 0.333 |
| | Mem0 2.2.1 local (`passage: `, `top_k=3`) | 20/24 | 22/24 | 0.868 |
| | Ellie semantic (`prefetch` `limit=6`, user top-3) | 20/24 | 23/24 | 0.889 |
| | Ellie semantic (`ellie_search` `limit=12`, user top-3) | 20/24 | 23/24 | 0.889 |
| Follow-up, 24 messages | Hermes 1.1.1 native (`search_messages`, `limit=3`) | 5/12 | 6/12 | 0.458 |
| | Ellie keyword-only (`prefetch` / `ellie_search`, user top-3) | 5/12 | 5/12 | 0.417 |
| | Mem0 2.2.1 local (`passage: `, `top_k=3`) | 11/12 | 11/12 | 0.917 |
| | Ellie semantic (`prefetch` `limit=6`, user top-3) | 11/12 | 11/12 | 0.917 |
| | Ellie semantic (`ellie_search` `limit=12`, user top-3) | 11/12 | 11/12 | 0.917 |

## Echoing assistant replies (`ELLIE_REPLY_MODE=echo`)

Because Hermes filters `role_filter=["user"]` in SQL and Mem0 indexes user messages directly, stub `"OK."` replies hide assistant-message competition in Ellie's mixed-role index. Re-running with `"Got it, noted: <user text>"` as every assistant reply measures un-post-filtered rank quality (`all-roles top-3`) alongside `user top-3`:

| Set | System (`ELLIE_REPLY_MODE=echo`) | Top 1 | Top 3 | MRR@3 |
| --- | --- | ---: | ---: | ---: |
| Development, 48 turns | Ellie semantic (`prefetch` / `ellie_search`, all-roles top-3) | 20/24 | 23/24 | 0.889 |
| Follow-up, 24 turns | Ellie semantic (`prefetch` / `ellie_search`, user top-3) | 11/12 | 11/12 | 0.917 |
| | Ellie semantic (`prefetch` / `ellie_search`, all-roles top-3) | 9/12 | 11/12 | 0.833 |

Ellie applies a mild user-origin preference (`0.92` weight on assistant echoes) so user originals stay ahead of English echoes on all 24 dev queries. On two cross-language follow-up queries where an English query targets a Portuguese original, an English echo prefix (`"Got it, noted: ..."`) still nudges the assistant message to rank 1 and the Portuguese original to rank 2.

## Ranking changes and cross-language misses

Ellie's initial equal-weight reciprocal rank fusion scored 16/24 at rank one and 21/24 at rank three on the development set because a single overlapping word could dominate a stronger semantic match. The current scoring preserves E5 cosine gaps, bounds ordinary lexical support with token-boundary coverage, and restricts its larger `+0.15` identifier bonus to token-bounded mixed alphanumeric or underscore tokens (never plain years or numbers, and never substring prefixes such as `P50` inside `P500`). **We used the first set to develop the ranking.** On the follow-up set, pure-cosine Mem0 and hybrid Ellie tie at `11/12` (MRR@3 `0.917`), so the follow-up set confirms parity with pure E5 rather than demonstrating a hybrid gain over it. On keyword-only recall without E5, native Hermes `search_messages` outperforms Ellie's keyword build on both sets.

Both embedding systems missed **two** cross-language Portuguese-to-English queries across the 36 cases:

- **Development Q18** (`"Como prefiro tomar chá?"` → `"I always order tea without sugar."`, E5 rank #7 with `"user: "` prefix, #11 raw).
- **Follow-up Q09** (`"Que cheiro me dá saudade?"` → `"I miss the scent of orange trees after the rain."`, E5 rank #5).

In both misses, unrelated Portuguese passages outranked the English target (on follow-up Q09, all four Portuguese sentences in the 24-message corpus ranked #1–#4 above the English target at #5). Quantized `multilingual-e5-small` exhibits a same-language cosine bias (~0.02–0.05), which means cross-language recall can degrade further as bilingual history grows. None of these outcomes imply general superiority.

## What was compared

- **Hermes 1.1.1 native** receives the raw query directly via `db.search.search_messages(query, role_filter=["user"], limit=3)`, using Hermes's built-in FTS5 sanitizer, phrase quoting for hyphenated/underscored identifiers, implicit-AND matching, and automatic OR-relaxation fallback. Hermes's curated Markdown memory, session summarizer and model-guided tool loops are outside the test.
- **Mem0 2.2.1 local** uses local Qdrant and `infer=False`, injecting the same quantized multilingual E5 encoder with standard `"query: "` / `"passage: "` prefixes and `top_k=3`. Optional spaCy and FastEmbed BM25 extras are absent. This is one local configuration, not the managed service.
- **Ellie** uses the SDK provider with curation off. Both automatic `prefetch` (`limit=6`, 5,500-char render budget) and manual `ellie_search` (`limit=12`, 10,000-char budget) are reported, alongside both user-filtered top-3 and un-filtered all-roles top-3, and the `-KeywordOnly` build when present.

The benchmark measures retrieval on short, synthetic messages. It does not compare end-to-end answers, automatic extraction, memory-update quality, refusal on missing evidence, latency or long-term retention. The small corpus and hand-authored queries limit generalization.

## Reproduce

Build both the semantic and keyword plugins. Use the Hermes environment for the runner and a separate Python 3.11 environment for Mem0. Keep optional NLP packages out of that environment for a comparable run.

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r benchmarks/requirements.txt
$env:ELLIE_REPLY_MODE = "stub"
$env:ELLIE_FOLLOWUP = "0"; python -B benchmarks/run.py
$env:ELLIE_FOLLOWUP = "1"; python -B benchmarks/run.py
$env:ELLIE_REPLY_MODE = "echo"
$env:ELLIE_FOLLOWUP = "0"; python -B benchmarks/run.py
$env:ELLIE_FOLLOWUP = "1"; python -B benchmarks/run.py
```

Use the Hermes interpreter for the runner calls without activating the Mem0 environment. The script prints per-question ranks in fixture order, with zero for a miss. It uses temporary stores, disables Mem0 telemetry and requires no API key.

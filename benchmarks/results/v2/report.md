# Ellie memory evaluation · v2

Hermes 1.1.2 · Mem0 2.2.1 local · native Python (python 3.14.9, onnxruntime 1.32.0, tokenizers 0.23.3, numpy 2.5.5) · 1,152 timed searches · 24 topics · 3 orderings

Raw retrieval runs with automatic curation disabled. The separate lifecycle track evaluates automatic curation (either live model requests or offline replay of recorded proposals, labeled below). All conversations are synthetic. These metrics score retrieved evidence and stored facts, not generated answers.

## Evidence retrieval

Current questions target the revision. Change questions require both original and revision in the first three results. Old ahead counts a higher-ranked original even when the revision is missing. Lower is better for old ahead and latency.

| Turns | System | Current @1 | Current @3 | Old ahead | Both @3 | MRR@3 | Warm p50 / p95 ms |
|---:|---|---:|---:|---:|---:|---:|---:|
| 96 | Ellie semantic | 27/72 | 66/72 | 39/72 | 57/72 | 0.644 | 4.3 / 5.1 |
| 96 | Ellie keyword | 26/72 | 47/72 | 24/72 | 45/72 | 0.488 | 0.6 / 0.8 |
| 96 | Mem0 local | 33/72 | 54/72 | 21/72 | 54/72 | 0.597 | 4.9 / 5.9 |
| 96 | Hermes history | 18/72 | 39/72 | 18/72 | 36/72 | 0.389 | 1.6 / 2.2 |
| 384 | Ellie semantic | 27/72 | 65/72 | 39/72 | 54/72 | 0.630 | 4.9 / 6.2 |
| 384 | Ellie keyword | 26/72 | 48/72 | 24/72 | 45/72 | 0.505 | 0.9 / 1.1 |
| 384 | Mem0 local | 33/72 | 48/72 | 21/72 | 48/72 | 0.562 | 7.1 / 11.0 |
| 384 | Hermes history | 24/72 | 42/72 | 18/72 | 39/72 | 0.444 | 1.7 / 2.3 |

### Current @3 at 384 turns

| Group | Ellie semantic | Ellie keyword | Mem0 local | Hermes history |
|---|---:|---:|---:|---:|
| bilingual | 11/18 | 6/18 | 6/18 | 3/18 |
| identifier | 18/18 | 18/18 | 12/18 | 18/18 |
| lexical | 18/18 | 18/18 | 15/18 | 15/18 |
| paraphrase | 18/18 | 6/18 | 15/18 | 6/18 |

Ellie semantic misses by topic and ordering count — `ride` (3), `scarf` (3), `tent` (1).

### Paired differences in percentage points

Ellie semantic minus each baseline, with 95% topic bootstrap intervals. The same 24 topics were shuffled three ways. Intervals describe sensitivity to topic selection within this synthetic set.

| Turns | Baseline | Current @3 | Both @3 |
|---:|---|---:|---:|
| 96 | Ellie keyword | +26.4 [+9.7, +44.4] | +16.7 [+4.2, +33.3] |
| 96 | Mem0 local | +16.7 [+4.2, +33.3] | +4.2 [+0.0, +12.5] |
| 96 | Hermes history | +37.5 [+20.8, +58.3] | +29.2 [+12.5, +50.0] |
| 384 | Ellie keyword | +23.6 [+6.9, +41.7] | +12.5 [-4.2, +29.2] |
| 384 | Mem0 local | +23.6 [+8.3, +40.3] | +8.3 [+0.0, +20.8] |
| 384 | Hermes history | +31.9 [+13.9, +51.4] | +20.8 [+4.2, +37.5] |

## Recorded proposal replay in Ellie

Offline replay of previously recorded proposals · deepseek-v4.1-flash · 6 batches · 3 independent profiles

| Measure | Count |
|---|---:|
| Labeled claims supported by stored evidence | 18/18 |
| Accepted facts matching a labeled claim | 18/18 |
| Distractor turns promoted to facts | 0/18 |
| Expected active facts present after restart | 12/12 |
| Total active facts after restart | 12 |
| Corrections linked to prior revisions | 6/6 |
| Old statements still active | 0/6 |
| Opening prompts with new value and no old value | 6/6 |
| Opt-outs absent from stored user turns and model input | 6/6 |
| Both revisions absent after forgetting and restarting | 3/3 |
| Unrelated current facts retained | 9/9 |

### Source tape usage (offline replay uses 0 tokens)

Offline replay consumed **0 provider tokens**; the replayed v1 source tape originally reported 6,762 input tokens, 3,642 completion tokens and 10,404 total tokens.

## Live automatic curation in Ellie

Live model-driven curation · deepseek-v4.1-flash · 6 batches · 3 independent profiles

| Measure | Count |
|---|---:|
| Labeled claims supported by stored evidence | 18/18 |
| Accepted facts matching a labeled claim | 18/18 |
| Distractor turns promoted to facts | 0/18 |
| Expected active facts present after restart | 12/12 |
| Total active facts after restart | 12 |
| Corrections linked to prior revisions | 6/6 |
| Old statements still active | 0/6 |
| Opening prompts with new value and no old value | 6/6 |
| Opt-outs absent from stored user turns and model input | 6/6 |
| Both revisions absent after forgetting and restarting | 3/3 |
| Unrelated current facts retained | 9/9 |

### Live usage

OpenCode Go reported 6,761 input tokens, 3,522 completion tokens and 10,283 total tokens. Median request time was 3.42 s (excluding idle wait).

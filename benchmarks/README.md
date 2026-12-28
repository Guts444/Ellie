# Can the retriever find the original message?

Each question in [cases.py](cases.py) has one intended user message and a related distractor. All pairs are shuffled together with seed 44. Exact references, paraphrases and English–Portuguese queries have equal representation. Each system sees the same user text. A hit requires the intended original in the top one or three user results. MRR@3 gives reciprocal rank for hits and zero for misses.

## Results

| Set | System | Top 1 | Top 3 | MRR@3 |
| --- | --- | ---: | ---: | ---: |
| Development, 48 messages | Hermes native search | 8/24 | 9/24 | 0.354 |
| | Mem0 local | 20/24 | 23/24 | 0.882 |
| | Ellie | 20/24 | 23/24 | 0.889 |
| Follow-up, 24 messages | Hermes native search | 3/12 | 5/12 | 0.333 |
| | Mem0 local | 11/12 | 11/12 | 0.917 |
| | Ellie | 11/12 | 11/12 | 0.917 |

Ellie's initial equal-weight reciprocal rank fusion scored 16/24 at rank one and 21/24 at rank three. A single overlapping word could dominate a stronger semantic match. The revised scoring preserves cosine gaps and bounds the bonus for ordinary lexical matches. **We used the first set to develop the ranking.** The follow-up was authored after that change and run separately. Both embedding systems missed the Portuguese question about the scent of orange trees. None of these outcomes imply general superiority.

## What was compared

- **Hermes 1.1.1** uses the native persistence search interface, user-role filter, and an OR of query tokens of two or more characters. This is direct message retrieval. Hermes's curated Markdown memory, session summarizer and model-guided tool loops are outside the test.
- **Mem0 2.2.1** uses local Qdrant and `infer=False`. We inject the same quantized multilingual E5 encoder and disable LLM construction. Its own search and ranking run unchanged. Optional spaCy and FastEmbed BM25 extras are absent. This is one local configuration, not the managed service.
- **Ellie** uses the SDK provider, full-text and E5 retrieval, with curation off. We count the first three user originals in the rendered search response. Hermes and Ellie store a fixed assistant acknowledgment per user turn. Mem0 indexes the user messages directly.

The benchmark measures retrieval on short, synthetic messages. It does not compare end-to-end answers, automatic extraction, memory-update quality, refusal on missing evidence, latency or long-term retention. The small corpus and hand-authored queries limit generalization.

## Reproduce

Build the semantic plugin. Use the Hermes environment for the runner and a separate Python 3.11 environment for Mem0. Keep optional NLP packages out of that environment for a comparable run. The commands below use PowerShell and uv.

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r benchmarks/requirements.txt
$env:ELLIE_FOLLOWUP = "0"
python -B benchmarks/run.py
$env:ELLIE_FOLLOWUP = "1"
python -B benchmarks/run.py
```

Use the Hermes interpreter for both runner calls, without activating the Mem0 environment. The script prints per-question ranks in fixture order, with zero for a miss. It uses temporary stores, disables Mem0 telemetry and requires no API key.

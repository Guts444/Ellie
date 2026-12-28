# When the user changes their mind

**v2 (native Python, Hermes 1.1.2):** [Results](../results/v2/report.md) · [All ranked evidence IDs and timings](../results/v2/retrieval.json) · [Live curation](../results/v2/lifecycle.json) · [Recorded replay](../results/v2/lifecycle-replay.json) · [v2 recorded proposals](../results/v2/proposals.json)<br>
**v1 (archived .NET 10 bridge, Hermes 1.1.1):** [v1 Results](../results/v1/report.md) · [v1 retrieval](../results/v1/retrieval.json) · [v1 lifecycle](../results/v1/lifecycle.json) · [v1 recorded proposals](proposals.json)

> **v2 vs. archived v1:** `benchmarks/results/v2/` measures the current **native in-process Python engine** (`Python 3.14.9`, `onnxruntime 1.32.0`, `tokenizers 0.23.3`, `numpy 2.5.5`, Hermes `1.1.2`, Mem0 `2.2.1` local). `benchmarks/results/v1/` preserves the historical **.NET 10 bridge baseline** (`Microsoft.ML.OnnxRuntime 1.31.1`, Hermes `1.1.1`).

A user puts loom AX-19 in the east room, then moves it to the annex. Asked where it is now, a retriever can score a top-three hit while returning the east room first. Asked where it has been, the retriever needs both records. The questions are different, even though the same two messages supply the evidence.

In the v2 (native Python) 384-turn raw retrieval run, Ellie semantic retrieved the revision in **65/72** current-value trials with **4.9 ms** warm median latency (down from 41.1 ms in v1 .NET). In **39/72**, the original still ranked ahead of the revision. The local Mem0 setup had fewer top-three hits (48/72), more top-one hits (33/72 vs 27/72) and 7.1 ms median latency. All seven Ellie top-three misses were cross-language queries. Those tradeoffs are easier to see by inspecting the evidence than by quoting one recall number.

## Inspect the results in under a minute

From the project root, use Python 3.11 or newer. Rebuilding the report from saved measurements uses only the standard library. The self-contained explorer works offline and lets you switch the topic, question, history size and seed.

```powershell
python -B benchmarks/test_evaluation.py
python -B benchmarks/evaluate.py --track report --out benchmarks/results/v2
Invoke-Item benchmarks/results/v2/explore.html
```

Try **Loom** with 384 turns and seed 17. Compare **Current value** with **Both versions**. Then try **Scarf** to inspect a Portuguese query over English evidence.

## Run the experiments

The archived `v1` reference run used Windows x64, Python 3.11 in Hermes 1.1.1, in-process plugins, the historical .NET 10 bridge, and a separate Mem0 2.2.1 environment. The current native Python engine runs directly in Python 3.11+ without .NET. Point `PYTHONPATH` at the Hermes checkout if it is not already importable. Use the Hermes interpreter (with `requirements-semantic.txt` installed) for the runner. The build and dependency setup can download packages. Once set up, the default evaluation needs no API key.

```bash
python tools/fetch_model.py
python tools/build.py
python tools/build.py --keyword-only
uv venv --python 3.11 .venv
uv pip install --python .venv/Scripts/python.exe -r benchmarks/requirements.txt
python -B benchmarks/evaluate.py
```

Results go to `artifacts/evaluation/`. Use `--out` for a separate trial. Use `--track retrieval` for the four adapters or `--track lifecycle` for the semantic plugin alone. Each writes its own JSON. With both files in one directory, `--track report` regenerates the Markdown tables and HTML explorer. The full run does that automatically. Rebuild both variants after changing the engine.

**Live curation is optional and consumes account usage.** Supply `ELLIE_OPENCODE_GO_API_KEY` or `OPENCODE_GO_API_KEY` through the process environment and run the following command. It sends six batches of synthetic conversation excerpts and synthetic current facts to DeepSeek V4.1 Flash on OpenCode Go. Keep the output in a separate directory. Inspect new proposals before sharing them.

```powershell
python -B benchmarks/evaluate.py --live --out artifacts/new-live-run
```

### Experiment 1 · Retrieval after revisions

- [24 authored topics](topics.tsv) span direct wording, near-colliding identifiers, paraphrases and English–Portuguese transfer, six each. Every topic has an original, a revision, two nearby distractors and two questions. These fixtures were written separately from the [earlier development set](../README.md). They are public synthetic examples, with no claim of a blind external test.
- [Corpus generation](corpus.py) shuffles two chronological waves so originals always precede updates. Each user message has its own session and a fixed “OK.” reply in the conversation stores. The first checkpoint has 96 turns. The second appends 288 quoted distractors made by repeating the nearby statements across 12 fictional clubs. This is a controlled interference test. Repetition, simple session structure and short messages limit generalization to daily use.
- Order seeds 17, 43 and 97 yield **24 topics × 2 questions × 3 shuffles × 2 sizes × 4 systems = 1,152 timed searches**. There are only 24 distinct topics. Query order is identical across adapters for a seed. The exact ranking was reproduced on a second local run. Timing varies.
- [Adapters](retrieve.py) receive the same user text. Ellie uses SDK prefetch with curation off, taking up to three user originals from its six-hit mixed-role output. Hermes uses raw `search_messages` with the user role and limit three. Mem0 uses local Qdrant with `infer=False`, user messages only, top three, the same quantized multilingual E5 encoder as Ellie and standard passage/query prefixes. Optional spaCy and FastEmbed BM25 are absent. Different candidate pools and filtering stages matter. This compares these retrieval paths only. It does not evaluate managed Mem0, Hermes Markdown memory or generated answers.
- [Scoring](scoring.py) requires the exact source ID. Current @1 and @3 count a revision at or above the cutoff. MRR@3 averages reciprocal revision rank, with misses worth zero. Old ahead counts an original ahead of the revision, including cases with only the original. A double miss contributes zero to both old ahead and recall. Both @3 requires both versions on a change question. No credit is given for a semantically similar distractor.
- Paired intervals average per-topic differences across shuffles, then resample 24 topics with replacement 5,000 times using seed 702. The bounds are nearest-rank 2.5th and 97.5th percentiles. Topic selection, correlated content, the small sample and repeated distractors limit inference. The intervals are descriptive and unadjusted for multiple comparisons.
- Warm wall time includes each adapter's lookup and result extraction. It excludes startup, ingestion, vector indexing, a fixed warmup query, scoring and model answer generation. Each latency distribution pools 144 lookups per system and size. Ellie includes prompt rendering (and, in the historical v1 .NET run, an external engine process boundary). The JSON also records incremental ingestion time per checkpoint and runtime library versions. Absolute timing is machine dependent.

### Experiment 2 · Background curation and forgetting

[Three synthetic profiles](lifecycle.py) each run two seven-turn sessions with a fresh Hermes manager and persistent Ellie store. Each session contains three explicit claims, three distractors and a final opt-out. The profiles exercise English, Portuguese and a language switch. Distractors include third-party quotes, hypotheticals, fictional claims, instructions, project updates and assistant-only assertions. Replies are fixed.

The live run uses the actual worker and captures parsed proposals, timing and numeric token counters. The checked-in recording omits headers, raw responses and reasoning. Offline replay substitutes the model call and checks a digest of message IDs, roles, excerpts and sorted current facts. Dynamic timestamps are excluded. Replay still exercises capture, queuing, application, restarts, opening prompts and deletion. It verifies deterministic behavior given those proposals. It cannot assess a new model or prompt.

A stored fact matches once when it cites the labeled user message, has literal evidence and contains the expected value marker, including polarity in the negation case. A correction must point to the earlier revision, which must be inactive. Opening checks look for the new marker without the old. A privacy failure at the curator boundary or unexpected stored user turn aborts the run. After one targeted deletion per profile, the test restarts and checks stored messages, facts, opening and prefetch for both markers. Three independent active facts per profile must retain their IDs. The check covers Ellie's logical store, excluding backups and external Hermes history.

The six live requests are one small observation. Marker checks cannot prove semantic entailment. Token counts include provider-reported completion usage and are useful for comparing budgets. No dollar price is inferred. The lifecycle results apply only to Ellie and this curator configuration.

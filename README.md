# Ellie

**Personal memory for Hermes Agent, with evidence you can inspect.** Ellie remembers across local conversations, distinguishes a personal fact from a shared joke, and lets you trace a correction back to the user's own words.

> **Monday** · “My favorite fruit is mango.”<br>
> **Thursday** · “Correction: my favorite fruit is now a pear, no longer mango.”<br>
> **Friday** · A search for *mango* returns the current preference first. Both original statements remain available until you forget them.

Ellie is a native Python Hermes SDK memory provider using SQLite FTS5 and optional local ONNX embeddings. It requires no external database server, background daemon service, or .NET runtime. Tested on Windows x64 with Python 3.11 and Python 3.14 against Hermes 1.1.1 (non-Windows operating systems and non-AVX-512 CPUs have not been formally verified yet). This preview targets one person using the CLI, TUI or Desktop. It ships without history, credentials, personality prompts, telemetry or external services.

## How it works

1. **Capture** saves completed user messages and final replies in a profile-local SQLite database. The plugin ignores raw tool transcripts and hidden reasoning.
2. **Curate** optionally runs after a quiet period. The model selects exact quotes and topic keys. The engine checks message IDs, speaker, word boundaries, clause negation, scores, trust-boundary route and freshness before committing. Shared moments have their own speaker-attributed episodes.
3. **Recall** combines SQLite full-text search, message-date filters and optional local multilingual E5 embeddings on CPU. An opening brief includes recent moments (user-quoted only in the system prompt) and current facts even on a greeting.
4. **Revise or forget** keeps a correction history or removes sources and tracked derivatives on an explicit owner action.

A model can misinterpret a real quote or pick a different key. Read [the design and limitations](docs/design.md) before using real conversations.

## Install

Ellie supports **Python 3.11+** with the Hermes Python SDK. Choose either the **semantic** setup (local multilingual E5 embeddings + keyword recall) or the **keyword-only** setup (Python standard library only, zero optional ML packages).

### Option A · Semantic recall (recommended for cross-language and paraphrase lookup)

1. **Download and SHA-256 verify the pinned embedding model** ([multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3), `onnx/model_qint8_avx512_vnni.onnx` + `onnx/tokenizer.json`) and build the plugin folder:

```bash
python tools/fetch_model.py
python tools/build.py
```

(On Windows PowerShell, `.\build.ps1` produces the same `dist/ellie` folder.) Ellie never downloads a model on startup and verifies both SHA-256 hashes before loading the model.

2. **Install the optional semantic Python packages** into the Python environment Hermes uses to run plugins:

```bash
# Using uv (matches Hermes managed environments):
uv pip install --python <path-to-hermes-python> -r requirements-semantic.txt

# Or using pip in the active Hermes environment:
pip install -r requirements-semantic.txt
```

`requirements-semantic.txt` installs `numpy`, `onnxruntime`, and `tokenizers`. If these packages are absent in a semantic bundle, Ellie skips hashing the model files and falls back automatically to keyword recall.

3. **Copy `dist/ellie`** into a fresh Hermes test profile's `plugins` directory (verify `plugins/ellie/plugin.yaml` and `plugins/ellie/engine.py` exist).

### Option B · Keyword-only recall (stdlib only, no ML packages)

No model download or extra Python packages are required:

```bash
python tools/build.py --keyword-only
```

(Or copy `ellie/` directly, or run `.\build.ps1 -KeywordOnly` on Windows PowerShell.) Copy `dist-keyword/ellie` into your test profile's `plugins` directory.

### Activate and verify in Hermes

Select the test profile and activate Ellie:

```bash
hermes memory setup ellie
hermes memory status
```

You can verify the active retrieval mode, dependency availability, model status and vector indexing state at any time without displaying private memory content:

```bash
python plugins/ellie/manage.py --home <HERMES_HOME> diagnostics
python plugins/ellie/manage.py --home <HERMES_HOME> diagnostics --verify
```

Start a new chat. Selecting Ellie changes the external memory provider for this profile. Hermes's built-in memory and session history remain separate. Keep memory tools enabled so Hermes can include the opening brief. Try saving a statement using `ellie_note` and searching in another chat with `ellie_search`.

### Upgrading from the earlier .NET bridge

Existing profile databases (`plugin-data/ellie/ellie.sqlite3`) upgrade in place — **do not delete your database**. Because quantized ONNX vectors can vary slightly between runtimes (for example between the legacy .NET bridge and Python `onnxruntime` versions), Ellie tags cached vectors with an explicit Python encoder and ONNX Runtime version (`q8-mean-l2-py-v2/ort-<version>`).

- All authoritative messages, facts, evidence, revisions, episodes, pending curation queue items and erasure generation counters are preserved untouched.
- Incompatible derived vectors are never mixed with active query vectors and are rebuilt incrementally in bounded background slices without blocking startup.
- Interrupted migrations resume cleanly on restart and honor erasure `generation` guards. Check progress with `manage.py --home <HERMES_HOME> diagnostics`.

## Enable automatic curation

By default Ellie stores completed turns and supports explicit notes without calling a second model. To enable background extraction, create `plugin-data/ellie/curation.json` **under the selected profile** and restart Hermes. Choose one configuration.

**Local server** · Set the model ID to one served by an OpenAI-compatible chat completions endpoint on 127.0.0.1.

```json
{"enabled": true, "provider": "localhost", "model": "your-local-model", "port": 1234, "idle_seconds": 8}
```

**OpenCode Go** · This option sends bounded conversation excerpts and `opencode-go`-scoped current fact text to OpenCode. Calls consume your account allowance. Put a dedicated `ELLIE_OPENCODE_GO_API_KEY` (or `OPENCODE_GO_API_KEY` fallback) in the selected profile's `.env` or launch environment. Keep credentials out of `curation.json` and the repository.

```json
{"enabled": true, "provider": "opencode-go", "model": "deepseek-v4.1-flash", "idle_seconds": 8}
```

No manual note call is needed. Say “I prefer short replies in Portuguese,” allow the curator to finish, and open a new session. Check pending work with the status command below. Set `enabled` to false and restart to stop new curation. Queue items stay with their original provider. OpenCode Go receives only active facts tagged `opencode-go` by default. Setting `"share_existing_facts": true` also includes active facts with no provider tag, such as manual notes saved while curation was off. Facts tagged `localhost` and the localhost queue remain local under either setting. Review [privacy boundaries](docs/design.md#privacy-and-retention) before changing routes.

## Inspect and manage memory

From the installed plugin folder, use Python 3.11+ and the exact profile directory. `diagnostics` and `status` emit only operational counts and status; `facts` and `history` display private data locally.

```bash
python manage.py --home <HERMES_HOME> diagnostics
python manage.py --home <HERMES_HOME> status
python manage.py --home <HERMES_HOME> facts
python manage.py --home <HERMES_HOME> history "fruit"
```

Close Hermes before editing. These independent examples use placeholder IDs.

| Action | Arguments after the profile path |
| --- | --- |
| Check retrieval mode, dependencies and indexing progress | `diagnostics` (add `--verify` to check SHA-256 hashes and load the model) |
| Restore a fact revision | `restore 2 --confirm` |
| Forget every revision and source of a key | `forget 2 --confirm` |
| Remove a turn without a linked fact | `forget-turn 7 --confirm` using its user message ID |
| Clear pending curation queue items | `clear-queue --confirm` |
| Clear Ellie's database contents | `forget-all --confirm` |
| Re-enable paused or deferred queue items | `retry` |

Start fresh after editing. Erasure applies only to Ellie's database. It cannot remove separate Hermes transcripts, cached prompts, model-provider copies or backups.

## Evaluation

**What happens when the user changes their mind?** The [evaluation suite](benchmarks/evaluation/README.md) includes an offline evidence explorer, [per-query results](benchmarks/results/v1/retrieval.json) and [a report with paired comparisons](benchmarks/results/v1/report.md). It uses 24 synthetic topics, three orderings and two history sizes. Each system receives the same user statements.

> **Implementation note:** The archived `v1` results below were measured on the **original .NET 10 bridge implementation** (Hermes 1.1.1, Windows x64, `Microsoft.ML.OnnxRuntime` 1.31.1). They are preserved as the historical v1 baseline. Formal comparative benchmark measurements for the stabilized native Python engine will be published separately.

| Historical v1 (.NET bridge) raw retrieval at 384 turns | Revision first | Revision in top 3 | Both versions in top 3 on change questions | Median lookup |
|---|---:|---:|---:|---:|
| Ellie semantic (v1 .NET) | 27/72 | 65/72 | 54/72 | 41.1 ms |
| Ellie keyword (v1 .NET) | 26/72 | 48/72 | 45/72 | 32.1 ms |
| Mem0 local | 33/72 | 48/72 | 48/72 | 7.3 ms |
| Hermes history | 24/72 | 42/72 | 39/72 | 1.5 ms |

With curation off, Ellie semantic often retrieved both versions but ranked the old statement ahead of the correction in 39/72 current-value trials. All seven top-three misses were cross-language questions. These are evidence rankings on repeated synthetic topics. Answer accuracy remains unmeasured.

In a separate **automatic curation** run (also captured in v1), DeepSeek V4.1 Flash processed six synthetic batches. Ellie linked 6/6 corrections, promoted 0/18 distractor turns to facts and passed 3/3 targeted deletion checks after restart. The suite can replay the [recorded proposals](benchmarks/evaluation/proposals.json) offline against the current native Python engine. The other systems were evaluated on retrieval only.

### Earlier single-message comparison (historical v1 .NET bridge)

On a 12-query synthetic follow-up (raw messages, curation off, v1 .NET bridge), Ellie semantic and local Mem0 both retrieved the intended user original in the top three for 11 queries (MRR@3 0.917). Native Hermes `search_messages` did so for 6 (MRR@3 0.458), and Ellie's keyword-only build did so for 5 (MRR@3 0.417). [See the fixtures, echoing-reply checks, cross-language misses and reproduction commands](benchmarks/README.md).

[Integration checks](docs/testing.md) · [Storage and worker design](docs/design.md) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

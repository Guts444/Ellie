# Ellie

**Personal memory for Hermes Agent, with evidence you can inspect.** Ellie remembers across local conversations, distinguishes a personal fact from a shared joke, and lets you trace a correction back to the user's own words.

> **Monday** · “My favorite fruit is mango.”<br>
> **Thursday** · “Correction: my favorite fruit is now a pear, no longer mango.”<br>
> **Friday** · A search for *mango* returns the current preference first. Both original statements remain available until you forget them.

Ellie is a native Python Hermes SDK memory provider using SQLite FTS5 and optional local ONNX embeddings. It requires no external database server, background daemon service, or .NET runtime. Tested on Windows x64 (Python 3.11 and 3.14) and WSL Linux (Ubuntu 24.04) against Hermes 1.1.0, 1.1.1 and 1.1.2 (macOS and non-AVX-512 CPUs have not been formally verified yet). This preview targets one person using the CLI, TUI or Desktop. It ships without history, credentials, personality prompts, telemetry or external services.

## How it works

1. **Capture** saves completed user messages and final replies in a profile-local SQLite database. The plugin ignores raw tool transcripts and hidden reasoning.
2. **Curate** optionally runs after a quiet period. The model selects exact quotes and topic keys. The engine checks message IDs, speaker, word boundaries, clause negation, scores, trust-boundary route and freshness before committing. Shared moments have their own speaker-attributed episodes.
3. **Recall** combines SQLite full-text search, message-date filters and optional local multilingual E5 embeddings on CPU. An opening brief includes recent moments (user-quoted only in the system prompt) and current facts even on a greeting.
4. **Revise or forget** keeps a correction history or removes sources and tracked derivatives on an explicit owner action.

A model can misinterpret a real quote or pick a different key. Read [the design and limitations](docs/design.md) before using real conversations.

## Quick start

Use **Hermes 1.1.0+** with the Python plugin SDK and Python 3.11+. Start with a test profile (pass `-p <profile>` to every command when not using the default profile). Installing with `--enable` selects Ellie as that profile's memory provider. Hermes asks permission to prepare the Python dependencies (pass `--yes-deps` for non-interactive installs). Finish that step before running setup.

Install the preview directly from GitHub. The plugin lives in the `ellie` subdirectory. This preview has no catalog listing.

```bash
hermes plugins install Guts444/Ellie/ellie --enable
hermes plugins enable ellie
hermes ellie setup
```

Hermes selects the memory provider and enables its extra commands separately. The first command may print Hermes's generic `hermes memory setup ellie` hint; with `--enable`, Ellie is already selected as the memory provider, so continue directly to `hermes plugins enable ellie` (to register the wizard and turn-end hook) and `hermes ellie setup`. If you installed without `--enable`, run `hermes memory setup ellie` before enabling. Use the same profile for each command.

**Pick how Ellie searches.** Semantic search uses the CPU and a local multilingual E5 model. When needed (including repairing a missing or corrupted profile model), setup asks before downloading about 135 MB over HTTPS from Hugging Face into the profile, checks both file hashes and size limits, and loads the model. Keyword search skips the model download. A standard Git install declares three Python dependencies even if you later choose keyword search. For a smaller installation see the keyword build below.

**Pick who curates memory.** Setup shows the current model when Hermes reports a specific route (unnamed `custom`, `ollama`, `vllm` and `local` routes require a configured HTTP(S) base URL; virtual `moa` presets are excluded from `"Use my Hermes model"`). Provider aliases (such as `openai`, `claude`, `deep-seek`, `glm` and `go`) resolve through Hermes's SDK normalization to their canonical provider IDs. You can also select any other configured Hermes provider, choose or type a model ID, connect directly to a loopback server, use an existing OpenCode Go key, or leave curation off. Local memory capture, recall, `ellie_note` and forgetting work independently of whether a curator is configured or available. Review the choices, safe endpoint summary and disclosures, and confirm. Cancelling leaves the prior settings in place.

**Independent curator reasoning.** You can configure `auxiliary.ellie_curator.reasoning_effort` (for example `low`) independently of `agent.reasoning_effort` (for example `max`) in `config.yaml`. Ellie treats `reasoning_effort` and `timeout` as non-routing task settings (they do not pause curation) and lets Hermes's provider adapters translate, clamp or strip unsupported reasoning parameters per provider without imposing provider-specific fields on other models.

**Provider compatibility (Hermes 1.1.2 SDK).** Through Hermes's `auxiliary_client` and `Services.models` / `Services.llm` abstractions, automatic curation supports standard Hermes auxiliary-capable providers — including OpenAI API (`openai` / `openai-api`), OpenAI Codex OAuth (`openai-codex`), Anthropic (`anthropic` / `claude`), DeepSeek (`deepseek` / `deep-seek`), OpenRouter (`openrouter`), Nous Portal (`nous`), OpenCode Go (`opencode-go` / `go`), Z.ai (`zai` / `glm`), xAI, MiniMax, Bedrock, Vertex, Azure Foundry, local servers (`ollama`, `vllm`, `lmstudio`, managed `llamacpp`, direct `localhost`), and named or unnamed custom OpenAI-compatible endpoints — verified locally with Hermes's SDK routing, `aux_probe_mode`, and loopback HTTP fixtures (live paid cloud runs were only performed earlier against OpenCode Go `deepseek-v4.1-flash`, not every cloud provider). Providers that Hermes 1.1.2 cannot route for auxiliary calls — such as virtual `moa`, transport-less OAuth/external-process plugins without a `create_client()` implementation (for example `qwen-oauth`), and uninstalled left-core catalog provider plugins (for example `gemini` / `github-copilot` when not installed in the profile) — cannot curate automatically, while local capture, recall, `ellie_note` and forgetting remain fully usable.

| Choice | What to expect |
|---|---|
| Current Hermes model | Reuse the selected profile's model and sign-in. A changed main provider, model, visible endpoint, explicit `auxiliary.ellie_curator` routing override, or detectable credential removal pauses curation without consuming retries until resolved or reconfirmed. Deliberately keyless custom/local servers keep working when configured without a key; where Hermes cannot attest to auth (such as `key_cmd` or hidden sign-in state), Ellie notes that limit in setup and status. |
| Another Hermes model | Use a separate model for extraction without changing the chat model. The provider must support Hermes auxiliary calls and the model needs to return JSON. |
| Local server | Send requests directly to an OpenAI-compatible service on `127.0.0.1` with no API key. Queue items and facts are scoped per `(port, model)`; historical `localhost` rows stay parked until cleared. Check whether your server forwards requests. |
| OpenCode Go directly | Use an existing profile credential and the direct connector described below. |
| Off | Keep completed history, search and explicit notes. No curator calls. |

**Privacy, disclosures and cost.**
- **Network calls:** None by default. Explicit semantic setup downloads the pinned multilingual E5 model (~135 MB over HTTPS from `huggingface.co`, verified by SHA-256 and byte limits; conversation text never leaves the machine). Opt-in automatic curation sends bounded excerpts of eligible turns and up to 100 active route-scoped facts after eight idle seconds to the route you confirm (your selected Hermes provider/model, `127.0.0.1`, or `opencode.ai`). The interactive provider picker may query model catalogs; plugin startup, `status` and background curation do not probe custom endpoints. Setup does not run a paid test completion.
- **Files and credentials:** Reads `<HERMES_HOME>/config.yaml` (to check `memory.provider`, `auxiliary.ellie_curator` overrides, and custom provider config declarations) and stores its SQLite database, settings and optional model cache under `<HERMES_HOME>/plugin-data/ellie`. Never reads `.env`, `auth.json`, browser profiles or keychains directly; optional direct OpenCode Go credentials are read exclusively through Hermes's SDK `Services.secrets` API by the SDK curator consumer. No shell commands, no external daemon, no telemetry and no self-updater.
- **Background threads and routing:** Runs bounded in-process daemon threads for CPU embedding and (when opted in) idle curation, released cleanly on shutdown/unload. Hermes manages credentials and potential fallback providers for Hermes-routed calls; a fallback can send data to another provider. If `config.yaml` sets an explicit routing override under `auxiliary.ellie_curator`, Ellie pauses curation without burning retries until that override is removed. For built-in providers chosen from the picker and sign-in/OAuth providers whose endpoint is hidden by Hermes, Ellie cannot fingerprint hidden endpoint overrides or account switches — re-run setup if you change accounts or endpoints. Use the direct local option if you need loopback-only requests.

**Restart Hermes** after setup. When installing or updating Ellie on a **shared/multiplexed Hermes gateway** (including Hermes Desktop serving secondary profiles), restart the shared gateway (`hermes gateway restart` or restart Hermes Desktop) so each served profile reloads the updated plugin and registers its `ellie_curator` auxiliary task. Run `hermes ellie status` to check the saved settings and queue, and `hermes memory status` to confirm provider selection. Try a simple preference in chat, let curation finish, and start a new session. If the route changes, run `hermes ellie setup` again. Existing queued excerpts stay with the original route. Reconfiguring replaces the curation settings, including advanced overrides, and keeps your stored memories.

## Install from a local checkout

The manual builds below are alternatives to installing from Git. Copy the package to the chosen profile before activation. The embedding runtime packages are optional for a manual keyword-only build.

### Option A · Semantic recall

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

`requirements-semantic.txt` installs `numpy`, `onnxruntime`, and `tokenizers`. Hermes can require the declared dependencies before loading a semantic build. If the running plugin cannot initialize the model, keyword recall remains available.

3. **Copy `dist/ellie`** into a fresh Hermes test profile's `plugins` directory (verify `plugins/ellie/plugin.yaml` and `plugins/ellie/engine.py` exist).

### Option B · Keyword-only recall (stdlib only, no ML packages)

No model download or extra Python packages are required:

```bash
python tools/build.py --keyword-only
```

On Windows PowerShell, run `.\build.ps1 -KeywordOnly` instead. Copy `dist-keyword/ellie` into your test profile's `plugins` directory.

### Activate and verify in Hermes

Select the test profile and activate Ellie:

```bash
hermes memory setup ellie
hermes plugins enable ellie
hermes ellie setup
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

## Manual curation settings

By default Ellie stores completed turns and supports explicit notes without calling a second model. For direct connections you can skip the wizard and create `plugin-data/ellie/curation.json` **under the selected profile** and restart Hermes. Choose one configuration. For a Hermes-managed model use the wizard so it can record the chosen route without copying credentials.

**Local server** · Set the model ID to one served by an OpenAI-compatible chat completions endpoint on 127.0.0.1.

```json
{"enabled": true, "provider": "localhost", "model": "your-local-model", "port": 1234, "idle_seconds": 8}
```

**OpenCode Go** · This option sends bounded conversation excerpts and `opencode-go`-scoped current fact text to OpenCode. Calls consume your account allowance. Configure `ELLIE_OPENCODE_GO_API_KEY` (or `OPENCODE_GO_API_KEY` fallback) for the selected profile through Hermes (`hermes config set` or the profile environment); Ellie reads it via Hermes's SDK secret service and never reads `.env` or `auth.json` directly. Keep credentials out of `curation.json` and the repository.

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

**Resuming paused queue rows without deleting history.** If background curation previously paused rows after repeated errors (for example after four failures while upgrading or fixing a route), you can re-enable them without deleting any messages or facts:

1. Close Hermes / stop the shared gateway so no worker holds a queue lease.
2. Check pending and paused counts with `python manage.py --home <HERMES_HOME> status`.
3. Run `python manage.py --home <HERMES_HOME> retry` — this resets `attempts=0` and `retry=0` on **all unleased queue rows** in that profile's database (leaving stored history and facts intact; rows belonging to another route stay unclaimed until that route is active or cleared with `clear-queue`).
4. Restart Hermes / the shared gateway; eligible rows for the active route resume after the next local turn.

Start fresh after editing. Erasure applies only to Ellie's database. It cannot remove separate Hermes transcripts, cached prompts, model-provider copies or backups.

## Evaluation

**What happens when the user changes their mind?** The [evaluation suite](benchmarks/evaluation/README.md) compares **v2 (native Python, Hermes 1.1.2)** — [report](benchmarks/results/v2/report.md) · [per-query retrieval](benchmarks/results/v2/retrieval.json) · [live curation](benchmarks/results/v2/lifecycle.json) · [recorded replay](benchmarks/results/v2/lifecycle-replay.json) — alongside the preserved historical **v1 (.NET 10 bridge, Hermes 1.1.1)** baseline — [v1 report](benchmarks/results/v1/report.md) · [v1 retrieval](benchmarks/results/v1/retrieval.json). All runs use 24 synthetic topics, three orderings and two history sizes (96 and 384 turns). Each system receives the same user statements.

### 1. Raw retrieval (curation off, v2 native Python at 384 turns)

Measured on Windows x64, Python 3.14.9, `onnxruntime` 1.32.0, `tokenizers` 0.23.3, `numpy` 2.5.5, Hermes 1.1.2, Mem0 2.2.1 local:

| System (384 turns, raw retrieval) | Revision first (@1) | Revision in top 3 (@3) | Old ahead | Both versions (@3) | MRR@3 | Warm p50 / p95 |
|---|---:|---:|---:|---:|---:|---:|
| Ellie semantic (v2 Python) | 27/72 | 65/72 | 39/72 | 54/72 | 0.630 | 4.9 / 6.2 ms |
| Ellie keyword (v2 Python) | 26/72 | 48/72 | 24/72 | 45/72 | 0.505 | 0.9 / 1.1 ms |
| Mem0 2.2.1 local | 33/72 | 48/72 | 21/72 | 48/72 | 0.562 | 7.1 / 11.0 ms |
| Hermes 1.1.2 history | 24/72 | 42/72 | 18/72 | 39/72 | 0.444 | 1.7 / 2.3 ms |

Ranking counts match the archived [v1 .NET bridge run](benchmarks/results/v1/report.md) identically while warm median lookup dropped from `41.1 ms` to `4.9 ms` (semantic) and `32.1 ms` to `0.9 ms` (keyword) after removing the external bridge process. With curation off, Ellie semantic still ranks the older statement ahead of the revision in **39/72** current-value trials, and all seven top-three misses remain cross-language queries (`ride`, `scarf`, `tent`). These are evidence rankings on repeated synthetic topics; end-to-end answer accuracy is unmeasured.

### 2. Recorded proposal replay vs. live automatic curation (Ellie only)

The lifecycle track evaluates Ellie on three independent synthetic profiles (two seven-turn sessions each: English, Portuguese and language-switch; 18 labeled claims, 18 distractors, 6 corrections, 6 opt-outs, 3 targeted erasures). The other systems were evaluated on raw retrieval only.

| Lifecycle track (v2 native Python) | Labeled claims | Distractors promoted | Corrections linked / stale | Opening prompt updated | Opt-outs excluded | Erased / controls kept | Provider usage |
|---|---:|---:|---:|---:|---:|---:|---|
| **Recorded proposal replay** (offline against v1 tape) | 18/18 | 0/18 | 6/6 · 0/6 | 6/6 | 6/6 | 3/3 · 9/9 | 0 tokens (deterministic engine check) |
| **Live curation** (`deepseek-v4.1-flash`, OpenCode Go, 6 batches) | 18/18 | 0/18 | 6/6 · 0/6 | 6/6 | 6/6 | 3/3 · 9/9 | 10,283 total tokens · 3.42 s median |

### Earlier single-message comparison

Re-verified on native Python and Hermes 1.1.2 with identical ranks to the historical v1 baseline: on the 12-query synthetic follow-up (raw messages, curation off), Ellie semantic and local Mem0 both retrieved the intended user original in the top three for 11/12 queries (MRR@3 `0.917`), native Hermes `search_messages` for 6/12 (`0.458`), and Ellie keyword-only for 5/12 (`0.417`). [See the fixtures, echoing-reply checks, cross-language misses and reproduction commands](benchmarks/README.md).

[Integration checks](docs/testing.md) · [Storage and worker design](docs/design.md) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)

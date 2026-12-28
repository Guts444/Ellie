# Verification

The [memory evaluation suite](../benchmarks/evaluation/README.md) includes a separate scoring test and offline replay of recorded model proposals. The integration checks below exercise the plugin directly.

Use Python 3.11 or 3.14 from a Hermes 1.1.0+ environment (verified on Hermes 1.1.0, 1.1.1 and 1.1.2). Run from the repository root with both plugin variants built (`python tools/build.py` and `python tools/build.py --keyword-only`). Point `PYTHONPATH` at a Hermes checkout if it is not already importable.

```bash
python -W error::ResourceWarning -B tests/integration.py dist/ellie
python -W error::ResourceWarning -B tests/integration.py dist-keyword/ellie
hermes plugins validate --require-sdk ./ellie
```

Run the setup checks separately. The first suite covers cancellation, changing settings during setup, download integrity (including size caps and HTTPS-only redirects), corrupted local model repair, bundled-vs-corrupt-profile candidate agreement without deleting user files, lean-install YAML loading (`ruamel.yaml` without `PyYAML`), `tokenizers 0.x`/`1.x` compatibility, single static auxiliary task reload hygiene, `auxiliary.ellie_curator` routing override pauses and resumption, custom provider credential removal/rotation vs deliberately keyless local servers, per-`(port, model)` localhost queue isolation with parked legacy rows, late-completion discard after deselection, empty custom endpoint rejection, safe endpoint redaction and built-in/OAuth disclosures, `cli_prefix` propagation, disabling curation and keeping queued work with the selected model.

```bash
python -B tests/wizard.py
python -B tests/hermes_wizard.py in_process
python -B tests/hermes_wizard.py in_process --alternate
python -B tests/hermes_wizard.py in_process --lifecycle
python -B tests/hermes_wizard.py host
python -B tests/hermes_wizard.py host --alternate
python -B tests/hermes_wizard.py host --lifecycle
```

The Hermes checks run in separate processes with temporary profiles, synthetic credentials and a loopback model. They exercise the SDK command, simulated picker input, plugin reload, a captured turn, the turn-end hook and a SQLite fact read, plus `--lifecycle` checks covering zero-probe status/curation, reload task cleanup, `auxiliary.ellie_curator` routing override pauses (with and without reload), unnamed and named custom credential removal, deliberately keyless custom local servers, memory-provider and model switches without burning queue retry attempts, credential rotation, late-completion discard after mid-flight deselection with clean resumption, and unload during a slow/late model completion. They verify the requested URL, model, `temperature=0`, credential and fact. They do not measure extraction quality or certify every provider. Use the installed Hermes runtime for these checks. A development checkout pointed at a new temporary profile may bootstrap an isolated runtime during plugin discovery, exceeding the plugin worker timeout. Hermes may query model catalogs during interactive provider selection.

The integration suite uses fresh temporary Hermes homes and deterministic synthetic data (zero private profiles, credentials, or external network calls). Forty-five tests cover:

- SDK discovery, tool routing, indexed recall after restart, corrections, source erasure, and multi-turn same-session dependency erasure.
- Hermes turn transforms (multimodal suffixes, `/skill` scaffolding, joint redaction, receipt-matched delayed duplicate turns), interrupted-retry and ambiguous note ownership.
- Pinned `generation` and null-generation rejection, write-path erase gating and notice latching, opt-outs and fenced diagnostics, episode and note prompt-injection hardening, and source-role filtering of opening episode briefs.
- Route-scoped backlog and fact isolation, profile `.env` and routed-profile request-boundary credentials, malformed `curation.json` handling, time filtering, profile and gateway boundaries, invalid evidence, multi-source superseding and session-switch races.
- Concurrent claims, shutdown lease release and expired-lease backoff, absolute HTTP deadline enforcement on slow streams, identifier boundaries and preemptible indexing, curation after a skipped turn, delayed sync during a newer turn, and background operation against a loopback HTTP server.
- Legacy `.NET` (`q8-mean-l2-v1`) vector cache migration, incremental interrupted/resumed reindexing, upgraded-vs-fresh retrieval consistency, and `generation`-guarded reindexing on concurrent erasure.
- Missing optional ML dependencies without file hashing, corrupted model checksum caching without repeated hashing, stdlib-only isolated (`python -ISB`) keyword operation, and privacy-safe `diagnostics` CLI checks before and after DB creation.
- Wall-clock recall deadline enforcement during slow model initialization and slow inference, single-flight model initialization without duplicate loads, concurrent capture and metadata reads remaining responsive during semantic stalls, non-hanging shutdown during slow init/inference, late-result discarding after deletion or correction, clean SQLite connection teardown with zero `ResourceWarning`s, complete in-memory cache/worker reference cleanup on same-engine and external erasure, and staged replacement with rollback, recursive tree validation, explicit runtime module checks, and PowerShell wrapper parity in `tools/build.py` and `build.ps1`.

Both build variants pass on the native Python engine (tested on Windows x64 with Python 3.11 and Python 3.14). The SDK validator checks the source folder (`./ellie`). A built semantic folder (`dist/ellie`) additionally contains `THIRD_PARTY_NOTICES.md`, `requirements-semantic.txt`, and the pinned ONNX model, tokenizer, and `provenance.json`.

## Optional live check

Only run this with authorization to consume OpenCode Go usage. Supply `ELLIE_OPENCODE_GO_API_KEY` or `OPENCODE_GO_API_KEY` through the test process environment. Do not put a key in source or a tracked fixture.

```bash
python -B tests/live.py --live
```

The test sends synthetic messages through the real Hermes memory manager and runs DeepSeek V4.1 Flash as the background curator. The assistant replies are fixed fixtures. No chat model, manual memory tool call, personal history or active user profile is needed. The test checks the database and recalled context, not a model-generated final answer.

Observed on the semantic build in earlier acceptance runs (two runs with two requests each):

- English and Portuguese preferences were selected. An unsupported location in an assistant reply and a third-party quotation did not become user facts.
- The excluded message was absent, and a shared fictional joke appeared in a new session as an episode.
- A later correction replaced the previous fruit preference under the same key while preserving the prior revision.
- The key chosen for the language preference varied between runs. Exact key reuse is a model decision. The checks deliberately test meaning and links instead of hardcoding a generated key.

These are small acceptance fixtures. They do not establish extraction precision on natural transcripts. See [retrieval evaluation](../benchmarks/README.md) for the independent offline comparison.

# Verification

The [memory evaluation suite](../benchmarks/evaluation/README.md) includes a separate scoring test and offline replay of recorded model proposals. The integration checks below exercise the plugin directly.

Use Python 3.11 or 3.14 from a Hermes 1.1.1 environment. Run from the repository root with both plugin variants built (`python tools/build.py` and `python tools/build.py --keyword-only`). Point `PYTHONPATH` at a Hermes checkout if it is not already importable.

```bash
python -W error::ResourceWarning -B tests/integration.py dist/ellie
python -W error::ResourceWarning -B tests/integration.py dist-keyword/ellie
hermes plugins validate --require-sdk ./ellie
```

The integration suite uses fresh temporary Hermes homes and deterministic synthetic data (zero private profiles, credentials, or external network calls). Forty-four tests cover:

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

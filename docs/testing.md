# Verification

The [memory evaluation suite](../benchmarks/evaluation/README.md) includes a separate scoring test and offline replay of recorded model proposals. The integration checks below exercise the plugin directly.

Use Python from a Hermes 1.1.1 checkout. Run from the repository root with both plugin variants built. Point `PYTHONPATH` at the checkout if it is not already importable.

```powershell
python -B tests/integration.py dist/ellie
python -B tests/integration.py dist-keyword/ellie
hermes plugins validate --require-sdk ./ellie
```

The integration suite uses a fresh temporary Hermes home and deterministic synthetic data. Thirty tests cover SDK discovery, tool routing, indexed recall after restart, corrections, source erasure, multi-turn same-session dependency erasure, Hermes turn transforms (multimodal suffixes, `/skill` scaffolding, joint redaction, receipt-matched delayed duplicate turns), interrupted-retry and ambiguous note ownership, pinned `generation` and null-generation rejection, write-path erase gating and notice latching, opt-outs and fenced diagnostics, episode and note prompt-injection hardening, source-role filtering of opening episode briefs, route-scoped backlog/fact isolation, profile `.env` and routed-profile request-boundary credentials, malformed `curation.json` handling, time filtering, profile and gateway boundaries, invalid evidence, multi-source superseding and session-switch races, concurrent claims, shutdown lease release and expired-lease backoff, absolute HTTP deadline enforcement on slow streams, identifier boundaries and preemptible indexing, curation after a skipped turn, delayed sync during a newer turn, and background operation against a loopback HTTP server. Both build variants passed on Windows x64. The SDK validator checks the source folder. A published folder additionally contains native executables, runtime libraries, `THIRD_PARTY_NOTICES.md`, and optionally a large tokenizer vocabulary.

## Optional live check

Only run this with authorization to consume OpenCode Go usage. Supply `ELLIE_OPENCODE_GO_API_KEY` or `OPENCODE_GO_API_KEY` through the test process environment. Do not put a key in source or a tracked fixture.

```powershell
python -B tests/live.py --live
```

The test sends synthetic messages through the real Hermes memory manager and runs DeepSeek V4.1 Flash as the background curator. The assistant replies are fixed fixtures. No chat model, manual memory tool call, personal history or active user profile is needed. The test checks the database and recalled context, not a model-generated final answer.

Observed on the semantic build in earlier acceptance runs (two runs with two requests each):

- English and Portuguese preferences were selected. An unsupported location in an assistant reply and a third-party quotation did not become user facts.
- The excluded message was absent, and a shared fictional joke appeared in a new session as an episode.
- A later correction replaced the previous fruit preference under the same key while preserving the prior revision.
- The key chosen for the language preference varied between runs. Exact key reuse is a model decision. The checks deliberately test meaning and links instead of hardcoding a generated key.

These are small acceptance fixtures. They do not establish extraction precision on natural transcripts. See [retrieval evaluation](../benchmarks/README.md) for the independent offline comparison.

# Ellie

**Personal memory for Hermes Agent, with inspectable verbatim evidence.** Ellie captures completed local conversations in a profile-local SQLite database, supports SQLite FTS5 plus optional local CPU ONNX semantic search (`intfloat/multilingual-e5-small`), tracks revision-linked corrections, separates shared moments from personal traits, and supports targeted forgetting.

## Quick start

Requires **Hermes 1.1.0+** and Python 3.11+. Start in a test profile (`-p <profile>`).

```bash
hermes plugins install ellie --enable
hermes plugins enable ellie
hermes ellie setup
```

(When installing directly from GitHub before catalog approval, replace `ellie` in step 1 with `Guts444/Ellie/ellie`.)

Restart Hermes after setup (or restart the shared gateway / Hermes Desktop after installing or updating Ellie on a multiplexed profile so each profile registers its `ellie_curator` task), then verify with `hermes ellie status` and `hermes memory status`.

## What Ellie registers

- **Memory provider:** `ellie` (captures completed turns on local CLI, TUI, GUI and Desktop sessions — including Hermes Desktop local-gateway DM sessions owned by the local OS user — while isolating against external messaging platforms, group chats, threads, detached chats, peer Bot Chats, cross-profile namespaces, subagents and cron jobs; injects a bounded opening brief and per-turn `prefetch` recall; exposes `ellie_search` and `ellie_note` tools).
- **Hook:** `on_session_end` (wakes opt-in background curation on local CLI/TUI/GUI/Desktop turns without reading message bodies).
- **CLI commands:** `hermes ellie setup`, `hermes ellie status`.
- **Auxiliary task:** `ellie_curator` (updated from your confirmed wizard selection across any auxiliary-capable Hermes provider or local server; preserves independent `auxiliary.ellie_curator.reasoning_effort` and `timeout`, and pauses cleanly without consuming retries if `config.yaml` sets an explicit routing override, changes models/endpoints, or drops an expected credential). Local capture, recall, manual `ellie_note` and forgetting stay usable independently of curator availability.

## Disclosures

- **Network activity:** Zero network requests by default. Choosing semantic recall during interactive `hermes ellie setup` asks before downloading the pinned `intfloat/multilingual-e5-small` ONNX model and tokenizer (~135 MB) over HTTPS from `huggingface.co`, verified by pinned SHA-256 checksums and streaming size limits (no conversation text leaves the device). Enabling opt-in background curation sends bounded excerpts of eligible turns and up to 100 route-scoped active facts after an idle delay to the route you confirm (your selected Hermes provider/model, a direct `127.0.0.1` OpenAI-compatible server, or `opencode.ai`). The interactive provider picker may query model catalogs; plugin startup, `status` and background curation do not probe custom endpoints.
- **Storage & config reads:** Stores its plaintext SQLite database (`ellie.sqlite3`), `curation.json` and optional downloaded model cache under `<HERMES_HOME>/plugin-data/ellie`. Reads `<HERMES_HOME>/config.yaml` to verify active memory selection, detect `auxiliary.ellie_curator` routing overrides, and inspect non-secret custom-provider declarations. Never reads `.env`, `auth.json`, browser profiles or OS keychains directly; optional `ELLIE_OPENCODE_GO_API_KEY` / `OPENCODE_GO_API_KEY` credentials are resolved through Hermes's public SDK `Services.secrets` API.
- **Runtime:** Uses bounded in-process daemon threads for CPU embedding and optional idle curation, stopped cleanly on shutdown/unload. Runs no shell commands, no external daemon, no telemetry and no self-updater.

## Full documentation & evaluation

See the [repository README](https://github.com/Guts444/Ellie/blob/main/README.md), [design & privacy limits](https://github.com/Guts444/Ellie/blob/main/docs/design.md), and [v2 native Python evaluation](https://github.com/Guts444/Ellie/blob/main/benchmarks/results/v2/report.md) (4.9 ms median lookup at 384 turns on raw semantic retrieval; 18/18 labeled claims, 0/18 distractor promotions, 6/6 linked corrections and 3/3 targeted erasures in both offline recorded replay and live `deepseek-v4.1-flash` curation).

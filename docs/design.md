# Design and limits

## Who owns the data

One Hermes memory manager gets one Python provider. Its child process communicates over standard input and output using newline-delimited JSON. There is no listening database server. Python resolves the optional profile-scoped credential during `initialize()` (reading `<profile>/.env` first and refusing the launch environment for routed profiles). Both `engine.py` and `manage.py` launch the child with a minimal environment allowlist and an absolute data directory.

The authoritative data is in `plugin-data/ellie/ellie.sqlite3` under the profile. Timestamps represent when Hermes supplied a completed turn. Event dates can be different. Each stable fact key has at most one active revision. Sources link each revision to literal user evidence. Corrections supersede previous rows, and expiry archives them. The vector cache can be rebuilt from the originals. `initialize()` pins the database `generation` upfront, and `capture` fails closed if `generation` is missing or advances after external erasure.

## Background work

```mermaid
sequenceDiagram
    participant H as Hermes
    participant P as Python provider
    participant S as SQLite engine
    participant M as Curator model
    H->>P: Completed user and assistant text
    P->>S: Commit originals, dependencies and route-tagged queue item
    P-->>H: Return without waiting for model
    P->>S: Claim an idle batch for current route with a revision
    P->>M: Bounded excerpts and route-scoped current facts
    M-->>P: Proposed evidence and episode
    P->>S: Validate lease, revision, boundaries and literal sources
    S-->>P: Commit, reject stale result, or back off expired lease
```

Eligible messages enter the queue only when curation is enabled and are tagged with the active provider route (`localhost` or `opencode-go`). The worker resumes after a restart, sleeps until woken or until the next scheduled retry when idle, and releases any active lease on shutdown. Active-turn markers expire after five minutes in case an interrupted session fails to sync, are heartbeated during tool calls on lengthy turns, and are cleared on session switches. A two-minute lease covers at most eight turns from one session, and HTTP requests enforce a hard 60-second wall-clock deadline well inside the lease. Lease expiry increments the failure counter with exponential backoff (pausing after four failures), preventing tight retry loops. New turns invalidate in-flight work. An HTTP request may finish and incur usage even when its result is discarded.

The model gets up to 2,000 characters per message, source times, relative-day references and up to 100 active facts clipped to 300 characters each. Fenced code (backticks or tildes, closed or unclosed) and recognized diagnostic lines are stripped from curation input; diagnostic lines inside fenced code do not drop the stored turn, while recognized secret patterns skip capture entirely. A long message may lose the middle.

Proposals need 1–2 literal user quotes aligned to word boundaries without stripping leading clause negation, and minimum model-reported scores of 0.70 importance and 0.85 confidence. Both `max(sourceId)` and `min(sourceId)` are checked against prior `through_id` for the key so multi-source batches cannot reuse an older superseded message to override a newer correction. An episode needs substantive user evidence (at least 10 non-whitespace characters for automatic curation) and at most two brief assistant quotes (up to 160 characters each); opening system-prompt briefs render only user-quoted episode lines. Unsupported individual proposals are dropped. Invalid envelopes, request failures, expired leases and processing exceptions leave work pending with backoff and pause after four failures until an owner runs `retry`. A valid empty result completes a batch.

## Retrieval

Local multilingual E5 uses query and passage prefixes, attention-mask mean pooling and normalized vectors. SQLite FTS5 supplies a lexical candidate list. Semantic candidates above the cosine cutoff (`0.72`) retain their similarity gaps. Token-bounded lexical coverage adds bounded support, token-bounded code/part identifiers (mixed letters+digits or underscore tokens, excluding bare numbers/years) get a calibrated `+0.15` bonus, and user-authored originals are mildly preferred over assistant echoes (`0.92` weight on assistant messages). Scores are ranking hints.

A bounded, cache-stable opening brief (omitting volatile second counters) supplies personal facts and user-quoted shared moments at session opening, and both opening and post-compression `prefetch()` briefs are JSON-quoted as untrusted data. Small talk skips topical recall. A conversation-time question can filter stored messages by their dates. Mentioning an event date alone does not filter by message date. Corrections linked to selected evidence precede old excerpts. The chat model still interprets the evidence.

Vector indexing in `queue_prefetch` runs in preemptible 4-chunk slices with a 2.5-second budget, and `EllieMemory.lock` is never held across engine IPC so foreground turns and Hermes's 5-second shutdown drain are not blocked behind CPU embedding.

## Privacy and retention

- Use a dedicated single-owner profile. Local primary CLI, TUI, GUI and Desktop sessions share memory across directories. Gateway identities, subagents, branched/child sessions carrying `parent_session_id`, and scheduled jobs are outside this preview. Ellie does not implement separate project memory or owner identity verification.
- The database is plaintext, including user messages, final replies and their indexes. There is no automatic deletion. Pasted code, attachments flattened into text and material repeated in a reply can persist. Credential, diagnostic and opt-out filters are best effort. Avoid putting secrets in chat.
- Recall enters the chat model's prompt even with curation off. Enabling OpenCode Go independently sends excerpts and `opencode-go`-scoped facts to the remote curator. Queue items stay with their original provider. OpenCode Go receives only active facts tagged `opencode-go` by default. Setting `"share_existing_facts": true` also includes active facts with no provider tag, such as manual notes saved while curation was off. Facts tagged `localhost` and the localhost queue remain local under either setting. Use `manage.py clear-queue --confirm` or a fresh profile when changing trust boundaries. A local server can itself forward requests.
- Forgetting follows tracked sources, session-cumulative recalls and forward same-session reply dependencies. Shared sources can cause multiple facts to be removed, and later replies in the same session after a recalled source are also removed. Independent repetitions in other sessions, history in an open session and copies outside the database (Hermes `state.db`, cached prompts, `MEMORY.md`) may survive. Close sessions before administrative changes. Logical deletion does not guarantee forensic erasure.
- Treat memory as untrusted. Literal matching verifies that words occurred on word boundaries without stripping simple leading negation. It cannot prove who a quotation refers to, detect complex negation or establish that a fact is true. A model can still select a misleading quote or choose a different key. No destructive operation is registered as a model-facing tool.

## Engineering tradeoffs

SQLite and CPU inference eliminate a separate embedding service. A self-contained .NET publish adds package size and one process per manager. Retrieval enumerates eligible documents and compares cached vectors on CPU. Large-history performance, non-AVX-512 CPU inference speed for the pinned `qint8_avx512_vnni` graph, `plugins.isolation: host` end-to-end IPC, and multi-user use have not been established. Coverage may initially be partial. A missing encoder or timeout leaves keyword retrieval available.

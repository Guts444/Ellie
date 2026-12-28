# Design and limits

## Who owns the data

One Hermes memory manager gets one Python provider. Its child process communicates over standard input and output using newline-delimited JSON. There is no listening database server. Python holds the optional model credential. The child receives a small environment allowlist and an absolute data directory.

The authoritative data is in `plugin-data/ellie/ellie.sqlite3` under the profile. Timestamps represent when Hermes supplied a completed turn. Event dates can be different. Each stable fact key has at most one active revision. Sources link each revision to literal user evidence. Corrections supersede previous rows, and expiry archives them. The vector cache can be rebuilt from the originals.

## Background work

```mermaid
sequenceDiagram
    participant H as Hermes
    participant P as Python provider
    participant S as SQLite engine
    participant M as Curator model
    H->>P: Completed user and assistant text
    P->>S: Commit originals, dependencies and queue item
    P-->>H: Return without waiting for model
    P->>S: Claim an idle batch with a revision
    P->>M: Bounded excerpts and current facts
    M-->>P: Proposed evidence and episode
    P->>S: Validate lease, revision and literal sources
    S-->>P: Commit or reject stale result
```

Eligible messages enter the queue only when curation is enabled. The worker resumes after a restart. Active-turn markers expire after five minutes in case an interrupted session fails to sync. A two-minute lease covers at most eight turns from one session. Other managers see the lease and defer. New turns invalidate in-flight work. An HTTP request may finish and incur usage even when its result is discarded.

The model gets up to 2,000 characters per message, source times, relative-day references and up to 100 active facts clipped to 300 characters each. Fenced code and recognized diagnostic lines are stripped from curation input. A long message may lose the middle. The original remains searchable.

Proposals need exact user evidence and minimum model-reported scores of 0.70 importance and 0.85 confidence. An episode needs at least one user quote and can include quoted assistant text. Unsupported individual proposals are dropped. Invalid envelopes, request failures and processing exceptions leave work pending with backoff. After four failures the batch pauses until an owner retries it. A valid empty result completes a batch.

## Retrieval

Local multilingual E5 uses query and passage prefixes, attention-mask mean pooling and normalized vectors. SQLite FTS5 supplies a lexical candidate list. Semantic candidates above the cosine cutoff retain their similarity gaps. Lexical coverage adds bounded support and identifier matches get a larger bonus. Scores are ranking hints.

A bounded brief supplies personal facts and shared moments at session opening. Small talk skips topical recall. A conversation-time question can filter stored messages by their dates. Mentioning an event date alone does not filter by message date. Corrections linked to selected evidence precede old excerpts. The chat model still interprets the evidence.

## Privacy and retention

- Use a dedicated single-owner profile. Local primary CLI, TUI, GUI and Desktop sessions share memory across directories. Gateway identities, subagents and scheduled jobs are outside this preview. Ellie does not implement separate project memory or owner identity verification.
- The database is plaintext, including user messages, final replies and their indexes. There is no automatic deletion. Pasted code, attachments flattened into text and material repeated in a reply can persist. Credential, diagnostic and opt-out filters are best effort. Avoid putting secrets in chat.
- Recall enters the chat model's prompt even with curation off. Enabling OpenCode Go independently sends excerpts and current facts to the remote curator. A local server can itself forward requests. Switching a profile from local to remote can expose previously saved facts and queued turns. Use a fresh profile when changing trust boundaries.
- Forgetting follows tracked sources and reply dependencies. Shared sources can cause multiple facts to be removed. Independent repetitions, history in an open session and copies outside the database may survive. Close sessions before administrative changes. Logical deletion does not guarantee forensic erasure.
- Treat memory as untrusted. Literal matching verifies that words occurred. It cannot prove who a quotation refers to, detect all negation or establish that a fact is true. A model can select a misleading substring or choose the wrong key. No destructive operation is registered as a model-facing tool.

## Engineering tradeoffs

SQLite and CPU inference eliminate a separate embedding service. A self-contained .NET publish adds package size and one process per manager. Retrieval enumerates eligible documents and compares cached vectors on CPU. Large-history performance and multi-user use have not been established. Coverage may initially be partial. A missing encoder or timeout leaves keyword retrieval available.

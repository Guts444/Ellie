"""In-process pure-Python local memory engine for Ellie."""

from __future__ import annotations

import os
import time
from pathlib import Path
from threading import Event, Lock
from typing import Any

from .brief import MemoryBrief, is_small_talk
from .embedder import (
    ENCODER_VERSION,
    REVISION,
    check_semantic_dependencies,
    default_embedder,
    dependency_versions,
    semantic_disabled_by_config,
)
from .recall import HybridMemory, RecallSelection, _RecallChangedError
from .store import ConversationStore, Evidence, Note, Proposal
from .temporal import now_local, to_unix_ms
from .temporal import stamp as temporal_stamp

RECALL_DEADLINE_SECONDS = 5.0


def _parse_notes(raw_notes) -> list[Note]:
    out: list[Note] = []
    for item in raw_notes or []:
        if isinstance(item, dict):
            out.append(
                Note(
                    str(item.get("key") or ""),
                    str(item.get("kind") or ""),
                    str(item.get("quote") or ""),
                )
            )
    return out


def _parse_evidence(raw_list) -> list[Evidence]:
    out: list[Evidence] = []
    for item in raw_list or []:
        if not isinstance(item, dict):
            raise ValueError("Invalid evidence entry")
        mid = item.get("messageId")
        quote = item.get("quote")
        if (
            isinstance(mid, bool)
            or not isinstance(mid, int)
            or not isinstance(quote, str)
        ):
            raise ValueError("Invalid evidence fields")
        out.append(Evidence(mid, quote))
    return out


def _parse_proposals(raw_facts) -> list[Proposal]:
    out: list[Proposal] = []
    for item in raw_facts or []:
        if not isinstance(item, dict):
            raise ValueError("Invalid fact proposal")
        key = item.get("key")
        kind = item.get("kind")
        importance = item.get("importance")
        confidence = item.get("confidence")
        ttl_days = item.get("ttlDays", 0)
        sources = _parse_evidence(item.get("sources") or [])
        if (
            not isinstance(key, str)
            or not isinstance(kind, str)
            or isinstance(importance, bool)
            or not isinstance(importance, (int, float))
            or isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or isinstance(ttl_days, bool)
            or not isinstance(ttl_days, int)
        ):
            raise ValueError("Invalid fact proposal fields")
        out.append(
            Proposal(
                key=key,
                kind=kind,
                importance=float(importance),
                confidence=float(confidence),
                ttl_days=ttl_days,
                sources=sources,
            )
        )
    return out


def _embedder_diagnostics(
    embedder, *, verify: bool = False, profile_dir: Path | None = None
) -> dict[str, Any]:
    if embedder is not None and callable(getattr(embedder, "diagnostics", None)):
        return embedder.diagnostics(verify=verify)
    deps_ok, missing = check_semantic_dependencies()
    versions = dependency_versions()
    override = (os.environ.get("ELLIE_EMBEDDING_DIRECTORY") or "").strip()
    if semantic_disabled_by_config(profile_dir):
        reason = "disabled_in_settings"
        error = None
    elif override:
        reason = "missing_model_files"
        error = "The local memory model files are missing."
    else:
        reason = "keyword_only_build"
        error = None
    return {
        "retrievalMode": "keyword",
        "retrievalReason": reason,
        "model": {
            "revision": REVISION,
            "encoderVersion": ENCODER_VERSION,
            "activeModelId": None,
            "filesPresent": False,
            "state": "absent",
            "error": error,
        },
        "dependencies": {
            "available": deps_ok,
            "missing": missing,
            "versions": versions,
        },
    }


def diagnose_profile(
    home: str | Path,
    *,
    data_directory: str | Path | None = None,
    verify: bool = False,
) -> dict[str, Any]:
    """Inspect retrieval mode, dependencies, model availability, and indexing status without creating a DB."""
    directory = (
        Path(data_directory).resolve()
        if data_directory is not None
        else Path(home).resolve() / "plugin-data" / "ellie"
    )
    db_path = directory / "ellie.sqlite3"
    embedder = default_embedder(directory)
    base = _embedder_diagnostics(embedder, verify=verify, profile_dir=directory)
    if not db_path.is_file():
        return {
            **base,
            "indexing": {
                "totalDocuments": 0,
                "indexedDocuments": 0,
                "pendingDocuments": 0,
                "legacyVectors": 0,
                "legacyModels": [],
                "migrationNeeded": False,
            },
            "queue": {
                "pending": 0,
                "inFlight": 0,
                "deferred": 0,
                "paused": 0,
                "failures": 0,
            },
            "database": {
                "exists": False,
                "generation": None,
                "revision": None,
            },
        }
    with ConversationStore(db_path) as store:
        gen, rev = store.meta_snapshot()
        active_model = base["model"]["activeModelId"]
        return {
            **base,
            "indexing": store.vector_index_stats(active_model),
            "queue": store.queue_status(),
            "database": {
                "exists": True,
                "generation": gen,
                "revision": rev,
            },
        }


class Engine:
    """In-process pure-Python engine exposing Ellie's JSON-compatible command surface."""

    def __init__(self, home: str | Path, *, data_directory: str | Path | None = None):
        if data_directory is not None:
            self.directory = Path(data_directory).resolve()
        else:
            self.directory = Path(home).resolve() / "plugin-data" / "ellie"
        self._state_lock = Lock()
        self._closed_event = Event()
        self._store: ConversationStore | None = None
        self._recall: HybridMemory | None = None
        self._closed = False

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _ensure_open(self) -> tuple[ConversationStore, HybridMemory]:
        with self._state_lock:
            if self._closed:
                raise RuntimeError("Ellie engine is closed")
            if self._store is None:
                self.directory.mkdir(parents=True, exist_ok=True)
                self._store = ConversationStore(self.directory / "ellie.sqlite3")
                self._recall = HybridMemory(
                    self._store, default_embedder(self.directory)
                )
            assert self._recall is not None
            return self._store, self._recall

    def _search_attempt(
        self,
        store: ConversationStore,
        recall: HybridMemory,
        *,
        session: str,
        query: str,
        brief_flag: bool,
        opening: bool,
        manual: bool,
        deadline: float,
        allow_semantic: bool,
        allow_index: bool,
        precomputed_query_vec: list[float] | None,
        precomputed_model_id: str | None,
        raise_on_change: bool,
    ) -> dict:
        store.maintain()
        generation, revision = store.meta_snapshot()
        now = now_local()
        now_ms = to_unix_ms(now)
        previous = (
            None if manual else store.previous_user_interaction((1 << 63) - 1, now_ms)
        )
        brief = (
            MemoryBrief.build(
                store,
                now,
                store.session_sources(session),
                3600,
                user_only_episodes=opening,
                maintain=False,
            )
            if (not manual and brief_flag)
            else MemoryBrief.empty()
        )
        parts: list[str] = []
        sources: set[int] = set(brief.source_ids)
        if previous is not None:
            if opening:
                parts.append(
                    f"Last eligible user contact: {temporal_stamp(previous.at)}.\n"
                )
            else:
                elapsed = int((now_ms - previous.at) / 1000)
                parts.append(
                    f"Last eligible user contact: {temporal_stamp(previous.at)}. "
                    f"Elapsed seconds: {elapsed}. Topic unknown.\n"
                )
            sources.add(previous.id)
        if brief.text:
            parts.append(brief.text + "\n")
        mode = ""
        recalled_count = len(brief.fact_ids) + (1 if brief.source_ids else 0)
        if manual or (not opening and not is_small_talk(query)):
            limit = 12 if manual else 6
            selected = recall.retrieve(
                query,
                limit,
                deadline=deadline,
                cancel=self._closed_event,
                allow_semantic=allow_semantic,
                allow_index=allow_index,
                maintain=False,
                expected_snapshot=(generation, revision),
                precomputed_query_vec=precomputed_query_vec,
                precomputed_model_id=precomputed_model_id,
                raise_on_change=raise_on_change,
            )
            mode = selected.mode
            brief_fact_set = set(brief.fact_ids)
            filtered_facts = [
                f for f in selected.current_facts if f.id not in brief_fact_set
            ]
            filtered_hits = [
                h
                for h in selected.hits
                if h.document.kind != "fact" or h.document.id not in brief_fact_set
            ]
            selected = RecallSelection(
                hits=filtered_hits,
                originals=selected.originals,
                current_facts=filtered_facts,
                period=selected.period,
                mode=selected.mode,
                now=selected.now,
                fact_sources=selected.fact_sources,
            )
            if selected.hits or selected.current_facts:
                parts.append(selected.render(10000 if manual else 5500))
                sources.update(selected.source_ids)
                recalled_count += len(selected.hits) + len(selected.current_facts)
        if self._closed_event.is_set():
            raise RuntimeError("Ellie engine is closed")
        cur_gen, cur_rev = store.meta_snapshot()
        if cur_gen != generation:
            if raise_on_change:
                raise _RecallChangedError(generation_changed=True)
            raise RuntimeError("Changed during recall")
        if cur_rev != revision:
            if raise_on_change:
                raise _RecallChangedError(generation_changed=False)
            raise RuntimeError("Changed during recall")
        return {
            "text": "".join(parts),
            "sources": sorted(sources),
            "generation": generation,
            "revision": revision,
            "mode": mode,
            "brief": bool(brief.text),
            "recalled": recalled_count,
        }

    def _search(
        self,
        store: ConversationStore,
        recall: HybridMemory,
        *,
        session: str,
        query: str,
        brief_flag: bool,
        opening: bool,
        manual: bool,
    ) -> dict:
        deadline = time.monotonic() + RECALL_DEADLINE_SECONDS
        try:
            return self._search_attempt(
                store,
                recall,
                session=session,
                query=query,
                brief_flag=brief_flag,
                opening=opening,
                manual=manual,
                deadline=deadline,
                allow_semantic=True,
                allow_index=True,
                precomputed_query_vec=None,
                precomputed_model_id=None,
                raise_on_change=True,
            )
        except _RecallChangedError as changed:
            if self._closed_event.is_set():
                raise RuntimeError("Ellie engine is closed") from None
            # Discard stale pre-change semantic hits/brief and refresh once from the new state.
            # After deletion (generation changed), never reuse old semantic results.
            # After correction (revision changed only), reuse cached/query vectors without new ONNX work.
            allow_sem = (
                not changed.generation_changed
                and changed.query_vec is not None
                and changed.model_id is not None
            )
            return self._search_attempt(
                store,
                recall,
                session=session,
                query=query,
                brief_flag=brief_flag,
                opening=opening,
                manual=manual,
                deadline=deadline,
                allow_semantic=allow_sem,
                allow_index=False,
                precomputed_query_vec=changed.query_vec if allow_sem else None,
                precomputed_model_id=changed.model_id if allow_sem else None,
                raise_on_change=False,
            )

    def _diagnostics(
        self,
        store: ConversationStore,
        recall: HybridMemory,
        *,
        verify: bool = False,
    ) -> dict[str, Any]:
        base = _embedder_diagnostics(
            recall.embedder, verify=verify, profile_dir=self.directory
        )
        gen, rev = store.meta_snapshot()
        active_model = base["model"]["activeModelId"]
        return {
            **base,
            "indexing": store.vector_index_stats(active_model),
            "queue": store.queue_status(),
            "database": {
                "exists": True,
                "generation": gen,
                "revision": rev,
            },
        }

    def _dispatch(self, op: str, fields: dict):
        store, recall = self._ensure_open()
        if op == "meta":
            gen, rev = store.meta_snapshot()
            return {"generation": gen, "revision": rev}
        if op == "diagnostics":
            return self._diagnostics(
                store, recall, verify=bool(fields.get("verify", False))
            )
        if op == "capture":
            return store.capture(
                str(fields.get("session") or ""),
                str(fields.get("user") or ""),
                str(fields.get("assistant") or ""),
                _parse_notes(fields.get("notes")),
                [int(x) for x in (fields.get("sources") or [])],
                fields.get("generation"),
                bool(fields.get("curate", False)),
                str(fields.get("route") or ""),
            )
        if op == "activity":
            store.activity(
                str(fields.get("token") or ""), bool(fields.get("active", False))
            )
            return {"ok": True}
        if op == "retry":
            store.retry()
            return {"ok": True}
        if op == "clear-queue":
            return store.clear_queue()
        if op == "claim":
            return store.claim(
                str(fields.get("route") or ""),
                bool(fields.get("shareExistingFacts", False)),
            )
        if op == "status":
            return store.queue_status()
        if op == "release":
            store.release(
                str(fields.get("token") or ""), bool(fields.get("failed", False))
            )
            return {"ok": True}
        if op == "apply":
            if "facts" not in fields or "episode" not in fields:
                raise ValueError("Missing facts or episode")
            return store.apply(
                str(fields.get("token") or ""),
                _parse_proposals(fields["facts"]),
                _parse_evidence(fields["episode"]),
                str(fields.get("route") or ""),
            )
        if op == "prefetch":
            return self._search(
                store,
                recall,
                session=str(fields.get("session") or ""),
                query=str(fields.get("query") or ""),
                brief_flag=bool(fields.get("brief", False)),
                opening=bool(fields.get("opening", False)),
                manual=False,
            )
        if op == "search":
            return self._search(
                store,
                recall,
                session=str(fields.get("session") or ""),
                query=str(fields.get("query") or ""),
                brief_flag=bool(fields.get("brief", False)),
                opening=bool(fields.get("opening", False)),
                manual=True,
            )
        if op == "index":
            maximum = int(fields.get("max") or 0)
            timeout = fields.get("timeout")
            deadline = (
                time.monotonic() + float(timeout) if timeout is not None else None
            )
            return {
                "pending": recall.index_pending(
                    maximum if maximum > 0 else 64,
                    deadline=deadline,
                    cancel=self._closed_event,
                )
            }
        if op == "history":
            return [
                m.to_wire()
                for m in store.search_history(str(fields.get("query") or ""), 30)
            ]
        if op == "forget-turn":
            store.forget_uncurated_turn(int(fields.get("id") or 0))
            self.invalidate_caches(min_generation=store.generation)
            return {"ok": True}
        if op == "facts":
            store.maintain()
            rows = store.facts(include_history=True, maintain=False)
            sources_by_fact = store.sources_map(f.id for f in rows)
            return [
                {
                    "fact": f.to_wire(),
                    "evidence": [e.to_wire() for e in sources_by_fact.get(f.id, ())],
                }
                for f in rows
            ]
        if op == "forget":
            fid = int(fields.get("id") or 0)
            if not any(f.id == fid for f in store.facts(include_history=True)):
                raise ValueError("Fact not found")
            store.forget_fact(fid)
            self.invalidate_caches(min_generation=store.generation)
            return {"ok": True}
        if op == "restore":
            store.restore_revision(int(fields.get("id") or 0))
            return {"ok": True}
        if op == "forget-all":
            store.forget_all()
            self.invalidate_caches(min_generation=store.generation)
            return {"ok": True}
        raise ValueError(f"Unknown op: {op}")

    def call(self, op: str, **fields):
        if self._closed_event.is_set():
            raise RuntimeError("Ellie engine is closed")
        try:
            return self._dispatch(op, fields)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError("Ellie engine failed: " + type(exc).__name__) from None

    def invalidate_caches(self, *, min_generation: int | None = None) -> None:
        """Clear in-memory document, vector, and matrix caches without blocking on the embedder."""
        with self._state_lock:
            store = self._store
            recall = self._recall
        if recall is not None:
            recall.clear_cache(min_generation=min_generation)
        if store is not None:
            store.clear_cache()

    def close(self) -> None:
        self._closed_event.set()
        with self._state_lock:
            self._closed = True
            recall, self._recall = self._recall, None
            store, self._store = self._store, None
        if recall is not None:
            recall.close()
        if store is not None:
            store.close()

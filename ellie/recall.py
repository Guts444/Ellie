"""Hybrid SQLite FTS5 + local multilingual E5 recall with bounded lexical and identifier support."""

from __future__ import annotations

import json
import math
import re
import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from threading import Event, Lock
from typing import Any

try:
    import numpy as _np
except ImportError:  # pragma: no cover - keyword-only fallback without numpy
    _np = None

from .brief import _terms as terms
from .embedder import EmbedderUnavailableError
from .store import (
    ConversationStore,
    Fact,
    MemoryDocument,
    StoredMessage,
    StoredVector,
    chunk_documents,
)
from .temporal import (
    MemoryPeriod,
    now_local,
)
from .temporal import describe as describe_message
from .temporal import stamp as temporal_stamp

_MESSAGE_TIME_RE = re.compile(
    r"(?i)\b(talk(?:ed)?|discuss(?:ed)?|said|told|conversation|chat|mentioned|spoke|"
    r"messages?|recap|conversamos|conversa|falamos|falei|disse|mensagens|comentamos|resumo)\b"
)
_IDENT_CANDIDATE_RE = re.compile(r"[^\W_][\w.-]*[^\W_]")
_WORD_RE = re.compile(r"[^\W_]+")
_MAX_CACHED_VECTORS = 8192


def _decode_vector(raw: bytes):
    if _np is not None:
        return _np.frombuffer(raw, dtype="<f4")
    return struct.unpack("<384f", raw)


def cosine(a, b) -> float:
    if len(a) != len(b) or len(a) == 0:
        return -1.0
    if _np is not None:
        va = _np.asarray(a, dtype=_np.float64)
        vb = _np.asarray(b, dtype=_np.float64)
        aa = float(_np.dot(va, va))
        bb = float(_np.dot(vb, vb))
        return (
            float(_np.dot(va, vb) / math.sqrt(aa * bb)) if aa > 0 and bb > 0 else -1.0
        )
    dot = aa = bb = 0.0
    for x, y in zip(a, b, strict=True):
        dot += x * y
        aa += x * x
        bb += y * y
    return dot / math.sqrt(aa * bb) if aa > 0 and bb > 0 else -1.0


class _RecallChangedError(RuntimeError):
    """Internal signal when database generation or revision changes during semantic wait."""

    def __init__(
        self,
        *,
        generation_changed: bool,
        query_vec: list[float] | None = None,
        model_id: str | None = None,
    ):
        super().__init__("Memory changed during recall.")
        self.generation_changed = generation_changed
        self.query_vec = query_vec
        self.model_id = model_id


@dataclass(frozen=True)
class MemoryHit:
    document: MemoryDocument
    score: float
    similarity: float | None
    match: str


@dataclass(frozen=True)
class RecallSelection:
    hits: list[MemoryHit]
    originals: list[StoredMessage]
    current_facts: list[Fact]
    period: MemoryPeriod
    mode: str
    now: datetime
    fact_sources: list[int]

    @property
    def source_ids(self) -> list[int]:
        seen: set[int] = set()
        out: list[int] = []
        for mid in (
            [m.id for m in self.originals]
            + [s for h in self.hits for s in h.document.sources]
            + list(self.fact_sources)
        ):
            if mid not in seen:
                seen.add(mid)
                out.append(mid)
        return out

    def evidence(self, message: StoredMessage) -> dict:
        chunk = None
        for hit in self.hits:
            if hit.document.kind == "message" and hit.document.id == message.id:
                chunk = hit.document.text
                break
        prefix = message.role + ": "
        if chunk is not None and chunk.startswith(prefix):
            chunk = chunk[len(prefix) :]
        excerpt = (
            (chunk if chunk is not None else message.content[:1600])
            if len(message.content) > 1600
            else None
        )
        return describe_message(message, self.now, excerpt)

    def render(self, budget: int) -> str:
        parts: list[str] = []
        total = 0

        def add(label: str, value: dict) -> None:
            nonlocal total
            line = (
                label
                + "\n"
                + json.dumps(value, ensure_ascii=False, separators=(",", ":"))
                + "\n"
            )
            if total + len(line) <= budget:
                parts.append(line)
                total += len(line)

        add(
            "Recall selection (app metadata):",
            {
                "Mode": self.mode,
                "Interpretation": self.period.interpretation,
                "Now": self.now.isoformat(),
            },
        )
        for f in self.current_facts[:12]:
            add(
                "Current evidence-backed fact; overrides older excerpts:",
                {
                    "Id": f.id,
                    "Key": f.key,
                    "Text": f.text,
                    "State": f.state,
                    "SaidAt": temporal_stamp(f.at),
                    "ValidityUntil": temporal_stamp(f.until) if f.until > 0 else None,
                },
            )
        for h in [x for x in self.hits if x.document.kind != "message"][:4]:
            add(
                "Conversation episode; derived summary, inspect originals:"
                if h.document.kind == "episode"
                else "Retrieved fact; state and date matter:",
                {
                    "Id": h.document.id,
                    "Text": h.document.text,
                    "State": h.document.state,
                    "SourceIds": list(h.document.sources),
                    "SaidAt": temporal_stamp(h.document.at),
                    "Match": h.match,
                },
            )
        for m in self.originals:
            add(
                "Original conversation evidence (speaker attribution required):",
                self.evidence(m),
            )
        return "".join(parts)


class HybridMemory:
    def __init__(self, store: ConversationStore, embedder=None):
        self.store = store
        self.embedder = embedder
        self.status = "Keyword recall"
        self._cache_lock = Lock()
        self._cache_model: str | None = None
        self._cache_generation: int = -1
        self._min_valid_generation: int = 0
        self._cache_db_version: tuple[int, int] | None = None
        self._cache_all_indexed: bool = False
        self._cache_vectors: dict[str, StoredVector] = {}
        self._matrix_key: tuple[tuple[str, str], ...] | None = None
        self._matrix_fast_version: tuple[int, int] | None = None
        self._matrix: Any = None
        self._matrix_norms: Any = None
        add_listener = getattr(self.store, "add_generation_listener", None)
        if callable(add_listener):
            add_listener(self._on_generation_change)

    def _on_generation_change(self, new_generation: int) -> None:
        self.clear_cache(min_generation=new_generation)

    def close(self) -> None:
        self.clear_cache()

    def clear_cache(self, *, min_generation: int | None = None) -> None:
        with self._cache_lock:
            if (
                min_generation is not None
                and min_generation > self._min_valid_generation
            ):
                self._min_valid_generation = min_generation
            self._cache_model = None
            self._cache_generation = -1
            self._cache_db_version = None
            self._cache_all_indexed = False
            self._cache_vectors.clear()
            self._matrix_key = None
            self._matrix_fast_version = None
            self._matrix = None
            self._matrix_norms = None

    def _clear_cache(self) -> None:
        self.clear_cache()

    def _load_cached_vectors(
        self,
        model_id: str,
        generation: int,
        db_version: tuple[int, int] | None,
        docs: Sequence[MemoryDocument],
    ) -> tuple[dict[str, StoredVector], bool]:
        with self._cache_lock:
            if generation < self._min_valid_generation:
                return {}, False
            if (
                db_version is not None
                and self._cache_model == model_id
                and self._cache_generation == generation
                and self._cache_db_version == db_version
                and self._cache_all_indexed
            ):
                return self._cache_vectors, True
            cache_valid = (
                self._cache_model == model_id and self._cache_generation == generation
            )
            if cache_valid and all(
                (v := self._cache_vectors.get(d.identity)) is not None
                and v.fingerprint == d.fingerprint
                for d in docs
            ):
                self._cache_db_version = db_version
                self._cache_all_indexed = True
                return self._cache_vectors, True

        fresh = {v.identity: v for v in self.store.recall_vectors(model_id)}
        live_ids = {d.identity for d in docs}
        all_indexed = all(
            (v := fresh.get(d.identity)) is not None and v.fingerprint == d.fingerprint
            for d in docs
        )
        # Re-check generation before populating the in-memory cache so late work after
        # an erasure cannot repopulate cleared vector references.
        current_gen = self.store.generation
        if current_gen != generation:
            self.clear_cache(min_generation=current_gen)
            return {}, False
        with self._cache_lock:
            if (
                generation >= self._min_valid_generation
                and len(fresh) <= _MAX_CACHED_VECTORS
            ):
                self._cache_model = model_id
                self._cache_generation = generation
                self._cache_db_version = db_version
                self._cache_all_indexed = all_indexed
                self._cache_vectors = {k: v for k, v in fresh.items() if k in live_ids}
                self._matrix_key = None
                self._matrix_fast_version = None
                self._matrix = None
                self._matrix_norms = None
            else:
                self._cache_model = None
                self._cache_generation = -1
                self._cache_db_version = None
                self._cache_all_indexed = False
                self._cache_vectors.clear()
                self._matrix_key = None
                self._matrix_fast_version = None
                self._matrix = None
                self._matrix_norms = None
        return fresh, all_indexed

    def _update_cached_vectors(
        self,
        model_id: str,
        generation: int,
        db_version: tuple[int, int] | None,
        rows: list[tuple[MemoryDocument, list[float]]],
        *,
        all_indexed: bool = False,
    ) -> None:
        if not rows:
            return
        current_gen = self.store.generation
        if current_gen != generation:
            self.clear_cache(min_generation=current_gen)
            return
        with self._cache_lock:
            if generation < self._min_valid_generation:
                return
            if self._cache_model != model_id or self._cache_generation != generation:
                self._cache_model = model_id
                self._cache_generation = generation
                self._cache_vectors.clear()
            if len(self._cache_vectors) + len(rows) > _MAX_CACHED_VECTORS:
                self._cache_model = None
                self._cache_generation = -1
                self._cache_db_version = None
                self._cache_all_indexed = False
                self._cache_vectors.clear()
                self._matrix_key = None
                self._matrix_fast_version = None
                self._matrix = None
                self._matrix_norms = None
                return
            for doc, vec in rows:
                self._cache_vectors[doc.identity] = StoredVector(
                    doc.identity, doc.fingerprint, struct.pack("<384f", *vec)
                )
            self._cache_db_version = db_version
            self._cache_all_indexed = all_indexed
            self._matrix_key = None
            self._matrix_fast_version = None
            self._matrix = None
            self._matrix_norms = None

    def _score_semantic_vectors(
        self,
        model_id: str,
        generation: int,
        eligible_docs: Sequence[MemoryDocument],
        cached: dict[str, StoredVector],
        q_vec: list[float],
        *,
        fast_version: tuple[int, int] | None = None,
    ) -> list[tuple[MemoryDocument, float]]:
        if not eligible_docs:
            return []
        if _np is None:
            return [
                (d, sim)
                for d in eligible_docs
                if (sim := cosine(q_vec, _decode_vector(cached[d.identity].raw)))
                >= 0.72
            ]
        q_arr = _np.asarray(q_vec, dtype=_np.float64)
        q_norm = float(_np.linalg.norm(q_arr))
        if q_norm <= 0:
            return []

        mat = None
        norms = None
        can_cache = len(eligible_docs) <= _MAX_CACHED_VECTORS
        mat_key = None
        if can_cache:
            with self._cache_lock:
                if (
                    fast_version is not None
                    and generation >= self._min_valid_generation
                    and self._cache_model == model_id
                    and self._cache_generation == generation
                    and self._matrix_fast_version == fast_version
                    and self._matrix is not None
                    and self._matrix_norms is not None
                    and len(self._matrix_norms) == len(eligible_docs)
                ):
                    mat = self._matrix
                    norms = self._matrix_norms
            if mat is None:
                mat_key = tuple((d.identity, d.fingerprint) for d in eligible_docs)
                with self._cache_lock:
                    if (
                        generation >= self._min_valid_generation
                        and self._cache_model == model_id
                        and self._cache_generation == generation
                        and self._matrix_key == mat_key
                        and self._matrix is not None
                        and self._matrix_norms is not None
                    ):
                        mat = self._matrix
                        norms = self._matrix_norms

        if mat is None or norms is None:
            mat = _np.stack(
                [_decode_vector(cached[d.identity].raw) for d in eligible_docs]
            ).astype(_np.float64)
            norms = _np.linalg.norm(mat, axis=1)
            if can_cache:
                current_gen = self.store.generation
                if current_gen != generation:
                    self.clear_cache(min_generation=current_gen)
                else:
                    if mat_key is None:
                        mat_key = tuple(
                            (d.identity, d.fingerprint) for d in eligible_docs
                        )
                    with self._cache_lock:
                        if (
                            generation >= self._min_valid_generation
                            and self._cache_model == model_id
                            and self._cache_generation == generation
                        ):
                            self._matrix_key = mat_key
                            self._matrix_fast_version = fast_version
                            self._matrix = mat
                            self._matrix_norms = norms

        dots = mat @ q_arr
        sims = _np.where(norms > 0, dots / (norms * q_norm), -1.0)
        return [
            (d, float(sim))
            for d, sim in zip(eligible_docs, sims, strict=True)
            if sim >= 0.72
        ]

    def _prepare_embedder(
        self,
        *,
        deadline: float | None = None,
        cancel: Event | None = None,
    ) -> str:
        if self.embedder is None:
            raise EmbedderUnavailableError(
                "Keyword-only mode", reason="keyword_only_build"
            )
        prepare = getattr(self.embedder, "prepare", None)
        if callable(prepare):
            return str(prepare(deadline=deadline, cancel=cancel))
        return str(self.embedder.model_id)

    def _embed_text(
        self,
        text: str,
        *,
        query: bool,
        deadline: float | None = None,
        cancel: Event | None = None,
    ) -> list[float]:
        try:
            return self.embedder.embed(
                text, query=query, deadline=deadline, cancel=cancel
            )
        except TypeError:
            return self.embedder.embed(text, query=query, deadline=deadline)

    def _index_core(
        self,
        model_id: str,
        docs: Sequence[MemoryDocument],
        cached: dict[str, StoredVector],
        generation: int,
        maximum: int,
        *,
        db_version: tuple[int, int] | None = None,
        deadline: float | None = None,
        cancel: Event | None = None,
        raise_on_timeout: bool = True,
        raise_on_stale: bool = True,
    ) -> int:
        if self.embedder is None:
            return 0
        pending = [
            d
            for d in docs
            if d.identity not in cached
            or cached[d.identity].fingerprint != d.fingerprint
        ]
        if not pending:
            self.store.prune_legacy_vectors(model_id, generation)
            return 0
        rows: list[tuple[MemoryDocument, list[float]]] = []
        timed_out = False
        for doc in pending[:maximum]:
            if cancel is not None and cancel.is_set():
                return 0
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break
            try:
                vec = self._embed_text(
                    doc.text, query=False, deadline=deadline, cancel=cancel
                )
            except TimeoutError:
                timed_out = True
                break
            rows.append((doc, vec))

        if cancel is not None and cancel.is_set():
            return 0

        if rows:
            finished_all = (len(rows) == len(pending)) and not timed_out
            saved = self.store.save_recall_vectors(
                model_id,
                generation,
                rows,
                prune_other_models=finished_all,
            )
            if not saved:
                self._clear_cache()
                if raise_on_stale:
                    raise _RecallChangedError(
                        generation_changed=(self.store.generation != generation)
                    )
                return 0
            for doc, vec in rows:
                cached[doc.identity] = StoredVector(
                    doc.identity, doc.fingerprint, struct.pack("<384f", *vec)
                )
            self._update_cached_vectors(
                model_id,
                generation,
                db_version,
                rows,
                all_indexed=finished_all,
            )

        if timed_out and raise_on_timeout:
            raise TimeoutError("Indexing deadline exceeded")
        return len(pending) - len(rows)

    def index_pending(
        self,
        max_chunks: int = 64,
        *,
        deadline: float | None = None,
        cancel: Event | None = None,
    ) -> int:
        if self.embedder is None:
            return 0
        if cancel is not None and cancel.is_set():
            return 0
        try:
            model_id = self._prepare_embedder(deadline=deadline, cancel=cancel)
        except (EmbedderUnavailableError, OSError):
            self.status = "Semantic model unavailable; keyword recall is active"
            return 0
        except TimeoutError:
            return 0

        try:
            generation = self.store.generation
            db_version, documents = self.store.recall_documents_cached()
            cached, all_indexed = self._load_cached_vectors(
                model_id, generation, db_version, documents
            )
            if all_indexed:
                self.store.prune_legacy_vectors(model_id, generation)
                return 0
            clamped = max(1, min(64, max_chunks))
            return self._index_core(
                model_id,
                documents,
                dict(cached),
                generation,
                clamped,
                db_version=db_version,
                deadline=deadline,
                cancel=cancel,
                raise_on_timeout=False,
                raise_on_stale=False,
            )
        except (EmbedderUnavailableError, OSError):
            self.status = "Semantic model unavailable; keyword recall is active"
            return 0
        except TimeoutError:
            return 0

    def retrieve(
        self,
        query: str,
        limit: int = 12,
        *,
        from_ms: int | None = None,
        until_ms: int | None = None,
        exclude_id: int | None = None,
        deadline: float | None = None,
        cancel: Event | None = None,
        allow_semantic: bool = True,
        allow_index: bool = True,
        maintain: bool = True,
        expected_snapshot: tuple[int, int] | None = None,
        precomputed_query_vec: list[float] | None = None,
        precomputed_model_id: str | None = None,
        raise_on_change: bool = False,
    ) -> RecallSelection:
        now = now_local()
        message_time_query = bool(_MESSAGE_TIME_RE.search(query))
        inferred = (
            MemoryPeriod.resolve(query, now)
            if message_time_query
            else MemoryPeriod(
                None,
                None,
                "No inferred message-date restriction; temporal words may describe an event rather than when it was discussed.",
            )
        )
        period = MemoryPeriod(
            from_ms if from_ms is not None else inferred.from_ms,
            until_ms if until_ms is not None else inferred.until_ms,
            "Explicit message-date bounds."
            if (from_ms is not None or until_ms is not None)
            else inferred.interpretation,
        )
        if (
            period.from_ms is not None
            and period.until_ms is not None
            and period.from_ms >= period.until_ms
        ):
            raise ValueError("The start date must precede the end date.")

        if maintain:
            self.store.maintain()
        if expected_snapshot is not None:
            generation, revision = expected_snapshot
        else:
            generation, revision = self.store.meta_snapshot()

        q_terms = terms(query)
        q_terms_lower = [t.lower() for t in q_terms]
        lexical_rows = (
            self.store.search_history(
                " ".join(q_terms), 30, period.from_ms, period.until_ms
            )
            if (q_terms or not query.strip())
            else []
        )
        lexical = {m.id: i for i, m in enumerate(lexical_rows)}

        # Determine whether semantic scoring will run before scanning all messages.
        active_model_id: str | None = None
        mode = "Keyword recall"
        want_semantic = (
            allow_semantic
            and bool(query.strip())
            and (precomputed_query_vec is not None or self.embedder is not None)
        )
        if want_semantic:
            if precomputed_query_vec is not None and precomputed_model_id:
                active_model_id = precomputed_model_id
            else:
                try:
                    active_model_id = self._prepare_embedder(
                        deadline=deadline, cancel=cancel
                    )
                except TimeoutError:
                    mode = "Keyword recall; semantic recall timed out"
                    active_model_id = None
                except (EmbedderUnavailableError, OSError):
                    mode = "Semantic model unavailable; keyword recall is active"
                    active_model_id = None

        db_version: tuple[int, int] | None = None
        if active_model_id is not None:
            db_version, all_docs = self.store.recall_documents_cached()
            docs: Sequence[MemoryDocument] = (
                all_docs
                if exclude_id is None
                else [d for d in all_docs if exclude_id not in d.sources]
            )
        else:
            docs_list: list[MemoryDocument] = []
            for m in lexical_rows:
                if m.content and (exclude_id is None or m.id != exclude_id):
                    docs_list.extend(
                        chunk_documents(
                            "message",
                            m.id,
                            f"{m.role}: {m.content}",
                            m.at,
                            "original",
                            [m.id],
                        )
                    )
            for d in self.store.recall_derived_documents():
                if exclude_id is None or exclude_id not in d.sources:
                    docs_list.append(d)
            docs = docs_list

        ranked: dict[str, tuple[MemoryDocument, float, float | None, str]] = {}

        def add(
            doc: MemoryDocument,
            score: float,
            similarity: float | None,
            match: str,
        ) -> None:
            if not period.contains(doc.at):
                return
            old = ranked.get(doc.identity)
            if old is not None:
                merged_match = old[3] if match in old[3] else f"{old[3]} + {match}"
                ranked[doc.identity] = (
                    doc,
                    old[1] + score,
                    similarity if similarity is not None else old[2],
                    merged_match,
                )
            else:
                ranked[doc.identity] = (doc, score, similarity, match)

        ident_seen: set[str] = set()
        identifiers: list[re.Pattern] = []
        for m in _IDENT_CANDIDATE_RE.finditer(query):
            tok = m.group(0)
            if len(tok) >= 3 and (
                (any(c.isalpha() for c in tok) and any(c.isdigit() for c in tok))
                or "_" in tok
            ):
                key = tok.lower()
                if key not in ident_seen:
                    ident_seen.add(key)
                    identifiers.append(
                        re.compile(
                            r"(?<![\w-])" + re.escape(tok) + r"(?![\w-])",
                            re.IGNORECASE,
                        )
                    )
                    if len(identifiers) >= 8:
                        break

        def lexical_bonus(doc: MemoryDocument, rank: int) -> float:
            body = f"{doc.text} {doc.key}"
            if any(rx.search(body) for rx in identifiers):
                return 0.15 / (1.0 + 0.01 * rank)
            body_tokens = {m.group(0).lower() for m in _WORD_RE.finditer(body)}
            coverage = sum(1 for t in q_terms_lower if t in body_tokens) / max(
                len(q_terms_lower), 1
            )
            return (0.003 + 0.015 * coverage) / (1.0 + 0.05 * rank)

        for doc in docs:
            if doc.kind == "message" and doc.id in lexical:
                add(doc, lexical_bonus(doc, lexical[doc.id]), None, "keyword")

        derived = []
        for doc in docs:
            if doc.kind == "message":
                continue
            low_text = doc.text.lower()
            low_key = doc.key.lower()
            cnt = sum(1 for w in q_terms_lower if w in low_text or w in low_key)
            if cnt > 0:
                derived.append((doc, cnt))
        derived.sort(key=lambda item: item[1], reverse=True)
        for idx, (doc, _) in enumerate(derived[:30]):
            add(doc, lexical_bonus(doc, idx), None, "keyword")

        q_vec: list[float] | None = precomputed_query_vec
        if active_model_id is not None:
            try:
                cached, all_indexed = self._load_cached_vectors(
                    active_model_id, generation, db_version, docs
                )
                remaining = 0
                if not all_indexed:
                    cached = dict(cached)
                    if allow_index and precomputed_query_vec is None:
                        ordered = sorted(
                            docs,
                            key=lambda d: (
                                d.kind == "message" and d.id in lexical,
                                d.kind != "message",
                                d.at,
                            ),
                            reverse=True,
                        )
                        remaining = self._index_core(
                            active_model_id,
                            ordered,
                            cached,
                            generation,
                            64,
                            db_version=db_version,
                            deadline=deadline,
                            cancel=cancel,
                            raise_on_timeout=True,
                            raise_on_stale=True,
                        )
                        all_indexed = remaining == 0
                    else:
                        remaining = sum(
                            1
                            for d in docs
                            if d.identity not in cached
                            or cached[d.identity].fingerprint != d.fingerprint
                        )
                if q_vec is None:
                    q_vec = self._embed_text(
                        query, query=True, deadline=deadline, cancel=cancel
                    )
                # Guard against concurrent deletion or correction before accepting late results.
                cur_gen, cur_rev = self.store.meta_snapshot()
                if cur_gen != generation:
                    self.clear_cache(min_generation=cur_gen)
                    raise _RecallChangedError(generation_changed=True)
                if cur_rev != revision:
                    raise _RecallChangedError(
                        generation_changed=False,
                        query_vec=q_vec,
                        model_id=active_model_id,
                    )
                unbounded = (
                    period.from_ms is None
                    and period.until_ms is None
                    and exclude_id is None
                )
                if all_indexed and unbounded:
                    eligible_docs: Sequence[MemoryDocument] = docs
                    fast_version = db_version
                else:
                    eligible_docs = [
                        d
                        for d in docs
                        if period.contains(d.at)
                        and d.identity in cached
                        and cached[d.identity].fingerprint == d.fingerprint
                    ]
                    fast_version = None
                semantic = self._score_semantic_vectors(
                    active_model_id,
                    generation,
                    eligible_docs,
                    cached,
                    q_vec,
                    fast_version=fast_version,
                )
                semantic.sort(key=lambda item: item[1], reverse=True)
                for doc, sim in semantic[:30]:
                    add(doc, sim - 0.72, sim, "semantic")
                suffix = (
                    f" · {remaining} chunks awaiting indexing" if remaining > 0 else ""
                )
                mode = "Local semantic + keyword recall" + suffix
            except _RecallChangedError:
                if raise_on_change:
                    raise
                raise RuntimeError("Memory changed during recall.") from None
            except TimeoutError:
                mode = "Keyword recall; semantic recall timed out"
            except (EmbedderUnavailableError, OSError):
                mode = "Semantic model unavailable; keyword recall is active"

        if cancel is not None and cancel.is_set():
            raise RuntimeError("Ellie engine is closed")

        cur_gen, cur_rev = self.store.meta_snapshot()
        if cur_gen != generation:
            self.clear_cache(min_generation=cur_gen)
            if raise_on_change:
                raise _RecallChangedError(generation_changed=True)
            raise RuntimeError("Memory changed during recall.")
        if cur_rev != revision:
            if raise_on_change:
                raise _RecallChangedError(
                    generation_changed=False,
                    query_vec=q_vec,
                    model_id=active_model_id,
                )
            raise RuntimeError("Memory changed during recall.")

        self.status = mode

        def role_weight(doc: MemoryDocument) -> float:
            return (
                0.92
                if doc.kind == "message" and doc.text.startswith("assistant: ")
                else 1.0
            )

        ordered_hits = sorted(
            ranked.values(),
            key=lambda x: x[1] * role_weight(x[0]),
            reverse=True,
        )
        clamped_limit = max(1, min(24, limit))
        seen_entities: set[tuple[str, int]] = set()
        hits: list[MemoryHit] = []
        for doc, score, sim, match in ordered_hits:
            key = (doc.kind, doc.id)
            if key in seen_entities:
                continue
            seen_entities.add(key)
            hits.append(MemoryHit(doc, score * role_weight(doc), sim, match))
            if len(hits) >= clamped_limit:
                break

        selected: list[int] = []
        seen_sel: set[int] = set()
        for hit in hits:
            srcs = hit.document.sources
            slice_ids = list(srcs[:8]) + list(srcs[-4:])
            for sid in slice_ids:
                if sid not in seen_sel:
                    seen_sel.add(sid)
                    selected.append(sid)

        corrections = self.store.recall_current_corrections(selected)
        correction_sources_map = self.store.sources_map(f.id for f in corrections)
        correction_sources: list[int] = []
        seen_cs: set[int] = set()
        for fact in corrections:
            for ev in correction_sources_map.get(fact.id, ()):
                if ev.message_id not in seen_cs:
                    seen_cs.add(ev.message_id)
                    correction_sources.append(ev.message_id)

        originals = [
            m
            for m in self.store.recall_originals(selected + correction_sources, 24)
            if m.id != exclude_id and period.contains(m.at)
        ]
        current = {f.id: f for f in self.store.facts(maintain=False)}
        baseline = sorted(
            [f for f in current.values() if f.kind in ("profile", "preference")],
            key=lambda f: (f.importance, f.id),
            reverse=True,
        )[:6]
        all_facts: list[Fact] = []
        seen_fact_ids: set[int] = set()
        for f in (
            list(corrections)
            + [
                current[h.document.id]
                for h in hits
                if h.document.kind == "fact" and h.document.id in current
            ]
            + baseline
        ):
            if f.id not in seen_fact_ids:
                seen_fact_ids.add(f.id)
                all_facts.append(f)

        fact_sources_map = self.store.sources_map(f.id for f in all_facts)
        fact_sources: list[int] = []
        seen_fs: set[int] = set()
        for f in all_facts:
            for ev in fact_sources_map.get(f.id, ()):
                if ev.message_id not in seen_fs:
                    seen_fs.add(ev.message_id)
                    fact_sources.append(ev.message_id)

        return RecallSelection(
            hits=hits,
            originals=originals,
            current_facts=all_facts,
            period=period,
            mode=mode,
            now=now,
            fact_sources=fact_sources,
        )

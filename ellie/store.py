"""Single-user authoritative SQLite history, facts, episodes, curation queue, and vector cache."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import struct
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import cached_property
from pathlib import Path
from threading import RLock

from .brief import is_small_talk
from .temporal import references as temporal_references
from .temporal import stamp as temporal_stamp

_WORD_RE = re.compile(r"[^\W_]+")
_FENCE_CLOSED_RE = re.compile(r"```.*?```|~~~.*?~~~", re.DOTALL)
_FENCE_OPEN_RE = re.compile(r"(?:```|~~~).*$", re.DOTALL)
_SECRET_RE = re.compile(
    r"(?i)\b(api[_ -]?key|password|senha|access[_ -]?token|private[_ -]?key|"
    r"bearer\s+[a-z0-9._-]+)\b|\bsk-[a-zA-Z0-9]{16,}"
)
_DIAGNOSTIC_RE = re.compile(
    r'(?im)Traceback \(most recent call last\)|File "[^"]+", line \d+|^\s*at \S+\([^\n]*\)|error CS\d+'
)
_NEGATION_PREFIX_RE = re.compile(
    r"(?i)(?:^|\b)(?:not|never|no\s+longer|without|don't|dont|doesn't|doesnt|didn't|didnt|"
    r"isn't|isnt|aren't|arent|wasn't|wasnt|weren't|werent|won't|wont|can't|cant|cannot|"
    r"n[aã]o|nunca|jamais|sem)\b"
)
_FIRST_PERSON_FORGET_RE = re.compile(
    r"(?i)\b(?:i|we|they|he|she)\s+(?:(?:really|honestly|just|still)\s+)?(?:do not|don't|dont)\s+remember\b"
)
_EXCLUDE_MEMORY_RE = re.compile(
    r"(?i)\b(?:(?:do not|don't|dont)\s+(?:ever\s+)?|never\s+)"
    r"(remember|save|store|retain|memorize|record|log)\b|"
    r"n[aã]o\s+(lembre|lembrar|guarde|guardar|salve|salvar|memorize|memorizar|"
    r"registre|registrar|armazene|armazenar)\b|\boff the record\b"
)
_ASCII_KEY_RE = re.compile(r"\A[a-z0-9_-]{1,80}\Z", re.ASCII)
_NEWLINES_RE = re.compile(r"\r?\n+")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _is_finite_number(val) -> bool:
    return (
        not isinstance(val, bool)
        and isinstance(val, (int, float))
        and math.isfinite(val)
    )


def valid_quote(content: str, quote: str, *, check_negation: bool) -> bool:
    if not isinstance(quote, str) or not quote.strip():
        return False
    norm_content = content.replace("’", "'")
    norm_quote = quote.replace("’", "'")
    starts_word = _is_word_char(norm_quote[0])
    ends_word = _is_word_char(norm_quote[-1])
    search_at = 0
    limit = len(norm_content) - len(norm_quote)
    while search_at <= limit:
        idx = norm_content.find(norm_quote, search_at)
        if idx < 0:
            return False
        left_ok = (
            not starts_word or idx == 0 or not _is_word_char(norm_content[idx - 1])
        )
        end = idx + len(norm_quote)
        right_ok = (
            not ends_word
            or end == len(norm_content)
            or not _is_word_char(norm_content[end])
        )
        if left_ok and right_ok:
            if not check_negation:
                return True
            clause_start = max(0, idx - 40)
            for pos in range(idx - 1, clause_start - 1, -1):
                if norm_content[pos] in ".!?;\n":
                    clause_start = pos + 1
                    break
            prefix = norm_content[clause_start:idx]
            if not _NEGATION_PREFIX_RE.search(prefix):
                return True
        search_at = idx + 1
    return False


def excludes_memory(content: str) -> bool:
    normalized = content.replace("’", "'")
    remaining = _FIRST_PERSON_FORGET_RE.sub(" ", normalized)
    return bool(_EXCLUDE_MEMORY_RE.search(remaining))


class MemorySignal:
    @staticmethod
    def strip_fences(text: str) -> str:
        stripped = _FENCE_CLOSED_RE.sub("", text)
        return _FENCE_OPEN_RE.sub("", stripped)

    @staticmethod
    def secret(text: str) -> bool:
        return bool(_SECRET_RE.search(text))

    @staticmethod
    def diagnostic(text: str) -> bool:
        return bool(_DIAGNOSTIC_RE.search(text))

    @staticmethod
    def noise(text: str) -> bool:
        return MemorySignal.secret(text) or MemorySignal.diagnostic(text)

    @staticmethod
    def prose(text: str) -> str:
        stripped = MemorySignal.strip_fences(text)
        return "\n".join(
            line for line in stripped.split("\n") if not MemorySignal.noise(line)
        ).strip()

    @staticmethod
    def excerpts(text: str, maximum: int) -> list[str]:
        prose = MemorySignal.prose(text)
        if len(prose) <= maximum:
            return [prose]
        head = maximum // 3
        return [prose[:head], prose[-(maximum - head) :]]


@dataclass(frozen=True)
class Note:
    key: str
    kind: str
    quote: str


@dataclass(frozen=True)
class StoredMessage:
    id: int
    session_id: str
    role: str
    content: str
    at: int
    status: str

    def to_wire(self) -> dict:
        return {
            "id": self.id,
            "sessionId": self.session_id,
            "role": self.role,
            "content": self.content,
            "at": self.at,
            "status": self.status,
        }


@dataclass(frozen=True)
class Fact:
    id: int
    key: str
    text: str
    kind: str
    state: str
    importance: float
    at: int
    until: int
    through_id: int
    replaces: int | None
    reason: str

    def to_wire(self) -> dict:
        return {
            "id": self.id,
            "key": self.key,
            "text": self.text,
            "kind": self.kind,
            "state": self.state,
            "importance": self.importance,
            "at": self.at,
            "until": self.until,
            "throughId": self.through_id,
            "replaces": self.replaces,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class Evidence:
    message_id: int
    quote: str

    def to_wire(self) -> dict:
        return {"messageId": self.message_id, "quote": self.quote}


@dataclass(frozen=True)
class EpisodeExcerpt:
    message_id: int
    role: str
    quote: str


@dataclass(frozen=True)
class FactCandidate:
    key: str
    text: str
    kind: str
    importance: float
    confidence: float
    ttl_days: int
    sources: list[Evidence]


@dataclass(frozen=True)
class Proposal:
    key: str
    kind: str
    importance: float
    confidence: float
    ttl_days: int
    sources: list[Evidence]


@dataclass(frozen=True)
class CurationWindow:
    session_id: str
    revision: int
    messages: list[StoredMessage]


@dataclass(frozen=True)
class UserInteraction:
    id: int
    at: int


@dataclass(frozen=True)
class MemoryDocument:
    kind: str
    id: int
    part: int
    text: str
    at: int
    state: str
    sources: tuple[int, ...]
    key: str = ""

    @cached_property
    def identity(self) -> str:
        return f"{self.kind}:{self.id}:{self.part}"

    @cached_property
    def fingerprint(self) -> str:
        joined = ",".join(str(s) for s in self.sources)
        raw = f"{self.kind}|{self.id}|{self.part}|{self.at}|{self.state}|{joined}|{self.text}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest().upper()


@dataclass(frozen=True)
class StoredVector:
    identity: str
    fingerprint: str
    raw: bytes


def chunk_documents(
    kind: str,
    entity_id: int,
    text: str,
    at: int,
    state: str,
    sources: Sequence[int],
    key: str = "",
) -> list[MemoryDocument]:
    src_tuple = tuple(sources)
    return [
        MemoryDocument(
            kind,
            entity_id,
            part,
            text[start : start + 1400],
            at,
            state,
            src_tuple,
            key,
        )
        for part, start in enumerate(range(0, len(text), 1100))
    ]


def _row_message(row) -> StoredMessage:
    return StoredMessage(
        int(row[0]), str(row[1]), str(row[2]), str(row[3]), int(row[4]), str(row[5])
    )


def _row_fact(row) -> Fact:
    return Fact(
        int(row[0]),
        str(row[1]),
        str(row[2]),
        str(row[3]),
        str(row[4]),
        float(row[5]),
        int(row[6]),
        int(row[7]),
        int(row[8]),
        None if row[9] is None else int(row[9]),
        str(row[10]),
    )


class ConversationStore:
    def __init__(self, path: str | Path):
        self.database_path = str(Path(path).resolve())
        Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._closed = False
        self._write_seq = 0
        self._doc_cache_key: tuple[int, int] | None = None
        self._doc_cache: tuple[MemoryDocument, ...] | None = None
        self._doc_cache_max = 8192
        self._last_seen_generation: int | None = None
        self._generation_listeners: list[Callable[[int], None]] = []
        self._conn: sqlite3.Connection | None = self._connect()
        try:
            self._init_schema(self._conn)
            self._last_seen_generation = self._scalar(
                self._conn, "SELECT value FROM meta WHERE key='generation'"
            )
        except Exception:
            self.close()
            raise

    def __enter__(self) -> ConversationStore:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._doc_cache_key = None
            self._doc_cache = None
            self._generation_listeners.clear()
            conn, self._conn = self._conn, None
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass

    def add_generation_listener(self, callback: Callable[[int], None]) -> None:
        with self._lock:
            if not self._closed:
                self._generation_listeners.append(callback)

    def clear_cache(self) -> None:
        with self._lock:
            self._doc_cache_key = None
            self._doc_cache = None

    def _invalidate_doc_cache_locked(self) -> None:
        self._write_seq += 1
        self._doc_cache_key = None
        self._doc_cache = None

    def _record_generation_locked(
        self, observed_gen: int
    ) -> list[Callable[[int], None]]:
        if self._last_seen_generation is None:
            self._last_seen_generation = observed_gen
            return []
        if observed_gen != self._last_seen_generation:
            self._last_seen_generation = observed_gen
            self._doc_cache_key = None
            self._doc_cache = None
            return list(self._generation_listeners)
        return []

    @staticmethod
    def _notify_generation(
        listeners: list[Callable[[int], None]], observed_gen: int
    ) -> None:
        for callback in listeners:
            callback(observed_gen)

    def db_version(self) -> tuple[int, int]:
        with self._lock:
            return (
                self._write_seq,
                self._scalar(self._db(), "PRAGMA data_version"),
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.database_path,
            isolation_level=None,
            check_same_thread=False,
        )
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA secure_delete=ON")
            conn.execute("PRAGMA busy_timeout=4000")
            return conn
        except Exception:
            conn.close()
            raise

    def _db(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError("Ellie store is closed")
        if self._conn is None:
            self._conn = self._connect()
        return self._conn

    @classmethod
    def _init_schema(cls, db: sqlite3.Connection) -> None:
        db.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY,title TEXT NOT NULL,updated INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT,session TEXT NOT NULL REFERENCES sessions(id),
                role TEXT NOT NULL,content TEXT NOT NULL,at INTEGER NOT NULL,status TEXT NOT NULL,memory_allowed INTEGER NOT NULL DEFAULT 1);
            CREATE INDEX IF NOT EXISTS messages_session ON messages(session,id);
            CREATE TABLE IF NOT EXISTS message_dependencies(message INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
                source INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,PRIMARY KEY(message,source));
            CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY AUTOINCREMENT,key TEXT NOT NULL,text TEXT NOT NULL,
                kind TEXT NOT NULL,state TEXT NOT NULL,importance REAL NOT NULL,at INTEGER NOT NULL,until_at INTEGER NOT NULL,
                through_id INTEGER NOT NULL,replaces INTEGER REFERENCES facts(id) ON DELETE SET NULL,reason TEXT NOT NULL DEFAULT '',
                route TEXT NOT NULL DEFAULT '');
            CREATE UNIQUE INDEX IF NOT EXISTS facts_current_key ON facts(key) WHERE state='active';
            CREATE TABLE IF NOT EXISTS sources(fact INTEGER NOT NULL REFERENCES facts(id) ON DELETE CASCADE,
                message INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,quote TEXT NOT NULL,PRIMARY KEY(fact,message));
            CREATE TABLE IF NOT EXISTS episodes(id INTEGER PRIMARY KEY AUTOINCREMENT,session TEXT NOT NULL REFERENCES sessions(id),
                first_id INTEGER NOT NULL,last_id INTEGER NOT NULL,summary TEXT NOT NULL,at INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT,at INTEGER NOT NULL,action TEXT NOT NULL,
                fact INTEGER REFERENCES facts(id) ON DELETE CASCADE,before_json TEXT NOT NULL,after_json TEXT NOT NULL);

            CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value INTEGER NOT NULL);
            INSERT OR IGNORE INTO meta VALUES('generation',0);
            INSERT OR IGNORE INTO meta VALUES('revision',0);
            CREATE VIRTUAL TABLE IF NOT EXISTS message_fts USING fts5(content,content='messages',content_rowid='id',tokenize='unicode61 remove_diacritics 2');
            CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN INSERT INTO message_fts(rowid,content) VALUES(new.id,new.content); END;
            CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN INSERT INTO message_fts(message_fts,rowid,content) VALUES('delete',old.id,old.content); END;
            CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE OF content ON messages BEGIN
                INSERT INTO message_fts(message_fts,rowid,content) VALUES('delete',old.id,old.content);
                INSERT INTO message_fts(rowid,content) VALUES(new.id,new.content); END;
            """
        )
        cls._ensure_column(db, "facts", "route", "TEXT NOT NULL DEFAULT ''")
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS memory_vectors(kind TEXT NOT NULL,entity_id INTEGER NOT NULL,part INTEGER NOT NULL,model TEXT NOT NULL,fingerprint TEXT NOT NULL,vector BLOB NOT NULL,PRIMARY KEY(kind,entity_id,part,model));
            CREATE TRIGGER IF NOT EXISTS recall_message_delete AFTER DELETE ON messages BEGIN DELETE FROM memory_vectors WHERE kind='message' AND entity_id=old.id; END;
            CREATE TRIGGER IF NOT EXISTS recall_message_update AFTER UPDATE OF content,status,memory_allowed ON messages BEGIN DELETE FROM memory_vectors WHERE kind='message' AND entity_id=old.id; END;
            CREATE TRIGGER IF NOT EXISTS recall_fact_delete AFTER DELETE ON facts BEGIN DELETE FROM memory_vectors WHERE kind='fact' AND entity_id=old.id; END;
            CREATE TRIGGER IF NOT EXISTS recall_fact_update AFTER UPDATE ON facts BEGIN DELETE FROM memory_vectors WHERE kind='fact' AND entity_id=old.id; END;
            CREATE TRIGGER IF NOT EXISTS recall_episode_delete AFTER DELETE ON episodes BEGIN DELETE FROM memory_vectors WHERE kind='episode' AND entity_id=old.id; END;

            CREATE TABLE IF NOT EXISTS active_turns(owner TEXT PRIMARY KEY, expires INTEGER NOT NULL);
            CREATE TABLE IF NOT EXISTS queue(
                human INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
                reply INTEGER REFERENCES messages(id) ON DELETE SET NULL,
                retry INTEGER DEFAULT 0, attempts INTEGER DEFAULT 0,
                lease TEXT, expires INTEGER, revision INTEGER,
                route TEXT NOT NULL DEFAULT '');
            """
        )
        cls._ensure_column(db, "queue", "route", "TEXT NOT NULL DEFAULT ''")
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS personal_episode_sources(episode INTEGER REFERENCES episodes(id) ON DELETE CASCADE,
                message INTEGER REFERENCES messages(id) ON DELETE CASCADE,quote TEXT NOT NULL);
            CREATE TRIGGER IF NOT EXISTS episode_forget BEFORE DELETE ON messages BEGIN
                DELETE FROM episodes WHERE id IN(SELECT episode FROM personal_episode_sources WHERE message=old.id);
            END;
            """
        )

    @staticmethod
    def _ensure_column(
        db: sqlite3.Connection, table: str, column: str, definition: str
    ) -> None:
        cols = [
            row[1].lower()
            for row in db.execute(f"PRAGMA table_info({table})").fetchall()
        ]
        if column.lower() not in cols:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    @staticmethod
    @contextmanager
    def _tx(db: sqlite3.Connection):
        db.execute("BEGIN IMMEDIATE")
        try:
            yield
            db.execute("COMMIT")
        except Exception:
            try:
                db.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise

    @staticmethod
    def _scalar(db: sqlite3.Connection, sql: str, *args) -> int:
        row = db.execute(sql, args).fetchone()
        return 0 if row is None or row[0] is None else int(row[0])

    @staticmethod
    def _bump_revision(db: sqlite3.Connection) -> None:
        db.execute("UPDATE meta SET value=value+1 WHERE key='revision'")

    @staticmethod
    def _audit(
        db: sqlite3.Connection, action: str, fact_id: int, before, after
    ) -> None:
        def _serialize(obj):
            if obj is None:
                return "null"
            if hasattr(obj, "__dataclass_fields__"):
                return json.dumps(asdict(obj), ensure_ascii=False)
            return json.dumps(obj, ensure_ascii=False)

        db.execute(
            "INSERT INTO audit(at,action,fact,before_json,after_json) VALUES(?,?,?,?,?)",
            (_now_ms(), action, fact_id, _serialize(before), _serialize(after)),
        )

    def meta_snapshot(self) -> tuple[int, int]:
        with self._lock:
            db = self._db()
            rows = dict(
                db.execute(
                    "SELECT key, value FROM meta WHERE key IN ('generation','revision')"
                ).fetchall()
            )
            gen = int(rows.get("generation", 0))
            rev = int(rows.get("revision", 0))
            listeners = self._record_generation_locked(gen)
        if listeners:
            self._notify_generation(listeners, gen)
        return gen, rev

    @property
    def generation(self) -> int:
        with self._lock:
            gen = self._scalar(
                self._db(), "SELECT value FROM meta WHERE key='generation'"
            )
            listeners = self._record_generation_locked(gen)
        if listeners:
            self._notify_generation(listeners, gen)
        return gen

    @property
    def revision(self) -> int:
        with self._lock:
            return self._scalar(
                self._db(), "SELECT value FROM meta WHERE key='revision'"
            )

    @staticmethod
    def skip_turn(user: str, assistant: str) -> bool:
        return (
            not isinstance(user, str)
            or not isinstance(assistant, str)
            or not user.strip()
            or not assistant.strip()
            or excludes_memory(user)
            or MemorySignal.secret(user)
            or MemorySignal.secret(assistant)
            or MemorySignal.diagnostic(MemorySignal.strip_fences(user))
            or MemorySignal.diagnostic(MemorySignal.strip_fences(assistant))
        )

    def session_sources(self, session: str) -> set[int]:
        with self._lock:
            db = self._db()
            return {
                int(row[0])
                for row in db.execute(
                    "SELECT id FROM messages WHERE session=?", (session,)
                ).fetchall()
            }

    def previous_user_interaction(
        self, before_id: int, at_or_before: int
    ) -> UserInteraction | None:
        with self._lock:
            db = self._db()
            row = db.execute(
                """
                SELECT m.id,m.at FROM messages m
                WHERE m.role='user' AND m.status='complete' AND m.memory_allowed=1
                    AND m.id<? AND m.at<=?
                ORDER BY m.at DESC,m.id DESC LIMIT 1
                """,
                (before_id, at_or_before),
            ).fetchone()
            return (
                UserInteraction(int(row[0]), int(row[1])) if row is not None else None
            )

    def search_history(
        self,
        query: str,
        limit: int = 12,
        from_ms: int | None = None,
        until_ms: int | None = None,
    ) -> list[StoredMessage]:
        clamped = max(1, min(30, limit))
        lo = 0 if from_ms is None else from_ms
        hi = (1 << 63) - 1 if until_ms is None else until_ms
        seen: set[str] = set()
        terms: list[str] = []
        for match in _WORD_RE.finditer(query or ""):
            word = match.group(0)
            if len(word) > 1 and word not in seen:
                seen.add(word)
                terms.append(word)
                if len(terms) >= 16:
                    break
        with self._lock:
            db = self._db()
            if not terms:
                rows = db.execute(
                    "SELECT id,session,role,content,at,status FROM messages "
                    "WHERE at>=? AND at<? AND memory_allowed=1 AND status='complete' "
                    "ORDER BY id DESC LIMIT ?",
                    (lo, hi, clamped),
                ).fetchall()
                return [_row_message(r) for r in rows]
            match_expr = " OR ".join('"' + w + '"' for w in terms)
            rows = db.execute(
                "SELECT m.id,m.session,m.role,m.content,m.at,m.status "
                "FROM message_fts f JOIN messages m ON m.id=f.rowid "
                "WHERE message_fts MATCH ? AND m.at>=? AND m.at<? "
                "AND m.status='complete' AND m.memory_allowed=1 "
                "ORDER BY bm25(message_fts),m.id DESC LIMIT ?",
                (match_expr, lo, hi, clamped),
            ).fetchall()
            return [_row_message(r) for r in rows]

    def facts(
        self, include_history: bool = False, *, maintain: bool = True
    ) -> list[Fact]:
        with self._lock:
            if maintain:
                self.maintain()
            db = self._db()
            sql = (
                "SELECT id,key,text,kind,state,importance,at,until_at,through_id,replaces,reason FROM facts "
                + ("" if include_history else "WHERE state='active' ")
                + "ORDER BY at DESC,id DESC"
            )
            return [_row_fact(r) for r in db.execute(sql).fetchall()]

    def sources(self, fact_id: int) -> list[Evidence]:
        with self._lock:
            db = self._db()
            rows = db.execute(
                "SELECT message,quote FROM sources WHERE fact=? ORDER BY message",
                (fact_id,),
            ).fetchall()
            return [Evidence(int(r[0]), str(r[1])) for r in rows]

    def sources_map(self, fact_ids: Iterable[int]) -> dict[int, list[Evidence]]:
        ids = list(dict.fromkeys(int(fid) for fid in fact_ids))
        if not ids:
            return {}
        out: dict[int, list[Evidence]] = {fid: [] for fid in ids}
        with self._lock:
            db = self._db()
            placeholders = ",".join("?" for _ in ids)
            rows = db.execute(
                f"SELECT fact,message,quote FROM sources WHERE fact IN ({placeholders}) ORDER BY fact,message",
                ids,
            ).fetchall()
            for fid, mid, quote in rows:
                out[int(fid)].append(Evidence(int(mid), str(quote)))
        return out

    def episode_excerpts(self, episode_id: int) -> list[EpisodeExcerpt]:
        with self._lock:
            db = self._db()
            rows = db.execute(
                """
                SELECT s.message, m.role, s.quote
                FROM personal_episode_sources s
                JOIN messages m ON m.id=s.message
                WHERE s.episode=? AND m.memory_allowed=1 AND m.status='complete'
                ORDER BY s.rowid
                """,
                (episode_id,),
            ).fetchall()
            return [EpisodeExcerpt(int(r[0]), str(r[1]), str(r[2])) for r in rows]

    def episode_excerpts_map(
        self, episode_ids: Iterable[int]
    ) -> dict[int, list[EpisodeExcerpt]]:
        ids = list(dict.fromkeys(int(eid) for eid in episode_ids))
        if not ids:
            return {}
        out: dict[int, list[EpisodeExcerpt]] = {eid: [] for eid in ids}
        with self._lock:
            db = self._db()
            placeholders = ",".join("?" for _ in ids)
            rows = db.execute(
                f"""
                SELECT s.episode, s.message, m.role, s.quote
                FROM personal_episode_sources s
                JOIN messages m ON m.id=s.message
                WHERE s.episode IN ({placeholders}) AND m.memory_allowed=1 AND m.status='complete'
                ORDER BY s.episode, s.rowid
                """,
                ids,
            ).fetchall()
            for eid, mid, role, quote in rows:
                out[int(eid)].append(EpisodeExcerpt(int(mid), str(role), str(quote)))
        return out

    def maintain(self) -> None:
        with self._lock:
            db = self._db()
            now = _now_ms()
            expired = db.execute(
                "SELECT 1 FROM facts WHERE state='active' AND until_at>0 AND until_at<=? LIMIT 1",
                (now,),
            ).fetchone()
            if expired is None:
                return
            with self._tx(db):
                rows = [
                    _row_fact(r)
                    for r in db.execute(
                        "SELECT id,key,text,kind,state,importance,at,until_at,through_id,replaces,reason "
                        "FROM facts WHERE state='active' AND until_at>0 AND until_at<=?",
                        (_now_ms(),),
                    ).fetchall()
                ]
                for fact in rows:
                    db.execute(
                        "UPDATE facts SET state='archived',reason='expired' WHERE id=?",
                        (fact.id,),
                    )
                    after = Fact(
                        fact.id,
                        fact.key,
                        fact.text,
                        fact.kind,
                        "archived",
                        fact.importance,
                        fact.at,
                        fact.until,
                        fact.through_id,
                        fact.replaces,
                        "expired",
                    )
                    self._audit(db, "archived_expired", fact.id, fact, after)
                if rows:
                    self._invalidate_doc_cache_locked()

    @classmethod
    def _save_fact(
        cls,
        db: sqlite3.Connection,
        candidate: FactCandidate,
        evidence: list[StoredMessage],
        route: str = "",
    ) -> bool:
        if (
            not _is_finite_number(candidate.importance)
            or not _is_finite_number(candidate.confidence)
            or candidate.importance < 0.7
            or candidate.confidence < 0.85
            or candidate.importance > 1
            or candidate.confidence > 1
        ):
            return False
        if candidate.kind not in ("profile", "preference", "relationship", "event"):
            return False
        key = "".join(
            ch if (ch.isalnum() or ch in "_-") else "_"
            for ch in candidate.key.strip().lower()
        )
        if (
            not (1 <= len(key) <= 100)
            or not candidate.text
            or not candidate.text.strip()
            or len(candidate.text) > 1000
            or not (1 <= len(candidate.sources) <= 12)
            or MemorySignal.noise(candidate.text)
        ):
            return False
        by_id = {m.id: m for m in evidence if m.role == "user"}
        sources: list[tuple[StoredMessage, str]] = []
        for src in candidate.sources:
            message = by_id.get(src.message_id)
            if (
                message is None
                or len(src.quote.strip()) < 3
                or src.quote not in message.content
                or not valid_quote(message.content, src.quote, check_negation=True)
            ):
                return False
            if excludes_memory(message.content):
                return False
            sources.append((message, src.quote))
        through = max(m.id for m, _ in sources)
        oldest = min(m.id for m, _ in sources)
        at = max(m.at for m, _ in sources)
        ttl = max(0, min(3650, int(candidate.ttl_days)))
        until = at + ttl * 86400000 if ttl > 0 else 0
        prev_row = db.execute(
            "SELECT id,key,text,kind,state,importance,at,until_at,through_id,replaces,reason "
            "FROM facts WHERE key=? ORDER BY (state='active') DESC, id DESC LIMIT 1",
            (key,),
        ).fetchone()
        previous = _row_fact(prev_row) if prev_row is not None else None
        max_seen = cls._scalar(
            db, "SELECT COALESCE(MAX(through_id),0) FROM facts WHERE key=?", key
        )
        if max_seen > through or max_seen > oldest:
            return False
        if (
            previous is not None
            and previous.state == "active"
            and previous.text == candidate.text
            and previous.kind == candidate.kind
            and (previous.until == 0) == (until == 0)
        ):
            for msg, quote in sources:
                db.execute(
                    "INSERT OR IGNORE INTO sources VALUES(?,?,?)",
                    (previous.id, msg.id, quote),
                )
            db.execute(
                "UPDATE facts SET through_id=MAX(through_id,?) WHERE id=?",
                (through, previous.id),
            )
            cls._audit(db, "evidence_merged", previous.id, previous, previous)
            return True
        if previous is not None and previous.state == "active":
            db.execute(
                "UPDATE facts SET state='superseded',reason='correction' WHERE id=?",
                (previous.id,),
            )
        now = _now_ms()
        expired_now = until > 0 and until <= now
        cur = db.execute(
            "INSERT INTO facts(key,text,kind,state,importance,at,until_at,through_id,replaces,reason,route) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                key,
                candidate.text,
                candidate.kind,
                "archived" if expired_now else "active",
                float(candidate.importance),
                at,
                until,
                through,
                previous.id if previous is not None else None,
                "expired" if expired_now else "",
                route or "",
            ),
        )
        fact_id = int(cur.lastrowid)
        for msg, quote in sources:
            db.execute(
                "INSERT OR IGNORE INTO sources VALUES(?,?,?)",
                (fact_id, msg.id, quote),
            )
        cls._audit(
            db,
            "created" if previous is None else "corrected",
            fact_id,
            previous,
            candidate,
        )
        return True

    @classmethod
    def _save_personal_episode(
        cls,
        db: sqlite3.Connection,
        window: CurationWindow,
        text: str,
        sources: list[Evidence],
        *,
        manual_note: bool = False,
    ) -> bool:
        if (
            not text
            or not text.strip()
            or len(text) > 2500
            or MemorySignal.noise(text)
            or not (1 <= len(sources) <= 12)
        ):
            return False
        by_id = {m.id: m for m in window.messages}
        user_chars = 0
        assistant_count = 0
        kept = list(sources)[:7]
        for src in kept:
            match = by_id.get(src.message_id)
            if (
                len(src.quote.strip()) < 3
                or len(src.quote) > 300
                or match is None
                or excludes_memory(match.content)
                or src.quote not in match.content
                or not valid_quote(match.content, src.quote, check_negation=False)
                or MemorySignal.noise(src.quote)
            ):
                return False
            if match.role == "user":
                user_chars += len(src.quote.strip())
            else:
                assistant_count += 1
                if not manual_note and (assistant_count > 2 or len(src.quote) > 160):
                    return False
        if user_chars == 0 or (not manual_note and user_chars < 10):
            return False
        literal = (
            "Shared interaction, with original speaker attribution:\n"
            + "\n".join(
                f"{by_id[e.message_id].role}: {_NEWLINES_RE.sub(' ', e.quote)}"
                for e in kept
            )
        )
        cur = db.execute(
            "INSERT INTO episodes(session,first_id,last_id,summary,at) VALUES(?,?,?,?,?)",
            (
                window.session_id,
                min(s.message_id for s in kept),
                max(s.message_id for s in kept),
                literal,
                _now_ms(),
            ),
        )
        ep_id = int(cur.lastrowid)
        for src in kept:
            db.execute(
                "INSERT INTO personal_episode_sources VALUES(?,?,?)",
                (ep_id, src.message_id, src.quote),
            )
        return True

    def capture(
        self,
        session: str,
        user: str,
        assistant: str,
        notes: list[Note],
        dependencies: list[int],
        generation: int | None,
        curate: bool,
        route: str = "",
    ) -> dict:
        if generation is None or isinstance(generation, bool):
            return {"stored": False, "reason": "missing_generation"}
        listeners: list[Callable[[int], None]] = []
        observed_gen: int | None = None
        with self._lock:
            db = self._db()
            with self._tx(db):
                current_gen = self._scalar(
                    db, "SELECT value FROM meta WHERE key='generation'"
                )
                listeners = self._record_generation_locked(current_gen)
                observed_gen = current_gen
                if current_gen != int(generation):
                    mismatch = True
                else:
                    mismatch = False
                if not mismatch:
                    if self.skip_turn(user, assistant):
                        skipped = True
                    else:
                        skipped = False
                if not mismatch and not skipped:
                    at = _now_ms()
                    previous_reply = self._scalar(
                        db,
                        "SELECT COALESCE(MAX(id),0) FROM messages WHERE session=? AND role='assistant'",
                        session,
                    )
                    db.execute(
                        """
                        INSERT INTO sessions VALUES(?,'Hermes',?)
                        ON CONFLICT(id) DO UPDATE SET updated=excluded.updated
                        """,
                        (session, at),
                    )

                    def append(role: str, body: str) -> StoredMessage:
                        cur = db.execute(
                            """
                            INSERT INTO messages(session,role,content,at,status,memory_allowed)
                            VALUES(?,?,?,?,'complete',1)
                            """,
                            (session, role, body, at),
                        )
                        return StoredMessage(
                            int(cur.lastrowid), session, role, body, at, "complete"
                        )

                    human = append("user", user)
                    reply = append("assistant", assistant)
                    all_sources = list(dependencies) + [human.id]
                    if previous_reply > 0:
                        all_sources.append(previous_reply)
                    for src_id in dict.fromkeys(all_sources):
                        db.execute(
                            "INSERT OR IGNORE INTO message_dependencies SELECT ?,id FROM messages WHERE id=?",
                            (reply.id, int(src_id)),
                        )

                    saved = 0
                    note_route = route or ""
                    for note in notes[:8]:
                        if (
                            not note.quote
                            or not note.quote.strip()
                            or note.quote not in user
                        ):
                            continue
                        ev = Evidence(human.id, note.quote)
                        if note.kind == "episode":
                            rev = self._scalar(
                                db, "SELECT value FROM meta WHERE key='revision'"
                            )
                            if self._save_personal_episode(
                                db,
                                CurationWindow(session, rev, [human, reply]),
                                note.quote,
                                [ev],
                                manual_note=True,
                            ):
                                saved += 1
                        elif self._save_fact(
                            db,
                            FactCandidate(
                                note.key, note.quote, note.kind, 0.95, 1.0, 0, [ev]
                            ),
                            [human],
                            note_route,
                        ):
                            saved += 1
                    if saved > 0:
                        self._bump_revision(db)
                    if curate and not is_small_talk(user):
                        db.execute(
                            "INSERT INTO queue(human,reply,route) VALUES(?,?,?)",
                            (human.id, reply.id, note_route),
                        )
                    self._invalidate_doc_cache_locked()
        if listeners and observed_gen is not None:
            self._notify_generation(listeners, observed_gen)
        if mismatch:
            return {"stored": False, "reason": "generation_mismatch"}
        if skipped:
            return {"stored": False, "reason": "skipped"}
        return {"stored": True, "saved": saved}

    def restore_revision(self, fact_id: int) -> None:
        with self._lock:
            db = self._db()
            with self._tx(db):
                rows = db.execute(
                    "SELECT id,key,text,kind,state,importance,at,until_at,through_id,replaces,reason "
                    "FROM facts WHERE id=?",
                    (fact_id,),
                ).fetchall()
                if len(rows) != 1:
                    raise ValueError("Fact not found")
                old = _row_fact(rows[0])
                cur_row = db.execute(
                    "SELECT id,key,text,kind,state,importance,at,until_at,through_id,replaces,reason "
                    "FROM facts WHERE key=? AND state='active'",
                    (old.key,),
                ).fetchone()
                current = _row_fact(cur_row) if cur_row is not None else None
                if current is not None:
                    db.execute(
                        "UPDATE facts SET state='superseded',reason='owner restored another revision' WHERE id=?",
                        (current.id,),
                    )
                state = (
                    "archived" if old.until > 0 and old.until <= _now_ms() else "active"
                )
                db.execute(
                    "UPDATE facts SET state=?,reason='owner restored revision' WHERE id=?",
                    (state, fact_id),
                )
                self._audit(db, "restored_revision", fact_id, current, old)
                self._bump_revision(db)
                self._invalidate_doc_cache_locked()

    def forget_uncurated_turn(self, user_id: int) -> None:
        listeners: list[Callable[[int], None]] = []
        new_gen = 0
        with self._lock:
            db = self._db()
            with self._tx(db):
                if (
                    self._scalar(
                        db,
                        "SELECT COUNT(*) FROM messages WHERE id=? AND role='user'",
                        user_id,
                    )
                    != 1
                ):
                    raise ValueError("User message not found")
                if (
                    self._scalar(
                        db, "SELECT COUNT(*) FROM sources WHERE message=?", user_id
                    )
                    != 0
                ):
                    raise RuntimeError("Message is linked to a fact")
                db.execute(
                    """
                    WITH RECURSIVE affected(id) AS (
                        SELECT ? UNION SELECT d.message FROM message_dependencies d JOIN affected a ON d.source=a.id
                    )
                    DELETE FROM messages WHERE id IN (SELECT id FROM affected)
                    """,
                    (user_id,),
                )
                db.execute("UPDATE meta SET value=value+1 WHERE key='generation'")
                self._bump_revision(db)
                new_gen = self._scalar(
                    db, "SELECT value FROM meta WHERE key='generation'"
                )
                self._invalidate_doc_cache_locked()
                listeners = self._record_generation_locked(new_gen)
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        if listeners:
            self._notify_generation(listeners, new_gen)

    def forget_fact(self, fact_id: int) -> None:
        listeners: list[Callable[[int], None]] = []
        new_gen = 0
        with self._lock:
            db = self._db()
            db.execute("DROP TABLE IF EXISTS temp.forgotten_messages")
            try:
                with self._tx(db):
                    db.execute(
                        "CREATE TEMP TABLE forgotten_messages(id INTEGER PRIMARY KEY)"
                    )
                    db.execute(
                        "INSERT INTO forgotten_messages SELECT DISTINCT message FROM sources WHERE fact IN "
                        "(SELECT f.id FROM facts f WHERE f.key=(SELECT key FROM facts WHERE id=?))",
                        (fact_id,),
                    )
                    db.execute(
                        "INSERT OR IGNORE INTO forgotten_messages SELECT a.id FROM messages a WHERE a.role='assistant' "
                        "AND EXISTS(SELECT 1 FROM messages u JOIN forgotten_messages x ON x.id=u.id "
                        "WHERE a.session=u.session AND a.id>u.id AND NOT EXISTS("
                        "SELECT 1 FROM messages n WHERE n.session=u.session AND n.role='user' AND n.id>u.id AND n.id<a.id))"
                    )
                    db.execute(
                        "INSERT OR IGNORE INTO forgotten_messages "
                        "WITH RECURSIVE affected(id) AS ("
                        "SELECT id FROM forgotten_messages UNION "
                        "SELECT d.message FROM message_dependencies d JOIN affected a ON d.source=a.id"
                        ") SELECT id FROM affected"
                    )
                    db.execute(
                        "DELETE FROM episodes WHERE EXISTS("
                        "SELECT 1 FROM forgotten_messages x JOIN messages m ON m.id=x.id "
                        "WHERE m.session=episodes.session AND x.id BETWEEN episodes.first_id AND episodes.last_id)"
                    )
                    db.execute(
                        "DELETE FROM facts WHERE key=(SELECT key FROM facts WHERE id=?) "
                        "OR id IN (SELECT fact FROM sources WHERE message IN (SELECT id FROM forgotten_messages))",
                        (fact_id,),
                    )
                    db.execute(
                        "DELETE FROM messages WHERE id IN (SELECT id FROM forgotten_messages)"
                    )
                    db.execute("UPDATE meta SET value=value+1 WHERE key='generation'")
                    self._bump_revision(db)
                    new_gen = self._scalar(
                        db, "SELECT value FROM meta WHERE key='generation'"
                    )
                    self._invalidate_doc_cache_locked()
                    listeners = self._record_generation_locked(new_gen)
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                try:
                    db.execute("DROP TABLE IF EXISTS temp.forgotten_messages")
                except sqlite3.Error:
                    pass
        if listeners:
            self._notify_generation(listeners, new_gen)

    def forget_all(self) -> None:
        listeners: list[Callable[[int], None]] = []
        new_gen = 0
        with self._lock:
            db = self._db()
            with self._tx(db):
                for stmt in (
                    "DELETE FROM active_turns",
                    "DELETE FROM queue",
                    "DELETE FROM memory_vectors",
                    "DELETE FROM audit",
                    "DELETE FROM sources",
                    "DELETE FROM facts",
                    "DELETE FROM episodes",
                    "DELETE FROM messages",
                    "DELETE FROM sessions",
                    "UPDATE meta SET value=value+1 WHERE key='generation'",
                    "UPDATE meta SET value=value+1 WHERE key='revision'",
                ):
                    db.execute(stmt)
                new_gen = self._scalar(
                    db, "SELECT value FROM meta WHERE key='generation'"
                )
                self._invalidate_doc_cache_locked()
                listeners = self._record_generation_locked(new_gen)
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        if listeners:
            self._notify_generation(listeners, new_gen)

    # --- Recall store helpers ---

    def recall_documents(self) -> list[MemoryDocument]:
        _, docs = self.recall_documents_cached()
        return list(docs)

    def recall_documents_cached(
        self,
    ) -> tuple[tuple[int, int], tuple[MemoryDocument, ...]]:
        """Return (db_version, docs) reusing a coherency-checked in-memory snapshot."""
        listeners: list[Callable[[int], None]] = []
        observed_gen = 0
        with self._lock:
            db = self._db()
            observed_gen = self._scalar(
                db, "SELECT value FROM meta WHERE key='generation'"
            )
            listeners = self._record_generation_locked(observed_gen)
            version = (self._write_seq, self._scalar(db, "PRAGMA data_version"))
            if self._doc_cache_key == version and self._doc_cache is not None:
                docs = self._doc_cache
            else:
                self._doc_cache_key = None
                self._doc_cache = None
                docs = tuple(self._recall_documents(db))
                after_gen = self._scalar(
                    db, "SELECT value FROM meta WHERE key='generation'"
                )
                if after_gen != observed_gen:
                    observed_gen = after_gen
                    listeners = self._record_generation_locked(observed_gen)
                elif len(docs) <= self._doc_cache_max:
                    self._doc_cache_key = version
                    self._doc_cache = docs
        if listeners:
            self._notify_generation(listeners, observed_gen)
        return version, docs

    def recall_derived_documents(self) -> list[MemoryDocument]:
        """Return only active/archived fact and episode documents without scanning all messages."""
        with self._lock:
            return self._recall_derived_documents(self._db())

    def recall_episodes(self) -> list[MemoryDocument]:
        """Return part-0 episode documents for brief assembly without scanning messages or facts."""
        with self._lock:
            db = self._db()
            ep_rows = db.execute("SELECT id,summary FROM episodes").fetchall()
            if not ep_rows:
                return []
            src_rows = db.execute(
                """
                SELECT s.episode, s.message, m.at, m.memory_allowed, m.status, m.content
                FROM personal_episode_sources s
                LEFT JOIN messages m ON m.id=s.message
                ORDER BY s.episode, s.rowid
                """
            ).fetchall()
            by_ep: dict[int, list[tuple[int, int | None, bool]]] = {}
            for eid, mid, at, allowed, status, content in src_rows:
                eligible = (
                    at is not None
                    and int(allowed) == 1
                    and str(status) == "complete"
                    and str(content) != ""
                )
                by_ep.setdefault(int(eid), []).append(
                    (int(mid), int(at) if at is not None else None, eligible)
                )
            docs: list[MemoryDocument] = []
            for eid_raw, summary in ep_rows:
                eid = int(eid_raw)
                items = by_ep.get(eid)
                if items and all(ok for _, _, ok in items):
                    src_ids = tuple(mid for mid, _, _ in items)
                    min_at = min(at for _, at, _ in items if at is not None)
                    text = str(summary)
                    if text:
                        docs.append(
                            MemoryDocument(
                                "episode",
                                eid,
                                0,
                                text[:1400],
                                min_at,
                                "personal interaction summary",
                                src_ids,
                                "",
                            )
                        )
            return docs

    @classmethod
    def _recall_derived_documents(cls, db: sqlite3.Connection) -> list[MemoryDocument]:
        documents: list[MemoryDocument] = []
        fact_rows = db.execute(
            "SELECT id,key,text,kind,state,importance,at,until_at,through_id,replaces,reason "
            "FROM facts WHERE state IN ('active','archived')"
        ).fetchall()
        if fact_rows:
            src_rows = db.execute(
                """
                SELECT s.fact, s.message, m.memory_allowed, m.status, m.content
                FROM sources s
                LEFT JOIN messages m ON m.id=s.message
                ORDER BY s.fact, s.message
                """
            ).fetchall()
            fact_sources: dict[int, list[tuple[int, bool]]] = {}
            for fid, mid, allowed, status, content in src_rows:
                ok = (
                    allowed is not None
                    and int(allowed) == 1
                    and str(status) == "complete"
                    and str(content) != ""
                )
                fact_sources.setdefault(int(fid), []).append((int(mid), ok))
            for row in fact_rows:
                fact = _row_fact(row)
                items = fact_sources.get(fact.id)
                if items and all(ok for _, ok in items):
                    documents.extend(
                        chunk_documents(
                            "fact",
                            fact.id,
                            fact.text,
                            fact.at,
                            fact.state,
                            [mid for mid, _ in items],
                            fact.key,
                        )
                    )

        ep_rows = db.execute("SELECT id,summary FROM episodes").fetchall()
        if ep_rows:
            ep_src_rows = db.execute(
                """
                SELECT s.episode, s.message, m.at, m.memory_allowed, m.status, m.content
                FROM personal_episode_sources s
                LEFT JOIN messages m ON m.id=s.message
                ORDER BY s.episode, s.rowid
                """
            ).fetchall()
            ep_sources: dict[int, list[tuple[int, int | None, bool]]] = {}
            for eid, mid, at, allowed, status, content in ep_src_rows:
                ok = (
                    at is not None
                    and int(allowed) == 1
                    and str(status) == "complete"
                    and str(content) != ""
                )
                ep_sources.setdefault(int(eid), []).append(
                    (int(mid), int(at) if at is not None else None, ok)
                )
            for eid_raw, summary in ep_rows:
                eid = int(eid_raw)
                items = ep_sources.get(eid)
                if items and all(ok for _, _, ok in items):
                    documents.extend(
                        chunk_documents(
                            "episode",
                            eid,
                            str(summary),
                            min(at for _, at, _ in items if at is not None),
                            "personal interaction summary",
                            [mid for mid, _, _ in items],
                        )
                    )
        return documents

    @classmethod
    def _recall_documents(cls, db: sqlite3.Connection) -> list[MemoryDocument]:
        messages = [
            _row_message(r)
            for r in db.execute(
                "SELECT id,session,role,content,at,status FROM messages "
                "WHERE memory_allowed=1 AND status='complete' AND content<>'' ORDER BY id"
            ).fetchall()
        ]
        eligible = {m.id: m for m in messages}
        documents: list[MemoryDocument] = []

        for m in messages:
            documents.extend(
                chunk_documents(
                    "message", m.id, f"{m.role}: {m.content}", m.at, "original", [m.id]
                )
            )

        fact_rows = db.execute(
            "SELECT id,key,text,kind,state,importance,at,until_at,through_id,replaces,reason "
            "FROM facts WHERE state IN ('active','archived')"
        ).fetchall()
        if fact_rows:
            fact_sources: dict[int, list[int]] = {}
            for fid, mid in db.execute(
                "SELECT fact,message FROM sources ORDER BY fact,message"
            ).fetchall():
                fact_sources.setdefault(int(fid), []).append(int(mid))
            for row in fact_rows:
                fact = _row_fact(row)
                srcs = fact_sources.get(fact.id)
                if srcs and all(s in eligible for s in srcs):
                    documents.extend(
                        chunk_documents(
                            "fact",
                            fact.id,
                            fact.text,
                            fact.at,
                            fact.state,
                            srcs,
                            fact.key,
                        )
                    )

        ep_rows = db.execute("SELECT id,summary FROM episodes").fetchall()
        if ep_rows:
            ep_sources: dict[int, list[int]] = {}
            for eid, mid in db.execute(
                "SELECT episode,message FROM personal_episode_sources ORDER BY episode,rowid"
            ).fetchall():
                ep_sources.setdefault(int(eid), []).append(int(mid))
            for eid_raw, summary in ep_rows:
                ep_id = int(eid_raw)
                explicit_sources = ep_sources.get(ep_id)
                if explicit_sources and all(s in eligible for s in explicit_sources):
                    documents.extend(
                        chunk_documents(
                            "episode",
                            ep_id,
                            str(summary),
                            min(eligible[s].at for s in explicit_sources),
                            "personal interaction summary",
                            explicit_sources,
                        )
                    )
        return documents

    @classmethod
    def _verify_document_in_tx(
        cls, db: sqlite3.Connection, doc: MemoryDocument
    ) -> bool:
        """Verify one MemoryDocument's current eligibility and fingerprint in O(1) queries."""
        if doc.kind == "message":
            row = db.execute(
                "SELECT id,session,role,content,at,status FROM messages "
                "WHERE id=? AND memory_allowed=1 AND status='complete' AND content<>''",
                (doc.id,),
            ).fetchone()
            if row is None:
                return False
            msg = _row_message(row)
            chunks = chunk_documents(
                "message",
                msg.id,
                f"{msg.role}: {msg.content}",
                msg.at,
                "original",
                [msg.id],
            )
            return (
                doc.part < len(chunks)
                and chunks[doc.part].fingerprint == doc.fingerprint
            )

        if doc.kind == "fact":
            row = db.execute(
                "SELECT id,key,text,kind,state,importance,at,until_at,through_id,replaces,reason "
                "FROM facts WHERE id=? AND state IN ('active','archived')",
                (doc.id,),
            ).fetchone()
            if row is None:
                return False
            fact = _row_fact(row)
            src_rows = db.execute(
                """
                SELECT s.message, m.memory_allowed, m.status, m.content
                FROM sources s
                LEFT JOIN messages m ON m.id=s.message
                WHERE s.fact=?
                ORDER BY s.message
                """,
                (fact.id,),
            ).fetchall()
            if not src_rows or not all(
                allowed is not None
                and int(allowed) == 1
                and str(status) == "complete"
                and str(content) != ""
                for _, allowed, status, content in src_rows
            ):
                return False
            srcs = [int(r[0]) for r in src_rows]
            chunks = chunk_documents(
                "fact", fact.id, fact.text, fact.at, fact.state, srcs, fact.key
            )
            return (
                doc.part < len(chunks)
                and chunks[doc.part].fingerprint == doc.fingerprint
            )

        if doc.kind == "episode":
            row = db.execute(
                "SELECT id,summary FROM episodes WHERE id=?", (doc.id,)
            ).fetchone()
            if row is None:
                return False
            summary = str(row[1])
            src_rows = db.execute(
                """
                SELECT s.message, m.at, m.memory_allowed, m.status, m.content
                FROM personal_episode_sources s
                LEFT JOIN messages m ON m.id=s.message
                WHERE s.episode=?
                ORDER BY s.rowid
                """,
                (doc.id,),
            ).fetchall()
            if not src_rows or not all(
                at is not None
                and int(allowed) == 1
                and str(status) == "complete"
                and str(content) != ""
                for _, at, allowed, status, content in src_rows
            ):
                return False
            srcs = [int(r[0]) for r in src_rows]
            min_at = min(int(r[1]) for r in src_rows)
            chunks = chunk_documents(
                "episode",
                doc.id,
                summary,
                min_at,
                "personal interaction summary",
                srcs,
            )
            return (
                doc.part < len(chunks)
                and chunks[doc.part].fingerprint == doc.fingerprint
            )

        return False

    def recall_vectors(self, model: str) -> list[StoredVector]:
        with self._lock:
            db = self._db()
            rows = db.execute(
                "SELECT kind,entity_id,part,fingerprint,vector FROM memory_vectors WHERE model=?",
                (model,),
            ).fetchall()
            return [
                StoredVector(f"{r[0]}:{int(r[1])}:{int(r[2])}", str(r[3]), bytes(r[4]))
                for r in rows
            ]

    def save_recall_vectors(
        self,
        model: str,
        generation: int,
        rows: list[tuple[MemoryDocument, Sequence[float]]],
        *,
        prune_other_models: bool = False,
    ) -> bool:
        listeners: list[Callable[[int], None]] = []
        observed_gen = generation
        saved = False
        with self._lock:
            db = self._db()
            with self._tx(db):
                observed_gen = self._scalar(
                    db, "SELECT value FROM meta WHERE key='generation'"
                )
                listeners = self._record_generation_locked(observed_gen)
                if observed_gen == generation:
                    valid = True
                    for doc, values in rows:
                        if not self._verify_document_in_tx(db, doc):
                            valid = False
                            break
                        if len(values) != 384 or any(
                            not math.isfinite(v) for v in values
                        ):
                            raise RuntimeError(
                                "The embedding model returned an invalid memory vector."
                            )
                    if valid:
                        for doc, values in rows:
                            blob = struct.pack("<384f", *values)
                            db.execute(
                                "DELETE FROM memory_vectors WHERE kind=? AND entity_id=? AND part=? AND model<>?",
                                (doc.kind, doc.id, doc.part, model),
                            )
                            db.execute(
                                "INSERT OR REPLACE INTO memory_vectors VALUES(?,?,?,?,?,?)",
                                (
                                    doc.kind,
                                    doc.id,
                                    doc.part,
                                    model,
                                    doc.fingerprint,
                                    blob,
                                ),
                            )
                        if prune_other_models:
                            db.execute(
                                "DELETE FROM memory_vectors WHERE model<>?", (model,)
                            )
                        saved = True
        if listeners:
            self._notify_generation(listeners, observed_gen)
        return saved

    def prune_legacy_vectors(self, model: str, generation: int) -> int:
        """Delete derived vectors belonging to obsolete encoder models under the generation guard."""
        listeners: list[Callable[[int], None]] = []
        observed_gen = generation
        deleted = 0
        with self._lock:
            db = self._db()
            if (
                db.execute(
                    "SELECT 1 FROM memory_vectors WHERE model<>? LIMIT 1", (model,)
                ).fetchone()
                is None
            ):
                return 0
            with self._tx(db):
                observed_gen = self._scalar(
                    db, "SELECT value FROM meta WHERE key='generation'"
                )
                listeners = self._record_generation_locked(observed_gen)
                if observed_gen == generation:
                    cur = db.execute(
                        "DELETE FROM memory_vectors WHERE model<>?", (model,)
                    )
                    deleted = int(cur.rowcount or 0)
        if listeners:
            self._notify_generation(listeners, observed_gen)
        return deleted

    def vector_index_stats(self, active_model: str | None) -> dict:
        """Return non-private indexing and legacy vector cache statistics."""
        with self._lock:
            db = self._db()
            docs = self._recall_documents(db)
            total_docs = len(docs)
            if active_model:
                current_rows = {
                    f"{r[0]}:{int(r[1])}:{int(r[2])}": str(r[3])
                    for r in db.execute(
                        "SELECT kind,entity_id,part,fingerprint FROM memory_vectors WHERE model=?",
                        (active_model,),
                    ).fetchall()
                }
                indexed = sum(
                    1 for d in docs if current_rows.get(d.identity) == d.fingerprint
                )
                legacy_rows = db.execute(
                    "SELECT model, COUNT(*) FROM memory_vectors WHERE model<>? GROUP BY model ORDER BY model",
                    (active_model,),
                ).fetchall()
                legacy_models = [str(r[0]) for r in legacy_rows]
                legacy_count = sum(int(r[1]) for r in legacy_rows)
                return {
                    "totalDocuments": total_docs,
                    "indexedDocuments": indexed,
                    "pendingDocuments": total_docs - indexed,
                    "legacyVectors": legacy_count,
                    "legacyModels": legacy_models,
                    "migrationNeeded": legacy_count > 0,
                }
            all_models = db.execute(
                "SELECT model, COUNT(*) FROM memory_vectors GROUP BY model ORDER BY model"
            ).fetchall()
            stored_models = [str(r[0]) for r in all_models]
            stored_count = sum(int(r[1]) for r in all_models)
            return {
                "totalDocuments": total_docs,
                "indexedDocuments": 0,
                "pendingDocuments": 0,
                "legacyVectors": stored_count,
                "legacyModels": stored_models,
                "migrationNeeded": False,
            }

    def recall_originals(
        self, ids: list[int], maximum: int = 24
    ) -> list[StoredMessage]:
        ordered_ids = list(dict.fromkeys(int(mid) for mid in ids))[:maximum]
        if not ordered_ids:
            return []
        with self._lock:
            db = self._db()
            placeholders = ",".join("?" for _ in ordered_ids)
            rows = db.execute(
                f"SELECT id,session,role,content,at,status FROM messages "
                f"WHERE id IN ({placeholders}) AND memory_allowed=1 AND status='complete'",
                ordered_ids,
            ).fetchall()
            by_id = {int(r[0]): _row_message(r) for r in rows}
            return [by_id[mid] for mid in ordered_ids if mid in by_id]

    def recall_current_corrections(self, ids: list[int]) -> list[Fact]:
        ordered_ids = list(dict.fromkeys(int(mid) for mid in ids))[:80]
        if not ordered_ids:
            return []
        with self._lock:
            db = self._db()
            placeholders = ",".join("?" for _ in ordered_ids)
            rows = db.execute(
                f"SELECT s.message, current.id, current.key, current.text, current.kind, "
                f"current.state, current.importance, current.at, current.until_at, "
                f"current.through_id, current.replaces, current.reason "
                f"FROM sources s "
                f"JOIN facts old ON old.id=s.fact "
                f"JOIN facts current ON current.key=old.key "
                f"WHERE s.message IN ({placeholders}) AND current.state='active'",
                ordered_ids,
            ).fetchall()
            by_msg: dict[int, list[Fact]] = {}
            for r in rows:
                by_msg.setdefault(int(r[0]), []).append(_row_fact(r[1:]))
            seen: set[int] = set()
            result: list[Fact] = []
            for mid in ordered_ids:
                for fact in by_msg.get(mid, ()):
                    if fact.id not in seen:
                        seen.add(fact.id)
                        result.append(fact)
            return result

    # --- Curation queue ---

    def activity(self, owner: str, active: bool) -> None:
        with self._lock:
            db = self._db()
            with self._tx(db):
                now = _now_ms()
                db.execute(
                    "DELETE FROM active_turns WHERE owner=? OR expires<=?",
                    (owner, now),
                )
                if active:
                    db.execute(
                        "INSERT INTO active_turns VALUES(?,?)",
                        (owner, now + 300000),
                    )
                    db.execute("UPDATE queue SET revision=-1 WHERE lease IS NOT NULL")

    def retry(self) -> None:
        with self._lock:
            db = self._db()
            db.execute("UPDATE queue SET attempts=0,retry=0 WHERE lease IS NULL")

    def clear_queue(self) -> dict:
        with self._lock:
            db = self._db()
            with self._tx(db):
                cleared = self._scalar(db, "SELECT COUNT(*) FROM queue")
                db.execute("DELETE FROM queue")
                self._bump_revision(db)
        return {"ok": True, "cleared": cleared}

    def queue_status(self) -> dict:
        with self._lock:
            db = self._db()
            now = _now_ms()
            row = db.execute(
                """
                SELECT
                    COUNT(*),
                    COALESCE(SUM(CASE WHEN expires>? THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN retry>? AND attempts<4 THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(CASE WHEN attempts>=4 THEN 1 ELSE 0 END), 0),
                    COALESCE(SUM(attempts), 0)
                FROM queue
                """,
                (now, now),
            ).fetchone()
            return {
                "pending": int(row[0]),
                "inFlight": int(row[1]),
                "deferred": int(row[2]),
                "paused": int(row[3]),
                "failures": int(row[4]),
            }

    @staticmethod
    def _leased_messages(db: sqlite3.Connection, token: str) -> list[StoredMessage]:
        rows = db.execute(
            """
            SELECT m.id,m.session,m.role,m.content,m.at,m.status
            FROM queue q JOIN messages m ON m.id=q.human OR m.id=q.reply
            WHERE q.lease=? AND m.memory_allowed=1 AND m.status='complete' ORDER BY m.id
            """,
            (token,),
        ).fetchall()
        return [_row_message(r) for r in rows]

    def claim(self, route: str = "", share_existing_facts: bool = False) -> dict:
        with self._lock:
            self.maintain()
            db = self._db()
            with self._tx(db):
                now = _now_ms()
                target_route = route or ""
                if (
                    self._scalar(
                        db, "SELECT COUNT(*) FROM active_turns WHERE expires>?", now
                    )
                    > 0
                    or self._scalar(
                        db, "SELECT COUNT(*) FROM queue WHERE expires>?", now
                    )
                    > 0
                ):
                    return {"busy": True}
                token = uuid.uuid4().hex
                db.execute(
                    """
                    UPDATE queue SET lease=?,expires=?,revision=(SELECT value FROM meta WHERE key='revision')
                    WHERE human IN (
                        SELECT human FROM queue JOIN messages m ON m.id=human
                        WHERE attempts<4 AND retry<=? AND route=?
                        AND m.session=(SELECT s.session FROM queue q JOIN messages s ON s.id=q.human
                            WHERE q.attempts<4 AND q.retry<=? AND q.route=? ORDER BY q.human LIMIT 1)
                        ORDER BY human LIMIT 8)
                    """,
                    (token, now + 120000, now, target_route, now, target_route),
                )
                messages = self._leased_messages(db, token)
                if not messages:
                    nxt = self._scalar(
                        db,
                        "SELECT COALESCE(MIN(retry),0) FROM queue WHERE route=? AND attempts<4 AND retry>?",
                        target_route,
                        now,
                    )
                    return {"next": nxt}
                if (
                    target_route == "opencode-go" or target_route.startswith("hermes:")
                ) and not share_existing_facts:
                    fact_rows = db.execute(
                        "SELECT id,key,text,kind,state,importance,at,until_at,through_id,replaces,reason "
                        "FROM facts WHERE state='active' AND route=? ORDER BY at DESC,id DESC LIMIT 100",
                        (target_route,),
                    ).fetchall()
                else:
                    fact_rows = db.execute(
                        "SELECT id,key,text,kind,state,importance,at,until_at,through_id,replaces,reason "
                        "FROM facts WHERE state='active' AND (route='' OR route=?) ORDER BY at DESC,id DESC LIMIT 100",
                        (target_route,),
                    ).fetchall()
                facts = [_row_fact(r) for r in fact_rows]
        return {
            "token": token,
            "messages": [
                {
                    "id": m.id,
                    "role": m.role,
                    "excerpts": MemorySignal.excerpts(m.content, 2000),
                    "sentAt": temporal_stamp(m.at),
                    "relativeDays": temporal_references(m.content, m.at),
                }
                for m in messages
            ],
            "current": [
                {
                    "key": f.key,
                    "kind": f.kind,
                    "text": f.text[:300],
                }
                for f in facts
            ],
        }

    def release(self, token: str, failed: bool) -> None:
        with self._lock:
            db = self._db()
            flag = 1 if failed else 0
            db.execute(
                """
                UPDATE queue SET lease=NULL,expires=NULL,
                retry=CASE WHEN ?=1 THEN ?+min(3600000,30000*(1 << min(attempts,7))) ELSE 0 END,
                attempts=attempts+? WHERE lease=?
                """,
                (flag, _now_ms(), flag, token),
            )

    def apply(
        self,
        token: str,
        facts: list[Proposal],
        episode: list[Evidence],
        route: str = "",
    ) -> dict:
        with self._lock:
            db = self._db()
            with self._tx(db):
                now = _now_ms()
                revision = self._scalar(
                    db, "SELECT value FROM meta WHERE key='revision'"
                )
                messages = self._leased_messages(db, token)
                if not messages:
                    db.execute(
                        "UPDATE queue SET lease=NULL,expires=NULL WHERE lease=?",
                        (token,),
                    )
                    return {"stale": True, "expired": False}
                expired = (
                    self._scalar(
                        db,
                        "SELECT COUNT(*) FROM queue WHERE lease=? AND expires<=?",
                        token,
                        now,
                    )
                    != 0
                )
                revision_changed = (
                    self._scalar(
                        db,
                        "SELECT COUNT(*) FROM queue WHERE lease=? AND revision!=?",
                        token,
                        revision,
                    )
                    != 0
                )
                if expired:
                    db.execute(
                        """
                        UPDATE queue SET lease=NULL,expires=NULL,
                        retry=?+min(3600000,30000*(1 << min(attempts,7))),
                        attempts=attempts+1 WHERE lease=?
                        """,
                        (now, token),
                    )
                    return {"stale": True, "expired": True}
                if revision_changed:
                    db.execute(
                        "UPDATE queue SET lease=NULL,expires=NULL WHERE lease=?",
                        (token,),
                    )
                    return {"stale": True, "expired": False}

                batch_route = route or ""

                def matches(source: Evidence, user_only: bool) -> bool:
                    if (
                        not isinstance(source.quote, str)
                        or not (3 <= len(source.quote) <= 300)
                        or MemorySignal.noise(source.quote)
                    ):
                        return False
                    for m in messages:
                        if m.id == source.message_id and (
                            not user_only or m.role == "user"
                        ):
                            if any(
                                source.quote in part
                                for part in MemorySignal.excerpts(m.content, 2000)
                            ) and valid_quote(
                                m.content, source.quote, check_negation=user_only
                            ):
                                return True
                    return False

                accepted = 0
                seen: set[str] = set()
                for fact in facts[:12]:
                    if (
                        not (1 <= len(fact.sources) <= 2)
                        or not isinstance(fact.key, str)
                        or not _ASCII_KEY_RE.match(fact.key)
                        or not all(matches(s, True) for s in fact.sources)
                        or fact.key in seen
                    ):
                        continue
                    seen.add(fact.key)
                    text = " / ".join(s.quote for s in fact.sources)
                    if any(
                        self._scalar(
                            db,
                            "SELECT COUNT(*) FROM sources WHERE message=? AND quote=?",
                            s.message_id,
                            s.quote,
                        )
                        > 0
                        for s in fact.sources
                    ):
                        continue
                    if self._save_fact(
                        db,
                        FactCandidate(
                            fact.key,
                            text,
                            fact.kind,
                            fact.importance,
                            fact.confidence,
                            fact.ttl_days,
                            fact.sources,
                        ),
                        messages,
                        batch_route,
                    ):
                        accepted += 1

                moment = (
                    0 < len(episode) <= 7
                    and all(matches(s, False) for s in episode)
                    and self._save_personal_episode(
                        db,
                        CurationWindow(messages[0].session_id, revision, messages),
                        "interaction",
                        episode,
                        manual_note=False,
                    )
                )
                db.execute("DELETE FROM queue WHERE lease=?", (token,))
                if accepted > 0 or moment:
                    self._bump_revision(db)
                    self._invalidate_doc_cache_locked()
        return {
            "accepted": accepted,
            "rejected": len(facts) - accepted,
            "moment": bool(moment),
        }

"""Always-on continuity layer: kind-balanced personal facts and recent shared moments."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass
from datetime import datetime

from .temporal import from_unix_ms

MARKER = "Core memory brief"
MAX_CHARACTERS = 6000
_MAX_EPISODES = 8
_EPISODES_PER_DAY = 3
_FACT_CHARS = 280
_EPISODE_CHARS = 320
_KINDS = ("relationship", "profile", "preference", "event")
_WS_RE = re.compile(r"\s+")
_DIGIT_RE = re.compile(r"\d")
_WORD_RE = re.compile(r"[^\W_]+")

_STOP_WORDS = frozenset(
    (
        "i me my we us our you your the a an and or of to in on for with is was are were be been "
        "it this that those these what which when where how why do did does can could would should "
        "have has had remember recall tell please about just eu me meu minha nós nos nosso nossa "
        "você voces vocês seu sua o a os as um uma e ou de da do dos das para por com em no na "
        "que qual quais quando onde como porque foi era sou somos é são se lembrar lembra recorda "
        "diga pode sobre isso isto aquela aquele"
    ).split()
)

_SMALL_TALK_WORDS = frozenset(
    (
        "hello hi hiya howdy hey sup wassup whats up hows yo gm gn good morning afternoon evening night "
        "okay ok thanks thx thank bye goodbye lol lmao xd "
        "oi ola olá olar opa salve eae eai bom boa dia tarde noite tudo bem beleza blz td tá ta está esta vai "
        "obrigado obrigada valeu vlw tchau"
    ).split()
)
_SMALL_TALK_RE = re.compile(
    r"^(h+e+y+a*|h+i+|hel+o+|y+o+|o+i+e?|(h*a+h+)+a*h?|(he+)+|k{2,}|ha+|(rs)+|(xo)+)$",
    re.IGNORECASE,
)


def _terms(query: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for match in _WORD_RE.finditer(query):
        word = match.group(0)
        key = word.lower()
        if len(word) > 1 and key not in _STOP_WORDS and key not in seen:
            seen.add(key)
            out.append(word)
            if len(out) >= 24:
                break
    return out


def is_small_talk(text: str) -> bool:
    if not text or not text.strip() or len(text) > 80:
        return False
    if _DIGIT_RE.search(text):
        return False
    return all(
        w.lower() in _SMALL_TALK_WORDS or _SMALL_TALK_RE.match(w) for w in _terms(text)
    )


def _clip(text: str, maximum: int) -> str:
    collapsed = _WS_RE.sub(" ", text.strip())
    return (
        collapsed
        if len(collapsed) <= maximum
        else collapsed[: maximum - 1].rstrip() + "…"
    )


def _local(at_ms: int, now: datetime) -> datetime:
    return from_unix_ms(at_ms, now.tzinfo)


def _day(at_ms: int, now: datetime) -> str:
    return _local(at_ms, now).strftime("%Y-%m-%d")


def _ago(at_ms: int, now: datetime) -> str:
    days = (now.date() - _local(at_ms, now).date()).days
    if days <= 0:
        return "today"
    if days == 1:
        return "yesterday"
    return f"{days} days ago"


@dataclass(frozen=True)
class MemoryBrief:
    text: str
    fact_ids: list[int]
    source_ids: list[int]

    @staticmethod
    def empty() -> MemoryBrief:
        return MemoryBrief("", [], [])

    @staticmethod
    def build(
        store,
        now: datetime,
        current_session: set[int],
        budget: int = MAX_CHARACTERS,
        *,
        user_only_episodes: bool = False,
        maintain: bool = True,
    ) -> MemoryBrief:
        budget = min(budget, MAX_CHARACTERS)
        if budget < 600:
            return MemoryBrief.empty()
        header = (
            f"{MARKER} (always included; curated from earlier conversations; evidence-backed "
            "but incomplete and possibly out of date. The current conversation and newer explicit "
            "corrections take precedence. Use it for natural continuity; never recite it, and "
            "never turn a greeting into a status report):\n"
        )
        who_title = "About the user and your relationship:\n"
        lately_title = (
            "Recent shared moments from other conversations (newest first; historical, "
            "not current plans or ongoing activity):\n"
        )
        room = budget - len(header) - len(who_title) - len(lately_title)
        fact_room = (room * 3) // 5

        grouped: dict[str, list] = {}
        for f in store.facts(maintain=maintain):
            if f.kind in _KINDS:
                grouped.setdefault(f.kind, []).append(f)
        queues: dict[str, deque] = {
            kind: deque(
                sorted(items, key=lambda f: (f.importance, f.at, f.id), reverse=True)
            )
            for kind, items in grouped.items()
        }
        facts = []
        who_parts: list[str] = []
        who_len = 0
        while any(queues.values()):
            for kind in _KINDS:
                q = queues.get(kind)
                if not q:
                    continue
                f = q.popleft()
                until_part = (
                    f", valid until {_day(f.until, now)}" if f.until > 0 else ""
                )
                line = f"- [{f.kind}] {_clip(f.text, _FACT_CHARS)} (said {_day(f.at, now)}{until_part})\n"
                if who_len + len(line) <= fact_room:
                    who_parts.append(line)
                    who_len += len(line)
                    facts.append(f)

        lately_parts: list[str] = []
        lately_len = 0
        episode_sources: list[int] = []
        per_day: dict[str, int] = {}
        used = 0
        lately_room = room - who_len
        episodes = [
            d
            for d in store.recall_episodes()
            if not any(s in current_session for s in d.sources)
        ]
        episodes.sort(key=lambda d: (d.at, d.id), reverse=True)
        excerpts_by_ep = store.episode_excerpts_map(ep.id for ep in episodes)
        for ep in episodes:
            if used >= _MAX_EPISODES:
                break
            day = _day(ep.at, now)
            if per_day.get(day, 0) >= _EPISODES_PER_DAY:
                continue
            excerpts = excerpts_by_ep.get(ep.id, [])[:7]
            if not excerpts:
                continue
            if user_only_episodes:
                excerpts = [x for x in excerpts if x.role == "user"]
                if not excerpts:
                    continue
            raw = " ".join(
                f"{x.role}: {_WS_RE.sub(' ', x.quote.strip())}" for x in excerpts
            )
            text = _clip(raw, _EPISODE_CHARS)
            line = f"- {day} ({_ago(ep.at, now)}): {text}\n"
            if lately_len + len(line) > lately_room:
                continue
            lately_parts.append(line)
            lately_len += len(line)
            episode_sources.extend(x.message_id for x in excerpts)
            per_day[day] = per_day.get(day, 0) + 1
            used += 1

        if not facts and used == 0:
            return MemoryBrief.empty()
        parts = [header]
        if facts:
            parts.append(who_title)
            parts.extend(who_parts)
        if used > 0:
            parts.append(lately_title)
            parts.extend(lately_parts)
        seen_src: set[int] = set()
        sources: list[int] = []
        sources_by_fact = store.sources_map(f.id for f in facts)
        for f in facts:
            for src in sources_by_fact.get(f.id, ()):
                if src.message_id not in seen_src:
                    seen_src.add(src.message_id)
                    sources.append(src.message_id)
        for mid in episode_sources:
            if mid not in seen_src:
                seen_src.add(mid)
                sources.append(mid)
        return MemoryBrief("".join(parts), [f.id for f in facts], sources)

"""Message-time parsing, local timestamps, and relative-date reference extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta


def now_local() -> datetime:
    return datetime.now().astimezone()


def to_unix_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def from_unix_ms(at_ms: int, tz=None) -> datetime:
    dt = datetime.fromtimestamp(at_ms / 1000.0).astimezone()
    return dt.astimezone(tz) if tz is not None else dt


def stamp(at_ms: int) -> str:
    dt = from_unix_ms(at_ms)
    offset = dt.strftime("%z")
    tz = f"{offset[:3]}:{offset[3:]}" if len(offset) == 5 else offset
    return f"{dt.strftime('%Y-%m-%d %H:%M:%S')} {tz}"


_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_DATE_PREP_RE = re.compile(r"\b(on|em|no dia|from|since|desde|after|antes|before)\b")
_SINCE_RE = re.compile(r"\b(since|from|desde|after)\b")
_BEFORE_RE = re.compile(r"\b(before|antes)\b")
_LAST_24H_RE = re.compile(r"\b(last 24 hours|[uú]ltimas 24 horas)\b")
_SINCE_YESTERDAY_RE = re.compile(r"\b(since yesterday|desde ontem)\b")
_YESTERDAY_RE = re.compile(r"\b(yesterday|ontem)\b")
_TODAY_RE = re.compile(r"\b(today|hoje)\b")
_LAST_7D_RE = re.compile(
    r"\b(since last week|desde a semana passada|last seven days|[uú]ltimos 7 dias)\b"
)
_LAST_WEEK_RE = re.compile(r"\b(last week|semana passada)\b")
_LAST_MONTH_RE = re.compile(r"\b(last month|m[eê]s passado)\b")

_REL_WORDS = (
    ("yesterday", -1),
    ("ontem", -1),
    ("today", 0),
    ("hoje", 0),
    ("tomorrow", 1),
    ("amanhã", 1),
)
_REL_WORD_RES = [
    (word, days, re.compile(rf"(?i)\b{re.escape(word)}\b")) for word, days in _REL_WORDS
]
_DAYS_AGO_RE = re.compile(r"(?i)\b(?:(\d{1,4}) days ago|h[aá] (\d{1,4}) dias)\b")


@dataclass(frozen=True)
class MemoryPeriod:
    from_ms: int | None
    until_ms: int | None
    interpretation: str

    def contains(self, at_ms: int) -> bool:
        return (self.from_ms is None or at_ms >= self.from_ms) and (
            self.until_ms is None or at_ms < self.until_ms
        )

    @staticmethod
    def resolve(query: str, now: datetime) -> MemoryPeriod:
        q = query.lower()
        day = now.replace(hour=0, minute=0, second=0, microsecond=0)
        tz = now.tzinfo

        def days_period(
            first: datetime, last: datetime, interpretation: str
        ) -> MemoryPeriod:
            return MemoryPeriod(to_unix_ms(first), to_unix_ms(last), interpretation)

        dates: list[datetime] = []
        for match in _DATE_RE.finditer(q):
            try:
                parsed = datetime.strptime(match.group(0), "%Y-%m-%d")
            except ValueError:
                continue
            dates.append(datetime(parsed.year, parsed.month, parsed.day, tzinfo=tz))
            if len(dates) == 2:
                break

        if len(dates) == 2:
            return days_period(
                dates[0],
                dates[1] + timedelta(days=1),
                "Explicit inclusive calendar date range; filters message dates, not inferred event dates.",
            )
        if len(dates) == 1 and _DATE_PREP_RE.search(q):
            if _SINCE_RE.search(q):
                return MemoryPeriod(
                    to_unix_ms(dates[0]),
                    to_unix_ms(now) + 1,
                    "Since the specified message date.",
                )
            if _BEFORE_RE.search(q):
                return MemoryPeriod(
                    None,
                    to_unix_ms(dates[0]),
                    "Before the specified message date.",
                )
            return days_period(
                dates[0],
                dates[0] + timedelta(days=1),
                "On the specified message date.",
            )
        if _LAST_24H_RE.search(q):
            return days_period(
                now - timedelta(hours=24),
                now + timedelta(milliseconds=1),
                "Rolling last 24 hours.",
            )
        if _SINCE_YESTERDAY_RE.search(q):
            return days_period(
                day - timedelta(days=1),
                now + timedelta(milliseconds=1),
                "Since yesterday's local midnight.",
            )
        if _YESTERDAY_RE.search(q):
            return days_period(
                day - timedelta(days=1),
                day,
                "Previous local calendar day.",
            )
        if _TODAY_RE.search(q):
            return days_period(
                day,
                day + timedelta(days=1),
                "Current local calendar day.",
            )
        if _LAST_7D_RE.search(q):
            return days_period(
                now - timedelta(days=7),
                now + timedelta(milliseconds=1),
                "Rolling seven days.",
            )
        if _LAST_WEEK_RE.search(q):
            monday = day - timedelta(days=day.weekday())
            return days_period(
                monday - timedelta(days=7),
                monday,
                "Previous Monday-to-Monday local calendar week.",
            )
        if _LAST_MONTH_RE.search(q):
            first = day.replace(day=1)
            if first.month == 1:
                prev_first = first.replace(year=first.year - 1, month=12)
            else:
                prev_first = first.replace(month=first.month - 1)
            return days_period(
                prev_first,
                first,
                "Previous local calendar month.",
            )
        return MemoryPeriod(
            None,
            None,
            "No message-date restriction. Event time and message time may differ.",
        )


def references(text: str, at_ms: int) -> dict[str, str]:
    sent = from_unix_ms(at_ms)
    result: dict[str, str] = {}
    for word, delta_days, rx in _REL_WORD_RES:
        if rx.search(text):
            result[word] = (sent + timedelta(days=delta_days)).strftime("%Y-%m-%d")
    for match in _DAYS_AGO_RE.finditer(text):
        raw = match.group(1) if match.group(1) is not None else match.group(2)
        days = int(raw)
        result[match.group(0)] = (sent - timedelta(days=days)).strftime("%Y-%m-%d")
    return result


def describe(message, now: datetime, excerpt: str | None = None) -> dict:
    body = excerpt if excerpt is not None else message.content
    delta_ms = to_unix_ms(now) - message.at
    return {
        "Id": message.id,
        "SessionId": message.session_id,
        "Role": message.role,
        "Content": body,
        "Excerpted": excerpt is not None and excerpt != message.content,
        "OriginalCharacters": len(message.content),
        "SentAt": stamp(message.at),
        "ElapsedSeconds": int(delta_ms / 1000),
        "ElapsedDays": delta_ms / 86400000.0,
        "RelativeDateReferences": references(body, message.at),
        "Status": message.status,
    }

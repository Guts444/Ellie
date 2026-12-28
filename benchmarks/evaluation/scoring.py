"""Predefined evidence metrics. Each topic, not each shuffle, is a sampling unit."""

import math
import random
from collections import Counter
from statistics import mean

from .corpus import SEEDS, SIZES, TOPICS, history, questions

SYSTEMS = {
    "semantic": "Ellie semantic",
    "keyword": "Ellie keyword",
    "mem0": "Mem0 local",
    "hermes": "Hermes history",
}


def validate(records):
    expected = {(s, n, seed) for s in SYSTEMS for n in SIZES for seed in SEEDS}
    found = {(r["system"], r["size"], r["seed"]) for r in records}
    if found != expected or len(records) != len(expected):
        raise ValueError("Incomplete or duplicate retrieval runs")
    for run in records:
        seed = run["seed"]
        docs = dict(history(seed, run["size"]))
        keys = [(r["topic"], r["kind"]) for r in run["rows"]]
        if Counter(keys) != Counter((t, k) for t, k, _ in questions(seed)):
            raise ValueError("Case mismatch")
        for row in run["rows"]:
            hits = row["hits"]
            if (
                len(hits) > 3
                or len(set(hits)) != len(hits)
                or not set(hits) <= docs.keys()
                or row["ms"] < 0
                or not math.isfinite(row["ms"])
            ):
                raise ValueError("Invalid hits or timing")


def score(row):
    hits = row["hits"]

    def rank(suffix):
        key = row["topic"] + "." + suffix
        return hits.index(key) + 1 if key in hits else 4

    new, old = rank("revision"), rank("original")
    if row["kind"] == "change":
        return {"both": max(new, old) <= 3}
    return {
        "first": new == 1,
        "found": new <= 3,
        "stale_first": old < new,
        "reciprocal": 1 / new if new <= 3 else 0,
    }


def percentile(values, q):
    return sorted(values)[math.ceil(len(values) * q) - 1]


def paired(rows, baseline, metric="found"):
    # Average over repeated shuffles within each topic before resampling paired gaps.
    def rates(system):
        return [
            mean(
                score(r)[metric]
                for r in rows[system]
                if r["topic"] == t["id"] and metric in score(r)
            )
            for t in TOPICS
        ]

    gaps = [a - b for a, b in zip(rates("semantic"), rates(baseline))]
    rng = random.Random(702)
    draws = [sum(rng.choices(gaps, k=len(gaps))) / len(gaps) for _ in range(5000)]
    return tuple(
        100 * x
        for x in (mean(gaps), percentile(draws, 0.025), percentile(draws, 0.975))
    )


def counts(rows, key):
    values = [s[key] for s in map(score, rows) if key in s]
    return f"{sum(values)}/{len(values)}"


def retrieval_report(records):
    validate(records)
    lines = [
        "## Evidence retrieval",
        "",
        "Current questions target the revision. Change questions require both original and revision in the first three results. Old ahead counts a higher-ranked original even when the revision is missing. Lower is better for old ahead and latency.",
        "",
        "| Turns | System | Current @1 | Current @3 | Old ahead | Both @3 | MRR@3 | Warm p50 / p95 ms |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    comparisons, groups = [], []
    for size in SIZES:
        by_system = {
            k: [
                row
                for run in records
                if run["size"] == size and run["system"] == k
                for row in run["rows"]
            ]
            for k in SYSTEMS
        }
        for system, rows in by_system.items():
            ms = [r["ms"] for r in rows]
            mrr = mean(score(r)["reciprocal"] for r in rows if r["kind"] == "current")
            cells = " | ".join(
                counts(rows, key) for key in ("first", "found", "stale_first", "both")
            )
            lines.append(
                f"| {size} | {SYSTEMS[system]} | {cells} | {mrr:.3f} | {percentile(ms, 0.5):.1f} / {percentile(ms, 0.95):.1f} |"
            )
            if system != "semantic":
                intervals = []
                for metric in ("found", "both"):
                    diff, lo, hi = paired(by_system, system, metric)
                    intervals.append(f"{diff:+.1f} [{lo:+.1f}, {hi:+.1f}]")
                comparisons.append(
                    f"| {size} | {SYSTEMS[system]} | " + " | ".join(intervals) + " |"
                )
        if size == max(SIZES):
            for group in sorted({t["group"] for t in TOPICS}):
                ids = {t["id"] for t in TOPICS if t["group"] == group}
                vals = [
                    counts([r for r in rows if r["topic"] in ids], "found")
                    for rows in by_system.values()
                ]
                groups.append(f"| {group} | " + " | ".join(vals) + " |")
    misses = Counter(
        r["topic"]
        for r in by_system["semantic"]
        if r["kind"] == "current" and not score(r)["found"]
    )
    lines.extend(
        [
            "",
            f"### Current @3 at {max(SIZES)} turns",
            "",
            "| Group | " + " | ".join(SYSTEMS.values()) + " |",
            "|---|" + "---:|" * len(SYSTEMS),
            *groups,
            "",
            "Ellie semantic misses by topic and ordering count — "
            + (", ".join(f"`{t}` ({n})" for t, n in sorted(misses.items())) or "none")
            + ".",
            "",
            "### Paired differences in percentage points",
            "",
            "Ellie semantic minus each baseline, with 95% topic bootstrap intervals. The same 24 topics were shuffled three ways. Intervals describe sensitivity to topic selection within this synthetic set.",
            "",
            "| Turns | Baseline | Current @3 | Both @3 |",
            "|---:|---|---:|---:|",
            *comparisons,
        ]
    )
    return lines

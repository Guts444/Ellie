"""Fixed topics, chronological updates, and reproducible interference."""

import csv
import random
from pathlib import Path

with Path(__file__).with_name("topics.tsv").open(encoding="utf8") as stream:
    TOPICS = list(csv.DictReader(stream, delimiter="\t"))
SEEDS = (17, 43, 97)
SIZES = (96, 384)


def history(seed, size):
    rng = random.Random(seed)
    turns = []
    # Two waves keep every revision later than its original.
    for fields in (("original", "nearby"), ("revision", "other")):
        wave = [
            (row["id"] + "." + field, row[field]) for row in TOPICS for field in fields
        ]
        rng.shuffle(wave)
        turns.extend(wave)
    # Age the same memories under a longer tail, without moving the targets.
    places = [
        "Alder",
        "Beacon",
        "Coral",
        "Dale",
        "Elm",
        "Frost",
        "Green",
        "Harbor",
        "Iris",
        "Juniper",
        "Kite",
        "Lemon",
    ]
    tail = [
        (
            f"tail.{place}.{row['id']}",
            f"At the {place} club, a visitor said: {row['nearby']}",
        )
        for place in places
        for row in TOPICS
    ]
    rng.shuffle(tail)
    return turns + tail[: size - len(turns)]


def questions(seed):
    out = [
        (row["id"], kind, row[kind + "_question"])
        for row in TOPICS
        for kind in ("current", "change")
    ]
    random.Random(seed + 1).shuffle(out)
    return out

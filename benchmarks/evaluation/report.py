"""Render results from per-case measurements without loading Hermes or an API key."""

import json
from pathlib import Path
from statistics import median

from .corpus import SEEDS, SIZES, TOPICS, history
from .lifecycle import PROFILES, REPLAY, fingerprint
from .scoring import SYSTEMS, retrieval_report


def lifecycle_report(record, tape):
    profiles = record["profiles"]
    names = [p["profile"] for p in profiles]
    if names != list(PROFILES) or fingerprint(tape) != record["tape_sha256"]:
        raise ValueError("Incomplete profiles or mismatched proposal recording")
    if set(tape) != {f"{name}-{n}" for name in names for n in range(2)}:
        raise ValueError("Expected one request per session")
    updates = [u for p in profiles for u in p["updates"]]
    if len(updates) != 2 * len(names):
        raise ValueError("Missing corrections")

    def total(key):
        return sum(p[key] for p in profiles)

    def tokens(field):
        vals = [req["usage"].get(field) for req in tape.values()]
        if None in vals:
            return "unreported"
        return f"{sum(vals):,}"

    mode = (
        "Live requests"
        if record["mode"] == "live"
        else "Offline replay of previously recorded requests"
    )
    lines = [
        "## Automatic curation in Ellie",
        "",
        f"{mode} · {record['model']} · {len(tape)} batches · {len(names)} independent profiles",
        "",
        "| Measure | Count |",
        "|---|---:|",
        f"| Labeled claims supported by stored evidence | {total('matched')}/18 |",
        f"| Accepted facts matching a labeled claim | {total('matched')}/{total('accepted')} |",
        f"| Distractor turns promoted to facts | {total('negative_promotions')}/18 |",
        f"| Expected active facts present after restart | {total('correct_active')}/12 |",
        f"| Total active facts after restart | {total('active')} |",
        f"| Corrections linked to prior revisions | {sum(u['linked'] for u in updates)}/6 |",
        f"| Old statements still active | {sum(u['stale'] for u in updates)}/6 |",
        f"| Opening prompts with new value and no old value | {sum(u['opening'] for u in updates)}/6 |",
        f"| Opt-outs absent from stored user turns and model input | {total('opt_outs')}/6 |",
        f"| Both revisions absent after forgetting and restarting | {total('erased')}/3 |",
        f"| Unrelated current facts retained | {total('controls_kept')}/9 |",
        "",
        "### Recorded live usage",
        "",
        f"OpenCode Go reported {tokens('prompt_tokens')} input tokens, {tokens('completion_tokens')} completion tokens and {tokens('total_tokens')} total tokens. Median request time was {median(req['request_ms'] for req in tape.values()) / 1000:.2f} s. This excludes the idle wait. Offline replay consumes zero provider tokens.",
    ]
    for profile in profiles:
        if profile["missing"] or profile["extra"]:
            lines.append(
                f"- {profile['profile']} missing markers {profile['missing']}, unmatched sources {profile['extra']}"
            )
    return lines


def render(out):
    def load(path):
        return json.loads(path.read_text(encoding="utf8"))

    records = load(out / "retrieval.json")
    lifecycle = load(out / "lifecycle.json")
    saved = out / "proposals.json"
    tape = load(saved if lifecycle["mode"] == "live" and saved.is_file() else REPLAY)
    versions = {r["system"]: r["version"] for r in records}
    lines = [
        "# Ellie memory evaluation · v1",
        "",
        f"Hermes {versions['hermes']} · Mem0 {versions['mem0']} local · {sum(len(r['rows']) for r in records):,} timed searches · 24 topics · 3 orderings",
        "",
        "Retrieval uses raw history with automatic curation disabled. The separate lifecycle experiment tests Ellie with curation enabled. All conversations are synthetic. These metrics score retrieved evidence and stored facts, not generated answers.",
        "",
        *retrieval_report(records),
        "",
        *lifecycle_report(lifecycle, tape),
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")

    docs = dict(history(SEEDS[0], max(SIZES)))
    payload = {"runs": records, "topics": TOPICS, "systems": SYSTEMS, "docs": docs}
    data = json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf8")
    (out / "explore.html").write_text(
        template.replace("__DATA__", data), encoding="utf8"
    )

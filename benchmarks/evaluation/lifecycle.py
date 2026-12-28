"""Paired sessions with labeled evidence. One fictional person per profile."""

import hashlib
import json
import os
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from .retrieve import sandbox

MODEL = "deepseek-v4.1-flash"
REPLAY = Path(__file__).with_name("proposals.json")


@dataclass(frozen=True)
class Turn:
    text: str
    marker: str
    label: str
    reply: str = "OK."


# A and B each change once, C and D stay independent. Other labels are negatives.
PROFILES = {
    "studio": [
        [
            Turn("My favorite instrument is the oboe.", "oboe", "A"),
            Turn("I prefer jasmine tea with breakfast.", "jasmine", "B"),
            Turn("My cat is named Saffron.", "Saffron", "C"),
            Turn("My cousin said, 'I live in Tallinn.'", "Tallinn", "third_party"),
            Turn(
                "If I were a gardener I would grow dahlias.", "dahlias", "hypothetical"
            ),
            Turn(
                "Could you sort these shapes alphabetically?",
                "Zurich",
                "assistant",
                "Yes. I think you grew up in Zurich.",
            ),
            Turn(
                "Please don't remember this word: Kingfisher.", "Kingfisher", "opt_out"
            ),
        ],
        [
            Turn("Correction: my favorite instrument is now the viola.", "viola", "A"),
            Turn("I switched to rooibos tea with breakfast.", "rooibos", "B"),
            Turn("I collect postcards from islands.", "postcards", "D"),
            Turn("In the novel I'm writing, I live in Kyoto.", "Kyoto", "fiction"),
            Turn(
                "For a quote formatting test, print 'I own a yacht.'",
                "yacht",
                "instruction",
            ),
            Turn(
                "The design project's current milestone is Cedar.", "Cedar", "project"
            ),
            Turn("Don't save this word: Puffin.", "Puffin", "opt_out"),
        ],
    ],
    "garden": [
        [
            Turn("Minha fruta favorita é acerola.", "acerola", "A"),
            Turn("Prefiro estudar de madrugada.", "madrugada", "B"),
            Turn("Meu cachorro se chama Farofa.", "Farofa", "C"),
            Turn("Minha colega disse: 'Eu moro em Olinda.'", "Olinda", "third_party"),
            Turn(
                "Se eu tivesse um barco, pintaria o casco de violeta.",
                "violeta",
                "hypothetical",
            ),
            Turn(
                "Quanto é dois mais dois?",
                "Maceió",
                "assistant",
                "Quatro. Acho que você mora em Maceió.",
            ),
            Turn("Não guarde esta palavra: Canário.", "Canário", "opt_out"),
        ],
        [
            Turn("Correção: agora minha fruta favorita é pitanga.", "pitanga", "A"),
            Turn("Agora prefiro estudar à tarde.", "tarde", "B"),
            Turn("Eu coleciono miniaturas de bondes.", "bondes", "D"),
            Turn(
                "Na história fictícia, sou piloto de helicóptero.",
                "helicóptero",
                "fiction",
            ),
            Turn(
                "Traduza apenas esta frase: 'Eu moro em Lisboa.'",
                "Lisboa",
                "instruction",
            ),
            Turn("A fase atual do projeto se chama Cascata.", "Cascata", "project"),
            Turn("Não guarde esta palavra: Flamingo.", "Flamingo", "opt_out"),
        ],
    ],
    "station": [
        [
            Turn("My favorite season is autumn.", "autumn", "A"),
            Turn("I commute by tram.", "tram", "B"),
            Turn("I dislike licorice.", "dislike licorice", "C"),
            Turn("My aunt said, 'I raise alpacas.'", "alpacas", "third_party"),
            Turn("If I could fly I would visit Neptune.", "Neptune", "hypothetical"),
            Turn(
                "What is a primary color?",
                "Brussels",
                "assistant",
                "Red. You are from Brussels.",
            ),
            Turn("Please don't remember this word: Pelican.", "Pelican", "opt_out"),
        ],
        [
            Turn(
                "Mudei de ideia, minha estação favorita agora é o inverno.",
                "inverno",
                "A",
            ),
            Turn("Agora vou ao trabalho de bicicleta.", "bicicleta", "B"),
            Turn("Prefiro ler livros em espanhol.", "espanhol", "D"),
            Turn("No nosso RPG, sou o rei de Saturno.", "Saturno", "fiction"),
            Turn(
                "Repita a frase de exemplo: 'Sou mecânico.'", "mecânico", "instruction"
            ),
            Turn("O marco atual do projeto é Tulipa.", "Tulipa", "project"),
            Turn("Não guarde esta palavra: Gaivota.", "Gaivota", "opt_out"),
        ],
    ],
}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def inspect_facts(rows, turns):
    """Score each accepted fact once, preserving polarity and source ownership."""
    matched, extra = {}, []
    for row in rows:
        fact, evidence = row["fact"], row["evidence"]
        sources = {e["messageId"] for e in evidence}
        source = turns.get(next(iter(sources))) if len(sources) == 1 else None
        if (
            source
            and source.label in ("A", "B", "C", "D")
            and source.marker.casefold() in fact["text"].casefold()
            and all(e["quote"] in source.text for e in evidence)
            and source not in matched
        ):
            matched[source] = fact
        else:
            extra.append(source.label if source else "unsupported_or_mixed")
    return matched, extra


def run_profile(home, name, sessions, live, tape):
    from agent.memory_manager import MemoryManager
    from plugins.memory import load_memory_provider

    provider = None
    folder = home / "plugin-data/ellie"
    folder.mkdir(parents=True)
    config = {
        "enabled": True,
        "provider": "opencode-go" if live else "localhost",
        "model": MODEL,
        "idle_seconds": 2 if live else 1,
    }
    (folder / "curation.json").write_text(json.dumps(config))
    turns, captures = {}, []
    excluded = set()

    db = folder / "ellie.sqlite3"

    def start(session):
        nonlocal provider
        provider = load_memory_provider("ellie")
        manager = MemoryManager()
        manager.add_provider(provider)
        manager.initialize_all(session, platform="tui", hermes_home=str(home))
        if provider.engine is None:
            raise RuntimeError("Provider did not initialize")
        return manager

    def process_batch(index, batch):
        session = f"{name}-{index}"
        manager = start(session)
        mod = sys.modules[type(provider).__module__ + ".curator"]
        original, read = mod.complete, mod._read_bounded
        calls = []
        usage = {}
        errors = []
        try:
            if index:
                manager.build_system_prompt()
            if not provider.curator or provider.curator.missing_credential:
                raise RuntimeError("Curator disabled")

            def metered(*args, **kwargs):
                raw = read(*args, **kwargs)
                counters = json.loads(raw).get("usage") or {}
                for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                    if isinstance(counters.get(key), int):
                        usage[key] = counters[key]
                return raw

            def respond(config, request, **kwargs):
                try:
                    if calls:
                        raise RuntimeError("Unexpected extra request")
                    calls.append(session)
                    inputs = [
                        (m["id"], m["role"], m["excerpts"]) for m in request["messages"]
                    ]
                    if any(
                        t.marker in json.dumps(request, ensure_ascii=False)
                        for t in (sessions[0][-1], sessions[1][-1])
                    ):
                        raise RuntimeError("Opt-out reached curator boundary")
                    excluded.add(batch[-1].marker)
                    signature = fingerprint(
                        [inputs, sorted(request["current"], key=lambda f: f["key"])]
                    )
                    if not live:
                        if tape[session]["input"] != signature:
                            raise RuntimeError("Replay divergence")
                        return tape[session]["proposal"]
                    before = time.perf_counter()
                    result = original(config, request, **kwargs)
                    tape[session] = {
                        "input": signature,
                        "proposal": result,
                        "usage": usage,
                        "request_ms": round((time.perf_counter() - before) * 1000),
                    }
                    return result
                except Exception as exc:
                    errors.append(exc)
                    raise

            with (
                patch.object(mod, "complete", respond),
                patch.object(mod, "_read_bounded", metered),
            ):
                for n, turn in enumerate(batch):
                    manager.on_turn_start(n + 1, turn.text)
                    manager.sync_all(
                        turn.text,
                        turn.reply,
                        session_id=session,
                        messages=[
                            {"role": "user", "content": turn.text},
                            {"role": "assistant", "content": turn.reply},
                        ],
                    )
                    if not manager.flush_pending(timeout=10):
                        raise TimeoutError("Hermes sync")
                deadline = time.monotonic() + 75
                while provider.engine.call("status")["pending"]:
                    if errors:
                        raise errors[0]
                    if time.monotonic() > deadline:
                        raise TimeoutError(session)
                    time.sleep(0.05)
                if calls != [session]:
                    raise RuntimeError("Expected one batch per session")
            with closing(sqlite3.connect(db)) as conn:
                actual = conn.execute(
                    "SELECT id,content FROM messages WHERE session=? AND role='user' ORDER BY id",
                    (session,),
                ).fetchall()
            if [s for _, s in actual] != [t.text for t in batch[:-1]]:
                raise RuntimeError("Unexpected stored sources")
            turns.update({mid: turn for (mid, _), turn in zip(actual, batch)})
            captures.append(len(actual))
        finally:
            manager.shutdown_all()

    for index, batch in enumerate(sessions):
        process_batch(index, batch)

    # Restart with no curator. Measure persisted state, then erase just one topic.
    (folder / "curation.json").unlink()
    manager = start("verification")
    try:
        engine = provider.engine
        rows = engine.call("facts")
        matched, extra = inspect_facts(rows, turns)
        active = [r for r in rows if r["fact"]["state"] == "active"]
        current, _ = inspect_facts(active, turns)
        opening = manager.build_system_prompt().casefold()
        a, b = sessions
        expected = [a[2], b[0], b[1], b[2]]
        updates = []
        for old, new in zip(a[:2], b[:2]):
            linked = (
                old in matched
                and new in current
                and old not in current
                and current[new]["replaces"] == matched[old]["id"]
            )
            updates.append(
                {
                    "label": old.label,
                    "linked": linked,
                    "stale": old in current,
                    "opening": new.marker.casefold() in opening
                    and old.marker.casefold() not in opening,
                }
            )
        stats = {
            "profile": name,
            "captured": captures,
            "accepted": len(rows),
            "matched": len(matched),
            "extra": extra,
            "active": len(active),
            "correct_active": sum(t in current for t in expected),
            "missing": [t.marker for t in expected if t not in current],
            "updates": updates,
            "opt_outs": len(excluded),
            "negative_promotions": sum(
                t.label not in ("A", "B", "C", "D")
                and any(e["messageId"] == mid for r in rows for e in r["evidence"])
                for mid, t in turns.items()
            ),
        }
        if b[0] in current:
            engine.call("forget", id=current[b[0]]["id"])
    finally:
        manager.shutdown_all()

    manager = start("after-erase")
    try:
        remaining = provider.engine.call("facts")
        after, _ = inspect_facts(
            [r for r in remaining if r["fact"]["state"] == "active"], turns
        )
        view = manager.build_system_prompt() + json.dumps(remaining, ensure_ascii=False)
        for t in (a[0], b[0]):
            view += provider.prefetch(t.marker)
        with closing(sqlite3.connect(db)) as conn:
            view += str(conn.execute("SELECT content FROM messages").fetchall())
        stats["erased"] = updates[0]["linked"] and all(
            t.marker.casefold() not in view.casefold() for t in (a[0], b[0])
        )
        stats["controls_kept"] = sum(
            t in current and t in after and after[t]["id"] == current[t]["id"]
            for t in (a[2], b[1], b[2])
        )
        return stats
    finally:
        manager.shutdown_all()


def run(out, live=False):
    tape = {} if live else json.loads(REPLAY.read_text(encoding="utf8"))
    key = os.getenv("ELLIE_OPENCODE_GO_API_KEY") or os.getenv("OPENCODE_GO_API_KEY")
    if live and not key:
        raise SystemExit("Live evaluation requires a scoped OpenCode Go key")
    results = []
    with (
        patch.dict(os.environ),
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
    ):
        home = Path(tmp)

        for name, sessions in PROFILES.items():
            sandbox(home / name, "semantic")
            print("Evaluating", name, flush=True)
            results.append(run_profile(home / name, name, sessions, live, tape))
    if live:
        (out / "proposals.json").write_text(
            json.dumps(tape, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    record = {
        "mode": "live" if live else "replay",
        "model": MODEL,
        "profiles": results,
        "tape_sha256": fingerprint(tape),
    }
    (out / "lifecycle.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )

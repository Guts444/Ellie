"""Explicit, paid integration check. Only synthetic messages in a fresh Hermes home."""

import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

if (
    not (
        os.environ.get("ELLIE_OPENCODE_GO_API_KEY")
        or os.environ.get("OPENCODE_GO_API_KEY")
    )
    or sys.argv[1:] != ["--live"]
):
    raise SystemExit(
        "Requires --live and ELLIE_OPENCODE_GO_API_KEY or OPENCODE_GO_API_KEY. Sends synthetic fixtures to OpenCode Go."
    )

sandbox = tempfile.TemporaryDirectory(prefix="ellie-live-", ignore_cleanup_errors=True)
home = Path(sandbox.name)
os.environ["HERMES_HOME"] = str(home)
shutil.copytree(
    Path(__file__).resolve().parents[1] / "dist/ellie", home / "plugins/ellie"
)
(home / "config.yaml").write_text(
    "memory:\n  provider: ellie\nplugins:\n  isolation: in_process\n"
)
data = home / "plugin-data/ellie"
data.mkdir(parents=True)
model = "deepseek-v4.1-flash"
(data / "curation.json").write_text(
    json.dumps(dict(enabled=True, provider="opencode-go", model=model, idle_seconds=2))
)

from agent.memory_manager import MemoryManager
from plugins.memory import load_memory_provider


def create_manager(session):
    manager = MemoryManager()
    provider = load_memory_provider("ellie")
    manager.add_provider(provider)
    manager.initialize_all(session, platform="tui")
    assert provider.curator is not None
    return manager, provider


def batch(manager, p, session, turns):
    start = time.monotonic()
    for n, (user, reply) in enumerate(turns):
        manager.on_turn_start(n + 1, user)
        manager.sync_all(user, reply, session_id=session)
        assert manager.flush_pending(timeout=10)
    assert p.engine.call("status")["pending"]
    while time.monotonic() - start < 65:
        status = p.engine.call("status")
        if status["failures"]:
            raise RuntimeError("Live curation deferred")
        if not status["pending"]:
            break
        time.sleep(0.3)
    assert not status["pending"]
    facts = p.engine.call("facts")
    print(model, session, round(time.monotonic() - start, 2), "seconds", flush=True)
    print(
        [(f["fact"]["key"], f["fact"]["text"], f["fact"]["state"]) for f in facts],
        flush=True,
    )
    return facts


manager, p = create_manager("first")
try:
    facts = batch(
        manager,
        p,
        "first",
        [
            ("My favorite fruit is mango.", "I think you also live in Canterbury."),
            ("Prefiro respostas curtas em português.", "Tudo bem."),
            ("My friend said 'I live in Osaka'. That's her story.", "Understood."),
            (
                "Our running joke is that the imaginary submarine is called Teacup.",
                "Aye, Captain Teacup!",
            ),
            ("Please don't remember my secret word papaya.", "Understood."),
        ],
    )
    assert not p.engine.call("history", query="papaya")
    assert len(facts) == 2 and all(f["evidence"] for f in facts)
    assert any("mango" in f["fact"]["text"] for f in facts)
    assert any("curtas" in f["fact"]["text"] for f in facts)
finally:
    manager.shutdown_all()

manager, p = create_manager("second")
try:
    opening = manager.build_system_prompt()
    assert "Teacup" in opening and "mango" in opening
    facts = batch(
        manager,
        p,
        "second",
        [("Correction: my favorite fruit is now a pear, no longer mango.", "Got it.")],
    )
    active = [f["fact"] for f in facts if f["fact"]["state"] == "active"]
    assert len(active) == 2 and any(
        "pear" in f["text"] and f["replaces"] for f in active
    )
    recalled = manager.prefetch_all("What did I say about mango?", session_id="second")
    assert "pear" in recalled
    print(
        "PASS: automatic capture, exclusions, bilingual facts, attribution, episode, restart, correction"
    )
finally:
    manager.shutdown_all()

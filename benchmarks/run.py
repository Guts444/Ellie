"""Offline original-message recall. No model judgments or private chat data."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from cases import CASES, DOCUMENTS

root = Path(__file__).resolve().parents[1]
temp = tempfile.TemporaryDirectory(prefix="ellie-bench-", ignore_cleanup_errors=True)
home = Path(temp.name)
os.environ["HERMES_HOME"] = str(home)
shutil.copytree(root / "dist/ellie", home / "plugins/ellie")
(home / "config.yaml").write_text(
    "memory:\n  provider: ellie\nplugins:\n  isolation: in_process\n"
)
from persistence_assembly import open_persistence, profile_scope
from persistence.conversation.sessions import NewSession
from persistence.conversation.messages import NewMessage
from plugins.memory import load_memory_provider
import hermes_cli

mem_python = root / (
    ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
)
out = subprocess.check_output(
    [mem_python, "-B", Path(__file__).with_name("mem0_local.py")],
    env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    text=True,
)
results = {"Mem0": json.loads(out.splitlines()[-1]), "Hermes": [], "Ellie": []}
provider = load_memory_provider("ellie")
provider.initialize("capture", hermes_home=str(home), platform="cli")
try:
    with open_persistence(profile_scope(), eager=True) as db:
        for i, doc in enumerate(DOCUMENTS):
            sid = f"fixture-{i}"
            db.sessions.create(NewSession(session_id=sid, source="cli"))
            for role, text in (("user", doc), ("assistant", "OK.")):
                db.messages.append(
                    sid, NewMessage.from_live({"role": role, "content": text})
                )
            provider.sync_turn(doc, "OK.", session_id=sid)
        provider.queue_prefetch("warm")
        for category, target, _, query in CASES:
            # Disjoin content words for native FTS instead of requiring a phrase match.
            terms = re.findall(r"[^\W_]{2,}", query.lower())
            expression = " OR ".join(dict.fromkeys(f'"{t}"' for t in terms))
            hits = db.search.search_messages(expression, role_filter=["user"], limit=3)
            docs = [DOCUMENTS[int(hit.session_id.split("-")[-1])] for hit in hits]
            results["Hermes"].append(docs.index(target) + 1 if target in docs else 0)
            text = json.loads(
                provider.handle_tool_call("ellie_search", {"query": query})
            )["history"]
            assert "Local semantic" in text
            originals = [
                json.loads(line)
                for line in text.splitlines()
                if line.startswith('{"Id":')
            ]
            docs = [m["Content"] for m in originals if m["Role"] == "user"][:3]
            results["Ellie"].append(docs.index(target) + 1 if target in docs else 0)
finally:
    provider.shutdown()
print("Hermes", hermes_cli.__version__)
for name, ranks in results.items():
    assert len(ranks) == len(CASES)
    print(
        name,
        "top-1",
        ranks.count(1),
        "top-3",
        sum(bool(r) for r in ranks),
        "MRR@3",
        round(sum(1 / r for r in ranks if r) / len(ranks), 3),
    )
    for group in sorted(set(c[0] for c in CASES)):
        group_ranks = [r for case, r in zip(CASES, ranks) if case[0] == group]
        print(group, group_ranks.count(1), sum(bool(r) for r in group_ranks))
print(json.dumps(results))

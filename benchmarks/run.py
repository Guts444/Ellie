"""Offline original-message recall. No model judgments or private chat data."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from cases import CASES, DOCUMENTS

root = Path(__file__).resolve().parents[1]
reply_mode = os.environ.get("ELLIE_REPLY_MODE", "stub").strip().lower()
if reply_mode not in ("stub", "echo"):
    raise SystemExit("ELLIE_REPLY_MODE must be 'stub' or 'echo'")


def assistant_reply(doc):
    return "OK." if reply_mode == "stub" else f"Got it, noted: {doc}"


def eval_ellie(package_dir, expected_mode):
    temp = tempfile.TemporaryDirectory(prefix="ellie-bench-", ignore_cleanup_errors=True)
    home = Path(temp.name)
    try:
        shutil.copytree(package_dir, home / "plugins/ellie")
        (home / "config.yaml").write_text(
            "memory:\n  provider: ellie\nplugins:\n  isolation: in_process\n",
            encoding="utf-8",
        )
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override
        from plugins.memory import load_memory_provider

        tok = set_hermes_home_override(home)
        try:
            provider = load_memory_provider("ellie")
            provider.initialize("capture", hermes_home=str(home), platform="cli")
            try:
                for i, doc in enumerate(DOCUMENTS):
                    provider.sync_turn(doc, assistant_reply(doc), session_id=f"fixture-{i}")
                # Fully warm the vector cache before timed/scored recall.
                for _ in range(16):
                    if not provider.engine.call("index", max=64)["pending"]:
                        break
                search_user, search_all, prefetch_user, prefetch_all = [], [], [], []
                for _, target, _, query in CASES:
                    text = json.loads(
                        provider.handle_tool_call("ellie_search", {"query": query})
                    )["history"]
                    if text:
                        assert expected_mode in text, text[:200]
                    originals = [
                        json.loads(line)
                        for line in text.splitlines()
                        if line.startswith('{"Id":')
                    ]
                    u_docs = [m["Content"] for m in originals if m["Role"] == "user"][:3]
                    a_docs = [m["Content"] for m in originals][:3]
                    search_user.append(u_docs.index(target) + 1 if target in u_docs else 0)
                    search_all.append(a_docs.index(target) + 1 if target in a_docs else 0)

                    p_text = provider.prefetch(query, session_id="capture")
                    p_orig = [
                        json.loads(line)
                        for line in p_text.splitlines()
                        if line.startswith('{"Id":')
                    ]
                    pu_docs = [m["Content"] for m in p_orig if m["Role"] == "user"][:3]
                    pa_docs = [m["Content"] for m in p_orig][:3]
                    prefetch_user.append(
                        pu_docs.index(target) + 1 if target in pu_docs else 0
                    )
                    prefetch_all.append(
                        pa_docs.index(target) + 1 if target in pa_docs else 0
                    )
                return {
                    "search_user": search_user,
                    "search_all": search_all,
                    "prefetch_user": prefetch_user,
                    "prefetch_all": prefetch_all,
                }
            finally:
                provider.shutdown()
        finally:
            reset_hermes_home_override(tok)
    finally:
        temp.cleanup()


hermes_temp = tempfile.TemporaryDirectory(prefix="ellie-bench-h-", ignore_cleanup_errors=True)
hermes_home = Path(hermes_temp.name)
os.environ["HERMES_HOME"] = str(hermes_home)
(hermes_home / "config.yaml").write_text(
    "memory:\n  provider: builtin\nplugins:\n  isolation: in_process\n",
    encoding="utf-8",
)

from persistence_assembly import open_persistence, profile_scope
from persistence.conversation.sessions import NewSession
from persistence.conversation.messages import NewMessage
import hermes_cli

mem_python = root / (
    ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
)
out = subprocess.check_output(
    [mem_python, "-B", Path(__file__).with_name("mem0_local.py")],
    env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
    text=True,
)
results = {"Mem0 local": json.loads(out.splitlines()[-1]), "Hermes native": []}

try:
    with open_persistence(profile_scope(), eager=True) as db:
        for i, doc in enumerate(DOCUMENTS):
            sid = f"fixture-{i}"
            db.sessions.create(NewSession(session_id=sid, source="cli"))
            for role, text in (("user", doc), ("assistant", assistant_reply(doc))):
                db.messages.append(
                    sid, NewMessage.from_live({"role": role, "content": text})
                )
        for _, target, _, query in CASES:
            # Pass the raw query directly to Hermes's native FTS sanitizer + auto OR-relaxation.
            hits = db.search.search_messages(query, role_filter=["user"], limit=3)
            docs = [DOCUMENTS[int(hit.session_id.split("-")[-1])] for hit in hits]
            results["Hermes native"].append(docs.index(target) + 1 if target in docs else 0)
finally:
    hermes_temp.cleanup()

sem = eval_ellie(root / "dist/ellie", "Local semantic")
results["Ellie semantic (prefetch, user top-3)"] = sem["prefetch_user"]
results["Ellie semantic (prefetch, all-roles top-3)"] = sem["prefetch_all"]
results["Ellie semantic (ellie_search, user top-3)"] = sem["search_user"]
results["Ellie semantic (ellie_search, all-roles top-3)"] = sem["search_all"]

kw_dir = root / "dist-keyword/ellie"
if kw_dir.is_dir():
    kw = eval_ellie(kw_dir, "Keyword recall")
    results["Ellie keyword (prefetch, user top-3)"] = kw["prefetch_user"]
    results["Ellie keyword (ellie_search, user top-3)"] = kw["search_user"]

print(
    f"Hermes {hermes_cli.__version__} | followup={os.environ.get('ELLIE_FOLLOWUP', '0')} | reply_mode={reply_mode}"
)
for name, ranks in results.items():
    assert len(ranks) == len(CASES)
    print(
        f"{name:46s}",
        "top-1",
        f"{ranks.count(1):2d}/{len(ranks)}",
        "top-3",
        f"{sum(bool(r) for r in ranks):2d}/{len(ranks)}",
        "MRR@3",
        f"{sum(1 / r for r in ranks if r) / len(ranks):.3f}",
    )
    parts = []
    for group in sorted(set(c[0] for c in CASES)):
        group_ranks = [r for case, r in zip(CASES, ranks) if case[0] == group]
        parts.append(f"{group}={group_ranks.count(1)}/{sum(bool(r) for r in group_ranks)}")
    print("  ", "  ".join(parts))
print(json.dumps(results))

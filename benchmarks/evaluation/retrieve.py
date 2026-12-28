"""One adapter per fresh process. Only fixture IDs, versions and timings leave it."""

import json
import os
import platform
import shutil
import tempfile
import time
from contextlib import contextmanager
from importlib import metadata as importlib_metadata
from pathlib import Path

from .corpus import SIZES, history, questions

ROOT = Path(__file__).resolve().parents[2]


def _hermes_version():
    try:
        from hermes_cli.version_info import get_version_info

        base = (get_version_info().base_version or "").strip()
        if base and base not in ("0.0.0", "unknown"):
            return base
    except Exception:
        pass
    import hermes_cli

    return hermes_cli.__version__


_INITIAL_HERMES_VERSION = None


def _capture_hermes_version():
    global _INITIAL_HERMES_VERSION
    if _INITIAL_HERMES_VERSION is None:
        _INITIAL_HERMES_VERSION = _hermes_version()
    return _INITIAL_HERMES_VERSION


def _runtime_info(active_model_id=None):
    info = {"python": platform.python_version()}
    for pkg in ("numpy", "onnxruntime", "tokenizers"):
        try:
            info[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            pass
    if active_model_id:
        info["model_id"] = active_model_id
    return info


def sandbox(home, system):
    os.environ["HERMES_HOME"] = str(home)
    provider = "builtin"
    if system in ("semantic", "keyword"):
        provider = "ellie"
        package = "dist" if system == "semantic" else "dist-keyword"
        shutil.copytree(ROOT / package / "ellie", home / "plugins/ellie")
    (home / "config.yaml").write_text(
        f"memory:\n  provider: {provider}\nplugins:\n  isolation: in_process\n",
        encoding="utf8",
    )


@contextmanager
def adapter(system, home):
    if system == "mem0":
        from importlib.metadata import version

        from .local_mem0 import create_memory

        memory = create_memory()

        def add(i, text):
            memory.add(text, user_id="fixture", infer=False)

        def search(query):
            hits = memory.search(query, top_k=3, filters={"user_id": "fixture"})[
                "results"
            ]
            return [hit["memory"] for hit in hits]

        try:
            yield add, search, lambda: None, version("mem0ai"), _runtime_info()
        finally:
            memory.vector_store.client.close()
        return

    hermes_ver = _capture_hermes_version()

    if system == "hermes":
        from persistence.conversation.messages import NewMessage
        from persistence.conversation.sessions import NewSession
        from persistence_assembly import open_persistence, profile_scope

        with open_persistence(profile_scope(), eager=True) as db:
            documents = {}

            def add(i, text):
                sid = f"fixture-{i}"
                documents[sid] = text
                db.sessions.create(NewSession(session_id=sid, source="cli"))
                for role, content in (("user", text), ("assistant", "OK.")):
                    db.messages.append(
                        sid, NewMessage.from_live({"role": role, "content": content})
                    )

            def search(query):
                hits = db.search.search_messages(query, role_filter=["user"], limit=3)
                return [documents[hit.session_id] for hit in hits]

            yield add, search, lambda: None, hermes_ver, _runtime_info()
        return

    from plugins.memory import load_memory_provider

    provider = load_memory_provider("ellie")
    provider.initialize("query", hermes_home=str(home), platform="cli")
    mode = "Local semantic" if system == "semantic" else "Keyword recall"

    def add(i, text):
        provider.sync_turn(text, "OK.", session_id=f"fixture-{i}")

    def warm():
        for _ in range(64):
            if not provider.engine.call("index", max=64)["pending"]:
                return
        raise RuntimeError("Incomplete vector cache")

    def search(query):
        text = provider.prefetch(query, session_id="query")
        if ("Recall selection" in text or query == "pottery kiln") and mode not in text:
            raise RuntimeError(f"Missing {mode} response")
        rows = [json.loads(line) for line in text.splitlines() if line.startswith("{")]
        return [row["Content"] for row in rows if row.get("Role") == "user"][:3]

    try:
        diag = provider.engine.call("diagnostics")
        yield (
            add,
            search,
            warm,
            hermes_ver,
            _runtime_info(diag["model"]["activeModelId"]),
        )
    finally:
        provider.shutdown()


def run(system, seed):
    if system != "mem0":
        _capture_hermes_version()
    records = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        home = Path(directory)
        sandbox(home, system)
        with adapter(system, home) as (add, search, warm, version, runtime):
            indexed = 0
            for size in SIZES:
                turns = history(seed, size)
                ids = {text: key for key, text in turns}
                if len(ids) != size:
                    raise ValueError("Non-unique fixture text")
                start = time.perf_counter()
                for i in range(indexed, size):
                    add(i, turns[i][1])
                warm()
                ingest = time.perf_counter() - start
                indexed = size
                search("pottery kiln")
                rows = []
                for topic, kind, query in questions(seed):
                    start = time.perf_counter()
                    texts = search(query)
                    elapsed = (time.perf_counter() - start) * 1000
                    hits = [ids[text] for text in texts]
                    rows.append(
                        {
                            "topic": topic,
                            "kind": kind,
                            "hits": hits,
                            "ms": round(elapsed, 3),
                        }
                    )
                records.append(
                    {
                        "system": system,
                        "version": version,
                        "runtime": runtime,
                        "seed": seed,
                        "size": size,
                        "incremental_seconds": round(ingest, 3),
                        "rows": rows,
                    }
                )
    return records

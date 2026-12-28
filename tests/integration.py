"""Use real Hermes discovery and the packaged engine, with synthetic messages only."""

import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

# Never initialize Hermes against the developer's active profile.
TEMP = tempfile.TemporaryDirectory(prefix="ellie-test-", ignore_cleanup_errors=True)
HOME = Path(TEMP.name)
os.environ["HERMES_HOME"] = str(HOME)
package = Path(sys.argv.pop(1)).resolve()
target = HOME / "plugins" / "ellie"
shutil.copytree(package, target)
(HOME / "config.yaml").write_text(
    "memory:\n  provider: ellie\nplugins:\n  isolation: in_process\n"
)
from agent.memory_manager import MemoryManager
from plugins.memory import load_memory_provider, list_memory_provider_names

KEYWORD = not (target / "engine/Models/multilingual-e5-small/model.onnx").exists()


def note(quote, key="fruit", kind="preference"):
    return dict(quote=quote, key=key, kind=kind)


class EllieTests(unittest.TestCase):
    def setUp(self):
        self.home = HOME / self._testMethodName

    def provider(self, session="a", **kw):
        p = load_memory_provider("ellie")
        self.assertTrue(p.is_available())
        p.initialize(session, hermes_home=str(self.home), **kw)
        self.addCleanup(p.shutdown)
        return p

    def sql(self, statement):
        with sqlite3.connect(self.home / "plugin-data/ellie/ellie.sqlite3") as db:
            return db.execute(statement).fetchall()

    def admin(self, *args):
        result = subprocess.check_output(
            [
                sys.executable,
                "-X",
                "utf8",
                str(target / "manage.py"),
                "--home",
                str(self.home),
                *args,
            ],
            encoding="utf-8",
        )
        return json.loads(result)

    def capture(self, p, text, **kw):
        p.on_turn_start(1, text)
        result = json.loads(p.handle_tool_call("ellie_note", note(text, **kw)))
        self.assertTrue(result["queued"])
        p.sync_turn(text, "Understood.")

    def test_discovery_hermes_manager(self):
        self.assertIn("ellie", list_memory_provider_names())
        self.home = HOME
        manager = MemoryManager()
        self.addCleanup(manager.shutdown_all)
        manager.add_provider(load_memory_provider("ellie"))
        manager.initialize_all("intro", platform="tui", agent_context="primary")
        self.assertIn("ellie_note", manager.build_system_prompt())
        text = "I prefer pineapple on pizza."
        manager.on_turn_start(1, text)
        self.assertTrue(
            json.loads(manager.handle_tool_call("ellie_note", note(text)))["queued"]
        )
        manager.sync_all(text, "OK", session_id="intro")
        manager.queue_prefetch_all(text, session_id="intro")
        self.assertTrue(manager.flush_pending(timeout=20))
        manager.on_session_switch("second", reset=True)
        self.assertIn(text, manager.build_system_prompt())
        manager.on_turn_start(2, "Which pizza toppings do I like?")
        history = manager.prefetch_all(
            "Which pizza toppings do I like?", session_id="second"
        )
        self.assertIn("pineapple", history)
        self.assertIn("Ellie", manager.describe_recall())
        self.assertIn(
            "pineapple", manager.handle_tool_call("ellie_search", {"query": "pizza"})
        )

    def test_evidence_revision_restore_and_erasure(self):
        p = self.provider()
        self.capture(p, "I like mangoes.")
        self.capture(p, "I now prefer peaches.")
        p.shutdown()
        rows = self.admin("facts")
        self.assertEqual(len(rows), 2)
        current = next(r for r in rows if r["fact"]["state"] == "active")
        self.assertEqual(current["evidence"][0]["quote"], "I now prefer peaches.")
        old = str(current["fact"]["replaces"])
        p = self.provider("new")
        recalled = p.prefetch("mangoes")
        self.assertLess(recalled.index("peaches"), recalled.index("mangoes"))
        p.on_turn_start(3, "What did I like?")
        p.prefetch("mangoes")
        p.sync_turn("What did I like?", "You mentioned mangoes and peaches.")
        p.shutdown()
        self.admin("restore", old, "--confirm")
        p = self.provider("restart")
        self.assertIn("mangoes", p.system_prompt_block())
        self.admin("forget", old, "--confirm")
        p.sync_turn("Pending", "The old answer included peaches.")
        p.shutdown()
        self.assertEqual(self.admin("facts"), [])
        self.assertEqual(
            self.sql("SELECT content FROM messages"), [("What did I like?",)]
        )
        self.assertFalse(self.sql("SELECT 1 FROM memory_vectors WHERE kind='fact'"))
        self.admin("forget-all", "--confirm")
        self.assertFalse(self.sql("SELECT 1 FROM messages"))

    def test_no_excluded_or_unfinished_evidence(self):
        p = self.provider()
        for text in (
            "Don't save this canary",
            "Não guarde este canário",
            "don’t remember this",
            "my password is an example",
            "use this API key",
        ):
            p.sync_turn(text, "Synthetic reply")
        p.sync_turn("no final", "")
        p.sync_turn("bot text", "reply", turn_author={"is_bot": True})
        p.on_turn_start(1, "I like pears")
        self.assertIn(
            "error",
            json.loads(p.handle_tool_call("ellie_note", note("I like bananas"))),
        )
        p.handle_tool_call("ellie_note", note("I like pears"))
        p.on_turn_start(2, "Hello")
        p.sync_turn(
            "Hello", "Hello!", messages=[{"role": "tool", "content": "private"}]
        )
        self.assertEqual(
            self.sql("SELECT content FROM messages ORDER BY id"),
            [("Hello",), ("Hello!",)],
        )
        self.assertFalse(self.sql("SELECT * FROM facts"))

    def test_greeting_and_episode(self):
        p = self.provider()
        self.capture(p, "We named our imaginary boat Wombat.", kind="episode")
        self.assertFalse(self.sql("SELECT * FROM facts"))
        self.assertNotIn("Wombat", p.prefetch("oi"))
        p.on_session_switch("other")
        opening = p.system_prompt_block()
        self.assertIn("user: We named our imaginary boat Wombat.", opening)
        self.assertNotIn("Wombat", p.prefetch("olá"))
        p.on_pre_compress([])
        self.assertIn("Wombat", p.prefetch("oi"))

    def test_local_and_profile_isolation(self):
        p = self.provider()
        self.capture(p, "My favorite fruit is banana.")
        for kw in (
            dict(platform="telegram"),
            dict(agent_context="cron"),
            dict(agent_context="subagent"),
            dict(parent_session_id="hidden"),
            dict(gateway_session_key="group"),
        ):
            blocked = self.provider(**kw)
            self.assertEqual(blocked.system_prompt_block(), "")
            self.assertEqual(blocked.prefetch("banana"), "")
            blocked.sync_turn("nope", "nope")
            self.assertIn(
                "error", blocked.handle_tool_call("ellie_search", {"query": "banana"})
            )
        self.assertEqual(len(self.sql("SELECT id FROM messages")), 2)
        self.home = self.home / "other"
        self.assertNotIn("banana", self.provider().prefetch("banana"))

    def test_recall_after_restart(self):
        p = self.provider()
        p.sync_turn("Meu cachorro adora brincar com a bola amarela.", "Que legal!")
        p.queue_prefetch("x")
        p.shutdown()
        p = self.provider("another")
        text = p.prefetch(
            "cachorro" if KEYWORD else "What does my dog like to play with?"
        )
        self.assertIn("bola amarela", text)
        self.assertIn("Keyword recall" if KEYWORD else "Local semantic", text)
        self.assertEqual(
            len(self.sql("SELECT * FROM memory_vectors")), 0 if KEYWORD else 2
        )

    def test_forget_episode_and_dependent_reply(self):
        p = self.provider()
        self.capture(p, "We called that tiny island Marzipan.", kind="episode")
        p.on_session_switch("next")
        p.on_turn_start(2, "Tell me that joke again")
        p.prefetch("Marzipan")
        p.sync_turn("Tell me that joke again", "You called it Marzipan.")
        p.shutdown()
        user_id = next(
            m["id"] for m in self.admin("history", "Marzipan") if m["role"] == "user"
        )
        self.admin("forget-turn", str(user_id), "--confirm")
        self.assertFalse(self.admin("history", "Marzipan"))
        self.assertFalse(self.sql("SELECT * FROM episodes"))
        self.assertFalse(self.sql("SELECT * FROM memory_vectors"))

    def test_message_time_is_separate_from_event_time(self):
        p = self.provider()
        p.sync_turn("My picnic was yesterday.", "Sounds fun.")
        self.assertNotIn(
            "picnic was",
            p.prefetch("What did I say in chat yesterday about the picnic?"),
        )
        evidence = p.prefetch("When was my picnic yesterday?")
        self.assertIn("My picnic was yesterday.", evidence)
        self.assertIn('RelativeDateReferences":{"yesterday"', evidence)

    def enqueue(self, engine, user="I prefer a quiet room.", session="one"):
        return engine.call(
            "capture",
            user=user,
            session=session,
            assistant="You live in Oslo.",
            curate=True,
        )

    @staticmethod
    def proposal(message=1, quote="I prefer a quiet room.", key="room"):
        return dict(
            key=key,
            kind="preference",
            importance=0.90,
            confidence=0.98,
            ttlDays=0,
            sources=[dict(messageId=message, quote=quote)],
        )

    def test_no_automatic_egress_without_opt_in(self):
        p = self.provider()
        p.sync_turn("I prefer jasmine tea.", "Nice.")
        self.assertIsNone(p.curator)
        self.assertEqual(p.engine.call("status")["pending"], 0)

    def test_queue_filters_and_exact_evidence(self):
        e = self.provider().engine
        for text in [
            "Don't memorize my name",
            "Não registre meu telefone",
            "Off the record, I live in Lima",
            "Here is an access token",
            "do not store my name",
        ]:
            self.assertFalse(self.enqueue(e, text)["stored"])
        self.enqueue(e)
        batch = e.call("claim")
        wrong = [
            self.proposal(2, "You live in Oslo.", "city"),
            self.proposal(1, "I love jazz.", "music"),
            dict(self.proposal(), confidence=0.2),
            self.proposal(1, "I prefer a quiet room.", "quiet"),
        ]
        result = e.call(
            "apply",
            token=batch["token"],
            facts=wrong,
            episode=[{"messageId": 2, "quote": "You live in Oslo."}],
        )
        self.assertEqual(result, dict(accepted=1, rejected=3, moment=False))
        self.assertEqual(e.call("facts")[0]["fact"]["key"], "quiet")
        self.assertFalse(self.sql("SELECT * FROM episodes"))
        self.assertEqual(e.call("status")["pending"], 0)

    def test_two_managers_supersede_late_inference(self):
        e = self.provider().engine
        other = self.provider("second").engine
        self.enqueue(e)
        token = e.call("claim")["token"]
        self.assertTrue(other.call("claim")["busy"])
        other.call("activity", token="second", active=True)
        self.assertTrue(
            e.call("apply", token=token, facts=[self.proposal()], episode=[])["stale"]
        )
        self.assertTrue(e.call("claim")["busy"])
        other.call("activity", token="second", active=False)
        token = other.call("claim")["token"]
        e.call("forget-turn", id=1)
        self.assertTrue(
            other.call("apply", token=token, facts=[self.proposal()], episode=[])[
                "stale"
            ]
        )
        self.assertEqual(other.call("facts"), [])
        self.assertEqual(e.call("status")["pending"], 0)

    def test_expired_lease_and_deferred_window_survive_restart(self):
        p = self.provider()
        self.enqueue(p.engine)
        old = p.engine.call("claim")["token"]
        p.shutdown()
        self.sql("UPDATE queue SET expires=0")
        e = self.provider("new").engine
        new = e.call("claim")["token"]
        self.assertNotEqual(old, new)
        self.assertTrue(e.call("apply", token=old, facts=[], episode=[])["stale"])
        e.call("release", token=new, failed=True)
        self.assertEqual(e.call("status")["deferred"], 1)
        self.enqueue(e, "I adore mint tea.", session="fresh")
        other = e.call("claim")
        self.assertEqual(other["messages"][0]["excerpts"], ["I adore mint tea."])
        e.call("apply", token=other["token"], facts=[], episode=[])
        e.call("retry")
        resumed = e.call("claim")
        self.assertEqual(resumed["messages"][0]["id"], 1)
        self.assertEqual(
            e.call(
                "apply", token=resumed["token"], facts=[self.proposal()], episode=[]
            )["accepted"],
            1,
        )

    def test_real_worker_via_loopback(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from threading import Thread, Event
        import time

        entered, resume = Event(), Event()
        sent = []
        proposal = self.proposal()

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                sent.append(
                    (
                        self.headers.get("Authorization"),
                        json.loads(
                            self.rfile.read(int(self.headers["Content-Length"]))
                        ),
                    )
                )
                entered.set()
                resume.wait(5)
                body = json.dumps(dict(facts=[proposal], episode=[]))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        dict(choices=[dict(message=dict(content=body))])
                    ).encode()
                )

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        self.addCleanup(resume.set)
        directory = self.home / "plugin-data" / "ellie"
        directory.mkdir(parents=True)
        (directory / "curation.json").write_text(
            json.dumps(
                dict(
                    enabled=True,
                    provider="localhost",
                    model="test",
                    idle_seconds=1,
                    port=server.server_port,
                )
            )
        )
        p = self.provider()
        p.on_turn_start(1, "I prefer a quiet room.")
        p.sync_turn(
            "I prefer a quiet room.",
            "Fine.",
            messages=[dict(role="tool", content="tool canary")],
        )
        self.assertTrue(entered.wait(5))
        self.assertIsNone(sent[0][0])
        self.assertNotIn("tool canary", str(sent[0]))
        self.assertIn("Last eligible", p.prefetch("hi"))
        self.assertFalse(resume.is_set())
        resume.set()
        until = time.monotonic() + 5
        while p.engine.call("status")["pending"] and time.monotonic() < until:
            time.sleep(0.05)
        self.assertEqual(
            p.engine.call("facts")[0]["fact"]["text"], "I prefer a quiet room."
        )
        self.assertEqual(len(sent), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

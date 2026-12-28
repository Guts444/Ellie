"""Exercise the real SDK command, model routing, lifecycle and queue against a loopback model.

Run in its own process for each case. Nothing in the installed user profile is used.
"""

import argparse
import json
import os
import shutil
import sqlite3
import tempfile
import threading
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SAMPLE = "I prefer cobalt blue teapots."


class Model(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        self.server.get_calls.append(self.path)
        self.send_response(501)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.post_started.set()
        if self.server.delay_seconds > 0:
            time.sleep(self.server.delay_seconds)
        self.server.calls.append(
            (
                self.path,
                body.get("model"),
                self.headers.get("Authorization") == self.server.expected_auth,
                SAMPLE in str(body["messages"]),
                body.get("temperature"),
            )
        )
        data = {
            "facts": [
                {
                    "key": "teapot",
                    "kind": "preference",
                    "confidence": 0.98,
                    "importance": 0.9,
                    "ttlDays": 0,
                    "sources": [{"messageId": 1, "quote": SAMPLE}],
                }
            ],
            "episode": [],
        }
        encoded = json.dumps(
            {
                "id": "test",
                "object": "chat.completion",
                "created": 123,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(data)},
                        "finish_reason": "stop",
                    }
                ],
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        try:
            self.wfile.write(encoded)
        except OSError:
            pass


def _scrub_env(home: Path) -> None:
    for key in list(os.environ):
        if any(
            n in key
            for n in (
                "TOKEN",
                "API_KEY",
                "SECRET",
                "AUTH",
                "HERMES_",
                "OPENAI_",
                "OPENROUTER_",
                "OPENCODE_",
                "ANTHROPIC_",
            )
        ):
            os.environ.pop(key, None)
    os.environ["HERMES_HOME"] = str(home)
    os.environ["ELLIE_EMBEDDING_DIRECTORY"] = ""


def _base_config(url: str, isolation: str) -> dict:
    return dict(
        memory={"provider": "ellie"},
        plugins={"enabled": ["ellie"], "isolation": isolation},
        custom_providers=[
            dict(
                name="LabFixture",
                base_url=url + "/alternate/v1",
                model="fixture-other",
                api_key="fixture-alt",
                discover_models=False,
            )
        ],
        model={
            "provider": "custom",
            "default": "fixture",
            "base_url": url + "/v1",
            "api_key": "fixture-key",
        },
    )


def _invoke_cli(parser, name, choose, *, expect_code=0):
    response, code = parser.parse_args([name])._plugin_action(
        {},
        cli_interactive=True,
        cli_echo=lambda *_: None,
        cli_wait=lambda *_: False,
        cli_ask=lambda *_: "fixture",
        cli_confirm=lambda *_: True,
        cli_model=lambda *_: None,
        cli_choose=choose,
        cli_checklist=lambda *_: [],
    )
    assert code == expect_code, (code, response)
    return response


def exercise(home, server, isolation, alternate):
    _scrub_env(home)
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "ellie", home / "plugins" / "ellie"
    )
    url = f"http://127.0.0.1:{server.server_port}"
    server.calls = []
    server.get_calls = []
    server.delay_seconds = 0.0
    server.post_started = threading.Event()
    server.expected_auth = "Bearer fixture-alt" if alternate else "Bearer fixture-key"
    config = _base_config(url, isolation)
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    from hermes_cli.plugins import (
        discover_plugins,
        get_plugin_auxiliary_tasks,
        get_plugin_manager,
        invoke_hook,
    )
    from plugins.memory import load_memory_provider

    discover_plugins()
    parser = argparse.ArgumentParser()
    get_plugin_manager()._cli_commands["ellie"]["setup_fn"](parser)

    def choose(title, options, selected, *args):
        if title == "Recall":
            return 1
        if title.startswith("Which model"):
            return int(alternate)
        want = "labfixture" if "provider" in title else "fixture-other"
        return next(i for i, s in enumerate(options) if want in s.lower())

    _invoke_cli(parser, "setup", choose)
    cfg = home / "plugin-data/ellie/curation.json"
    raw = cfg.read_text(encoding="utf-8")
    assert "fixture-key" not in raw and "fixture-alt" not in raw and url not in raw
    saved = json.loads(raw)
    assert saved["provider"] == "hermes"
    assert saved["model"] == ("fixture-other" if alternate else "fixture")
    server.get_calls.clear()
    _invoke_cli(parser, "status", choose)
    assert not server.calls
    assert not server.get_calls, f"status probed custom endpoint: {server.get_calls}"
    saved["idle_seconds"] = 1
    cfg.write_text(json.dumps(saved), encoding="utf-8")
    discover_plugins(force=True)
    ellie_tasks = [
        t["key"] for t in get_plugin_auxiliary_tasks() if t["key"].startswith("ellie_")
    ]
    assert ellie_tasks == ["ellie_curator"], ellie_tasks
    assert not server.get_calls, f"activate probed custom endpoint: {server.get_calls}"
    provider = load_memory_provider("ellie")
    assert provider is not None
    try:
        provider.initialize("test", platform="cli", hermes_home=str(home))
        provider.on_turn_start(1, SAMPLE)
        provider.sync_turn(SAMPLE, "OK", session_id="test")
        invoke_hook("on_session_end", platform="cli", session_id="test", completed=True)
        with closing(sqlite3.connect(cfg.parent / "ellie.sqlite3")) as db:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                if db.execute("SELECT count(*) FROM facts").fetchone()[0]:
                    break
                time.sleep(0.15)
            path = ("/alternate" if alternate else "") + "/v1/chat/completions"
            assert server.calls == [(path, saved["model"], True, True, 0)], server.calls
            assert not server.get_calls, f"curation probed endpoint: {server.get_calls}"
            assert db.execute("SELECT text FROM facts").fetchall() == [(SAMPLE,)]
            assert db.execute("SELECT count(*) FROM queue").fetchone() == (0,)
    finally:
        provider.shutdown()
        get_plugin_manager().unload()
    print(
        f"PASS {isolation} {saved['source']} · confirmed model, endpoint, credential, temp=0, zero probes and fact"
    )


def exercise_lifecycle(home, server, isolation):
    """Verify reload task hygiene, provider/model/credential switches without retry burn, and late shutdown."""
    _scrub_env(home)
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "ellie", home / "plugins" / "ellie"
    )
    url = f"http://127.0.0.1:{server.server_port}"
    server.calls = []
    server.get_calls = []
    server.delay_seconds = 0.0
    server.post_started = threading.Event()
    server.expected_auth = "Bearer fixture-rotated"
    config = _base_config(url, isolation)
    config_path = home / "config.yaml"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    from hermes_cli.plugins import (
        discover_plugins,
        get_plugin_auxiliary_tasks,
        get_plugin_manager,
        invoke_hook,
    )
    from plugins.memory import load_memory_provider

    def run_setup_for(mode_idx):
        parser = argparse.ArgumentParser()
        get_plugin_manager()._cli_commands["ellie"]["setup_fn"](parser)

        def choose(title, options, selected, *args):
            if title == "Recall":
                return 1
            if title.startswith("Which model"):
                return mode_idx
            want = "labfixture" if "provider" in title else "fixture-other"
            return next(i for i, s in enumerate(options) if want in s.lower())

        _invoke_cli(parser, "setup", choose)

    # 1. Reload across route 1 -> route 2 -> off -> route 1 keeps a single ellie_curator task.
    discover_plugins(force=True)
    run_setup_for(0)
    discover_plugins(force=True)
    tasks_1 = [
        t for t in get_plugin_auxiliary_tasks() if t["key"].startswith("ellie_")
    ]
    assert [t["key"] for t in tasks_1] == ["ellie_curator"], tasks_1
    assert tasks_1[0]["defaults"]["model"] == "fixture"

    run_setup_for(1)
    discover_plugins(force=True)
    tasks_2 = [
        t for t in get_plugin_auxiliary_tasks() if t["key"].startswith("ellie_")
    ]
    assert [t["key"] for t in tasks_2] == ["ellie_curator"], tasks_2
    assert tasks_2[0]["defaults"]["model"] == "fixture-other"

    cfg_path = home / "plugin-data/ellie/curation.json"
    cfg_path.write_text(json.dumps({"enabled": False, "semantic": False}), encoding="utf-8")
    discover_plugins(force=True)
    tasks_off = [
        t for t in get_plugin_auxiliary_tasks() if t["key"].startswith("ellie_")
    ]
    assert [t["key"] for t in tasks_off] == ["ellie_curator"], tasks_off
    assert tasks_off[0]["defaults"]["provider"] == "auto"
    assert not tasks_off[0]["defaults"].get("base_url")

    # 2. Switch back to main route, rotate credential, pause via memory.provider & model switch with 0 attempts.
    run_setup_for(0)
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    saved["idle_seconds"] = 1
    cfg_path.write_text(json.dumps(saved), encoding="utf-8")
    discover_plugins(force=True)

    provider = load_memory_provider("ellie")
    assert provider is not None
    try:
        provider.initialize("life", platform="cli", hermes_home=str(home))
        provider.on_turn_start(1, SAMPLE)
        provider.sync_turn(SAMPLE, "OK", session_id="life")

        # Switch memory.provider away from ellie BEFORE idle window fires -> 0 calls, 0 attempts!
        config["memory"]["provider"] = "other"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        invoke_hook("on_session_end", platform="cli", session_id="life", completed=True)
        time.sleep(1.5)
        assert not server.calls
        with closing(sqlite3.connect(cfg_path.parent / "ellie.sqlite3")) as db:
            assert db.execute("SELECT attempts, retry, lease FROM queue").fetchall() == [
                (0, 0, None)
            ]

        # Restore memory.provider, but add auxiliary.ellie_curator override -> 0 calls, 0 attempts (without & with reload)!
        config["memory"]["provider"] = "ellie"
        config["auxiliary"] = {
            "ellie_curator": {
                "provider": "custom",
                "base_url": url + "/alternate/v1",
                "model": "fixture-other",
                "api_key": "fixture-alt",
            }
        }
        config_path.write_text(json.dumps(config), encoding="utf-8")
        parser = argparse.ArgumentParser()
        get_plugin_manager()._cli_commands["ellie"]["setup_fn"](parser)
        _invoke_cli(parser, "status", lambda *_: 0, expect_code=1)
        invoke_hook("on_session_end", platform="cli", session_id="life", completed=True)
        time.sleep(1.5)
        assert not server.calls, f"override redirected curation: {server.calls}"
        with closing(sqlite3.connect(cfg_path.parent / "ellie.sqlite3")) as db:
            assert db.execute("SELECT attempts, retry, lease FROM queue").fetchall() == [
                (0, 0, None)
            ]

        # Change override and force reload -> still 0 calls, 0 attempts!
        config["auxiliary"]["ellie_curator"]["model"] = "fixture-third"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        discover_plugins(force=True)
        invoke_hook("on_session_end", platform="cli", session_id="life", completed=True)
        time.sleep(1.5)
        assert not server.calls, f"reloaded override redirected curation: {server.calls}"
        with closing(sqlite3.connect(cfg_path.parent / "ellie.sqlite3")) as db:
            assert db.execute("SELECT attempts, retry, lease FROM queue").fetchall() == [
                (0, 0, None)
            ]
        config.pop("auxiliary")

        # Remove model.api_key on unnamed custom route -> 0 calls, 0 attempts!
        saved_key = config["model"].pop("api_key")
        config_path.write_text(json.dumps(config), encoding="utf-8")
        invoke_hook("on_session_end", platform="cli", session_id="life", completed=True)
        time.sleep(1.5)
        assert not server.calls, f"missing custom key still sent excerpt: {server.calls}"
        with closing(sqlite3.connect(cfg_path.parent / "ellie.sqlite3")) as db:
            assert db.execute("SELECT attempts, retry, lease FROM queue").fetchall() == [
                (0, 0, None)
            ]
        config["model"]["api_key"] = saved_key

        # Restore key, but switch model -> still 0 calls, 0 attempts!
        config["model"]["default"] = "fixture-changed"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        invoke_hook("on_session_end", platform="cli", session_id="life", completed=True)
        time.sleep(1.5)
        assert not server.calls
        with closing(sqlite3.connect(cfg_path.parent / "ellie.sqlite3")) as db:
            assert db.execute("SELECT attempts, retry, lease FROM queue").fetchall() == [
                (0, 0, None)
            ]

        # Late completion after memory.provider deselection (WITHOUT unload) -> result discarded, 0 attempts!
        config["model"]["default"] = "fixture"
        config["model"]["api_key"] = "fixture-rotated"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        server.delay_seconds = 1.5
        server.post_started.clear()
        invoke_hook("on_session_end", platform="cli", session_id="life", completed=True)
        assert server.post_started.wait(10), "slow curation call never started for late-deselect check"
        config["memory"]["provider"] = "other"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        time.sleep(2.5)
        assert len(server.calls) == 1 and server.calls[0][2] is True, server.calls
        with closing(sqlite3.connect(cfg_path.parent / "ellie.sqlite3")) as db:
            assert db.execute("SELECT count(*) FROM facts").fetchone() == (0,)
            assert db.execute("SELECT attempts, retry, lease FROM queue").fetchall() == [
                (0, 0, None)
            ]

        # Restore memory.provider and verify clean resumption commits the fact and drains queue!
        config["memory"]["provider"] = "ellie"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        server.delay_seconds = 0.0
        invoke_hook("on_session_end", platform="cli", session_id="life", completed=True)
        with closing(sqlite3.connect(cfg_path.parent / "ellie.sqlite3")) as db:
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                if db.execute("SELECT count(*) FROM facts").fetchone()[0]:
                    break
                time.sleep(0.15)
            assert db.execute("SELECT text FROM facts").fetchall() == [(SAMPLE,)]
            assert db.execute("SELECT count(*) FROM queue").fetchone() == (0,)

        # Enqueue a second turn and test unload mid-flight during slow completion!
        server.calls.clear()
        provider.on_turn_start(2, SAMPLE)
        provider.sync_turn(SAMPLE, "OK", session_id="life2")
        server.delay_seconds = 2.5
        server.post_started.clear()
        invoke_hook("on_session_end", platform="cli", session_id="life2", completed=True)
        assert server.post_started.wait(10), "slow curation call never started"
        t0 = time.monotonic()
        get_plugin_manager().unload()
        unload_elapsed = time.monotonic() - t0
        assert unload_elapsed < 5.0, f"unload blocked for {unload_elapsed:.2f}s"
        # Wait for late response to land and verify no extra fact was saved and queue has 0 attempts.
        time.sleep(3.0)
        assert len(server.calls) == 1 and server.calls[0][2] is True, server.calls
        with closing(sqlite3.connect(cfg_path.parent / "ellie.sqlite3")) as db:
            assert db.execute("SELECT count(*) FROM facts").fetchone() == (1,)
            assert db.execute("SELECT attempts, retry, lease FROM queue").fetchall() == [
                (0, 0, None)
            ]

        # Named custom key removal AND deliberately keyless custom server check.
        discover_plugins(force=True)
        run_setup_for(1)
        saved_named = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert saved_named.get("auth_expected") is True, saved_named
        saved_named["idle_seconds"] = 1
        cfg_path.write_text(json.dumps(saved_named), encoding="utf-8")
        discover_plugins(force=True)
        provider.shutdown()
        provider = load_memory_provider("ellie")
        provider.initialize("named-test", platform="cli", hermes_home=str(home))
        provider.on_turn_start(1, SAMPLE)
        provider.sync_turn(SAMPLE, "OK", session_id="named-test")
        server.calls.clear()
        server.delay_seconds = 0.0
        config["custom_providers"][0].pop("api_key")
        config_path.write_text(json.dumps(config), encoding="utf-8")
        invoke_hook("on_session_end", platform="cli", session_id="named-test", completed=True)
        time.sleep(1.5)
        assert not server.calls, f"missing named custom key still sent excerpt: {server.calls}"

        # Deliberately keyless custom endpoint at setup stays functional.
        config["model"].pop("api_key", None)
        config_path.write_text(json.dumps(config), encoding="utf-8")
        server.expected_auth = None
        run_setup_for(0)
        saved_keyless = json.loads(cfg_path.read_text(encoding="utf-8"))
        assert saved_keyless.get("auth_expected") is False, saved_keyless
        saved_keyless["idle_seconds"] = 1
        cfg_path.write_text(json.dumps(saved_keyless), encoding="utf-8")
        discover_plugins(force=True)
        provider.shutdown()
        provider = load_memory_provider("ellie")
        provider.initialize("keyless-test", platform="cli", hermes_home=str(home))
        provider.on_turn_start(1, SAMPLE)
        provider.sync_turn(SAMPLE, "OK", session_id="keyless-test")
        server.calls.clear()
        invoke_hook("on_session_end", platform="cli", session_id="keyless-test", completed=True)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and not server.calls:
            time.sleep(0.15)
        assert len(server.calls) == 1 and server.calls[0][0] == "/v1/chat/completions", server.calls
    finally:
        provider.shutdown()
        get_plugin_manager().unload()
    print(
        f"PASS {isolation} lifecycle · reload task hygiene, override/key/deselect pauses, keyless local and late unload"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("isolation", choices=["host", "in_process"])
    p.add_argument("--alternate", action="store_true")
    p.add_argument("--lifecycle", action="store_true")
    args = p.parse_args()
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp,
        ThreadingHTTPServer(("127.0.0.1", 0), Model) as server,
    ):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            if args.lifecycle:
                exercise_lifecycle(Path(temp), server, args.isolation)
            else:
                exercise(Path(temp), server, args.isolation, args.alternate)
        finally:
            server.shutdown()
            thread.join(2)

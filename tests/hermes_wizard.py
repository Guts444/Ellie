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
        self.server.reasoning_efforts.append(body.get("reasoning_effort"))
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
    os.environ["HERMES_DATA_DIR_SUFFIX"] = "_ellie_test_isolated"
    appdata = home.parent / "_isolated_appdata"
    appdata.mkdir(parents=True, exist_ok=True)
    os.environ["LOCALAPPDATA"] = str(appdata)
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
    server.reasoning_efforts = []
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
    server.reasoning_efforts = []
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


def exercise_opencode_go(root, isolation):
    """Verify real Hermes Services.secrets direct OpenCode Go flow in in_process and host isolation.

    Runs Ellie in a routed profile (`home != launch_home`) while planting a decoy key
    in launch `os.environ` so Hermes's `Services.secrets` resolves exclusively from the
    target profile's live `.env` scope and never leaks the launch environment.
    """
    import sys
    from unittest.mock import patch

    launch_home = root / "launch"
    home = root / "profile"
    launch_home.mkdir()
    home.mkdir()
    _scrub_env(launch_home)
    os.environ["OPENCODE_GO_API_KEY"] = "launch-decoy-must-never-leak"
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "ellie", home / "plugins" / "ellie"
    )
    config = dict(
        memory={"provider": "ellie"},
        plugins={"enabled": ["ellie"], "isolation": isolation},
    )
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
    env_file = home / ".env"
    env_file.write_text('OPENCODE_GO_API_KEY="fake-opencode-v1"\n', encoding="utf-8")

    from hermes_cli.plugins import discover_plugins, get_plugin_manager, invoke_hook
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from plugins.memory import load_memory_provider

    tok = set_hermes_home_override(home)
    try:
        def fresh_parser():
            p_cli = argparse.ArgumentParser()
            get_plugin_manager()._cli_commands["ellie"]["setup_fn"](p_cli)
            return p_cli

        discover_plugins(force=True)
        parser = fresh_parser()

        def choose_go(title, options, selected, *args):
            if title == "Recall":
                return 1  # Keyword only
            return next(i for i, s in enumerate(options) if "opencode go" in s.lower())

        response, code = parser.parse_args(["setup"])._plugin_action(
            {},
            cli_interactive=True,
            cli_echo=lambda *_: None,
            cli_wait=lambda *_: False,
            cli_ask=lambda *_: "deepseek-v4.1-flash",
            cli_confirm=lambda *_: True,
            cli_model=lambda *_: None,
            cli_choose=choose_go,
            cli_checklist=lambda *_: [],
        )
        assert code == 0, (code, response)
        cfg_path = home / "plugin-data/ellie/curation.json"
        raw = cfg_path.read_text(encoding="utf-8")
        assert "fake-opencode-v1" not in raw and "launch-decoy" not in raw
        saved = json.loads(raw)
        assert saved["provider"] == "opencode-go" and saved["enabled"] is True

        st = _invoke_cli(parser, "status", choose_go)
        assert "opencode-go / deepseek-v4.1-flash" in st, st

        if isolation == "host":
            # Keep idle_seconds large while key is present so no real HTTPS call leaves the host child.
            saved["idle_seconds"] = 60
            cfg_path.write_text(json.dumps(saved), encoding="utf-8")
            discover_plugins(force=True)
            provider = load_memory_provider("ellie")
            assert provider is not None
            try:
                provider.initialize("host-go", platform="cli", hermes_home=str(home))
                provider.on_turn_start(1, SAMPLE)
                with closing(sqlite3.connect(cfg_path.parent / "ellie.sqlite3")) as db:
                    assert db.execute(
                        "SELECT count(*) FROM active_turns"
                    ).fetchone() == (1,)
                provider.sync_turn(SAMPLE, "OK", session_id="host-go")
                with closing(sqlite3.connect(cfg_path.parent / "ellie.sqlite3")) as db:
                    assert db.execute(
                        "SELECT count(*) FROM active_turns"
                    ).fetchone() == (0,)
                    assert db.execute("SELECT route, attempts FROM queue").fetchall() == [
                        ("opencode-go", 0)
                    ]
                st_q = _invoke_cli(fresh_parser(), "status", choose_go)
                assert "1 pending, 0 paused" in st_q, st_q

                # Remove key in profile .env and lower idle_seconds -> host subprocess pauses safely
                # via live Services.secrets with 0 attempts and 0 outbound calls (ignoring launch decoy!).
                env_file.write_text("", encoding="utf-8")
                saved["idle_seconds"] = 1
                cfg_path.write_text(json.dumps(saved), encoding="utf-8")
                discover_plugins(force=True)
                _invoke_cli(fresh_parser(), "status", choose_go, expect_code=1)
                invoke_hook(
                    "on_session_end", platform="cli", session_id="host-go", completed=True
                )
                time.sleep(1.6)
                with closing(sqlite3.connect(cfg_path.parent / "ellie.sqlite3")) as db:
                    assert db.execute(
                        "SELECT attempts, retry, lease FROM queue"
                    ).fetchall() == [(0, 0, None)]
            finally:
                provider.shutdown()
                get_plugin_manager().unload()
            print(
                "PASS host opencode-go · SDK-only setup/status, queueing, activity markers, missing-key pause"
            )
            return

        # in_process: full live Hermes Services.secrets queueing, consumption, rotation, removal & restoration.
        saved["idle_seconds"] = 1
        cfg_path.write_text(json.dumps(saved), encoding="utf-8")
        discover_plugins(force=True)
        provider = load_memory_provider("ellie")
        assert provider is not None
        curator_mod = sys.modules[type(provider).__module__ + ".curator"]
        seen_auths = []

        class FakeHTTPS:
            def __init__(self, host, timeout=45):
                self.host = host
                self.sock = None

            def request(self, method, path, body=None, headers=None):
                seen_auths.append((headers or {}).get("Authorization"))
                payload = json.loads(body.decode("utf-8"))
                batch = json.loads(payload["messages"][1]["content"])
                user_msg = next(m for m in batch["messages"] if m["role"] == "user")
                self._resp = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps(
                                        {
                                            "facts": [
                                                {
                                                    "key": f"topic_{user_msg['id']}",
                                                    "kind": "preference",
                                                    "confidence": 0.98,
                                                    "importance": 0.9,
                                                    "ttlDays": 0,
                                                    "sources": [
                                                        {
                                                            "messageId": user_msg["id"],
                                                            "quote": user_msg["excerpts"][0],
                                                        }
                                                    ],
                                                }
                                            ],
                                            "episode": [],
                                        }
                                    )
                                },
                                "finish_reason": "stop",
                            }
                        ]
                    }
                ).encode("utf-8")

            def getresponse(self):
                data = self._resp

                class Resp:
                    status = 200

                    def __init__(self):
                        self._pos = 0

                    def read(self, n=-1):
                        if self._pos >= len(data):
                            return b""
                        chunk = (
                            data[self._pos :]
                            if n < 0
                            else data[self._pos : self._pos + n]
                        )
                        self._pos += len(chunk)
                        return chunk

                return Resp()

            def close(self):
                pass

        def wait_facts(expected):
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                with closing(sqlite3.connect(cfg_path.parent / "ellie.sqlite3")) as db:
                    if (
                        db.execute("SELECT count(*) FROM facts").fetchone()[0] == expected
                        and db.execute("SELECT count(*) FROM queue").fetchone()[0] == 0
                    ):
                        return True
                time.sleep(0.1)
            return False

        from agent.runtime_scope import bind_profile_scope

        with patch.object(curator_mod.http.client, "HTTPSConnection", FakeHTTPS):
            try:
                provider.initialize("inproc-go", platform="cli", hermes_home=str(home))
                assert provider.curator is not None
                assert provider.curator.thread is None
                assert not provider.curator.stop.is_set()

                # 1. Simulate real turn invocation inside bound profile scope (so Turn 1's
                #    snapshot contextvar would freeze secrets if HostCurator inherited it!).
                provider.on_turn_start(1, SAMPLE)
                provider.sync_turn(SAMPLE, "OK", session_id="inproc-go")
                with bind_profile_scope(home, hydrate_secrets=False, defer_terminal=True):
                    invoke_hook(
                        "on_session_end",
                        platform="cli",
                        session_id="inproc-go",
                        completed=True,
                    )
                assert wait_facts(1), seen_auths
                assert seen_auths == ["Bearer fake-opencode-v1"], seen_auths

                # 2. Rotate key in profile .env -> worker thread (with no stale turn context)
                #    reads live Services.secrets and sends rotated v2 key!
                env_file.write_text(
                    'OPENCODE_GO_API_KEY="fake-opencode-v2"\n', encoding="utf-8"
                )
                provider.on_turn_start(2, "I prefer roasted oolong tea.")
                provider.sync_turn(
                    "I prefer roasted oolong tea.", "OK", session_id="inproc-go"
                )
                invoke_hook(
                    "on_session_end",
                    platform="cli",
                    session_id="inproc-go",
                    completed=True,
                )
                assert wait_facts(2), seen_auths
                assert seen_auths == [
                    "Bearer fake-opencode-v1",
                    "Bearer fake-opencode-v2",
                ], seen_auths

                # 3. Remove key in profile .env -> pauses without burning retries (ignoring launch decoy!).
                env_file.write_text("", encoding="utf-8")
                _invoke_cli(fresh_parser(), "status", choose_go, expect_code=1)
                provider.on_turn_start(3, "I prefer cedar bookmarks.")
                provider.sync_turn(
                    "I prefer cedar bookmarks.", "OK", session_id="inproc-go"
                )
                invoke_hook(
                    "on_session_end",
                    platform="cli",
                    session_id="inproc-go",
                    completed=True,
                )
                time.sleep(1.6)
                assert len(seen_auths) == 2, seen_auths
                with closing(sqlite3.connect(cfg_path.parent / "ellie.sqlite3")) as db:
                    assert db.execute(
                        "SELECT attempts, retry, lease FROM queue"
                    ).fetchall() == [(0, 0, None)]

                # 4. Restore key in profile .env -> resumes cleanly and drains queue with v3 key.
                env_file.write_text(
                    'ELLIE_OPENCODE_GO_API_KEY="fake-opencode-v3"\n', encoding="utf-8"
                )
                invoke_hook(
                    "on_session_end",
                    platform="cli",
                    session_id="inproc-go",
                    completed=True,
                )
                assert wait_facts(3), seen_auths
                assert seen_auths == [
                    "Bearer fake-opencode-v1",
                    "Bearer fake-opencode-v2",
                    "Bearer fake-opencode-v3",
                ], seen_auths
            finally:
                provider.shutdown()
                get_plugin_manager().unload()
        print(
            "PASS in_process opencode-go · SDK-only queueing, consumption, live rotation, pause and restoration"
        )
    finally:
        reset_hermes_home_override(tok)


def exercise_desktop(home, server, isolation):
    """Exercise genuine Hermes 1.1.2 Desktop gateway metadata + independent reasoning in in_process or host isolation."""
    _scrub_env(home)
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "ellie", home / "plugins" / "ellie"
    )
    url = f"http://127.0.0.1:{server.server_port}"
    server.calls = []
    server.get_calls = []
    server.reasoning_efforts = []
    server.delay_seconds = 0.0
    server.post_started = threading.Event()
    server.expected_auth = "Bearer fixture-key"
    config = _base_config(url, isolation)
    config["agent"] = {"reasoning_effort": "max"}
    config["auxiliary"] = {"ellie_curator": {"reasoning_effort": "low"}}
    (home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")

    from gateway.config import Platform
    from gateway.owner_identity import host_owner_subject
    from gateway.session import SessionSource, build_session_key
    from hermes_cli.plugins import (
        discover_plugins,
        get_plugin_auxiliary_tasks,
        get_plugin_manager,
        invoke_hook,
    )
    from plugins.memory import load_memory_provider

    discover_plugins(force=True)
    parser = argparse.ArgumentParser()
    get_plugin_manager()._cli_commands["ellie"]["setup_fn"](parser)

    def choose(title, options, selected, *args):
        if title == "Recall":
            return 1
        return 0

    _invoke_cli(parser, "setup", choose)
    cfg = home / "plugin-data/ellie/curation.json"
    saved = json.loads(cfg.read_text(encoding="utf-8"))
    saved["idle_seconds"] = 1
    cfg.write_text(json.dumps(saved), encoding="utf-8")
    _invoke_cli(parser, "status", choose)

    discover_plugins(force=True)
    ellie_tasks = [
        t["key"] for t in get_plugin_auxiliary_tasks() if t["key"].startswith("ellie_")
    ]
    assert ellie_tasks == ["ellie_curator"], ellie_tasks

    owner = host_owner_subject()
    sid1 = "local-desktop-iso-1"
    src1 = SessionSource(
        platform=Platform.LOCAL,
        chat_id=sid1,
        user_id=owner,
        chat_type="dm",
        profile="ellie",
    )
    gw_key1 = build_session_key(src1, profile="ellie")

    provider = load_memory_provider("ellie")
    assert provider is not None
    try:
        provider.initialize(
            sid1,
            platform="desktop",
            hermes_home=str(home),
            agent_context="primary",
            agent_identity="ellie",
            gateway_session_key=gw_key1,
            chat_id=sid1,
            chat_type="dm",
            user_id=owner,
        )
        assert provider.engine is not None, "Desktop session left engine inactive"
        assert (cfg.parent / "ellie.sqlite3").is_file(), "ellie.sqlite3 not created"
        provider.on_turn_start(1, SAMPLE)
        provider.sync_turn(SAMPLE, "OK", session_id=sid1)
        invoke_hook(
            "on_session_end", platform="desktop", session_id=sid1, completed=True
        )
        with closing(sqlite3.connect(cfg.parent / "ellie.sqlite3")) as db:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                if db.execute("SELECT count(*) FROM facts").fetchone()[0]:
                    break
                time.sleep(0.15)
            assert server.calls == [
                ("/v1/chat/completions", "fixture", True, True, 0)
            ], server.calls
            assert server.reasoning_efforts == ["low"], server.reasoning_efforts
            assert db.execute("SELECT text FROM facts").fetchall() == [(SAMPLE,)]
            assert db.execute("SELECT count(*) FROM queue").fetchone() == (0,)

        # Verify cross-session opening brief & prefetch on a second Desktop session.
        sid2 = "local-desktop-iso-2"
        src2 = SessionSource(
            platform=Platform.LOCAL,
            chat_id=sid2,
            user_id=owner,
            chat_type="dm",
            profile="ellie",
        )
        gw_key2 = build_session_key(src2, profile="ellie")
        provider.initialize(
            sid2,
            platform="desktop",
            hermes_home=str(home),
            agent_context="primary",
            agent_identity="ellie",
            gateway_session_key=gw_key2,
            chat_id=sid2,
            chat_type="dm",
            user_id=owner,
        )
        assert SAMPLE in provider.system_prompt_block()
        assert SAMPLE in provider.prefetch("cobalt blue teapots", session_id=sid2)
    finally:
        provider.shutdown()
        get_plugin_manager().unload()
    print(
        f"PASS {isolation} desktop · gateway_session_key active, DB+fact persisted, reasoning_effort=low (!=max), cross-session recall"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("isolation", choices=["host", "in_process"])
    p.add_argument("--alternate", action="store_true")
    p.add_argument("--lifecycle", action="store_true")
    p.add_argument("--opencode-go", action="store_true")
    p.add_argument("--desktop", action="store_true")
    args = p.parse_args()
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp,
        ThreadingHTTPServer(("127.0.0.1", 0), Model) as server,
    ):
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            if args.opencode_go:
                exercise_opencode_go(Path(temp), args.isolation)
            elif args.lifecycle:
                exercise_lifecycle(Path(temp), server, args.isolation)
            elif args.desktop:
                exercise_desktop(Path(temp), server, args.isolation)
            else:
                exercise(Path(temp), server, args.isolation, args.alternate)
        finally:
            server.shutdown()
            thread.join(2)

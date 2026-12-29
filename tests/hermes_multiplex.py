"""Exercise Ellie background curation on a shared multiplexed Hermes gateway.

Tests distinct launch and served secondary profiles under `set_multiplex_active(True)`
across both `in_process` and `host` plugin isolation with loopback HTTP servers only
(never touches personal profiles and never makes external/paid API calls):

- default (`--single`): secondary profile runs Ellie while launch profile does not
  (with a launch decoy key and decoy server), verifying capture, low curator reasoning
  vs max chat reasoning, fact + source persistence, queue drain, cross-session recall,
  and idle release of the captured turn context AFTER the originating turn scope exits.
- `--dual-profiles`: BOTH launch and secondary profiles register `ellie_curator` with
  distinct models, endpoints, credentials, and reasoning efforts, proving zero
  cross-profile traffic, zero wrong-profile credential use, and separate SQLite DBs.
- `--cred-lifecycle`: credential rotation, removal (pauses with 0 calls & 0 retries),
  and restoration across turns on a secondary multiplexed profile.
"""

from __future__ import annotations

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

REPO_ROOT = Path(__file__).resolve().parents[1]
ELLIE_SRC = REPO_ROOT / "ellie"

SAMPLE_SECONDARY = "I prefer cobalt blue ceramic teapots."
SAMPLE_SECONDARY_2 = "I prefer roasted oolong tea in winter."
SAMPLE_SECONDARY_3 = "I prefer cedar bookmarks for paperbacks."
SAMPLE_SECONDARY_4 = "I prefer linen notebooks with dot grids."
SAMPLE_LAUNCH = "I collect antique brass compasses."


class _RecorderHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        self.server.get_calls.append(self.path)
        self.send_response(501)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.server.calls.append(
            {
                "path": self.path,
                "model": body.get("model"),
                "auth": self.headers.get("Authorization"),
                "reasoning_effort": body.get("reasoning_effort"),
                "temperature": body.get("temperature"),
                "body": body,
            }
        )
        batch = json.loads(body["messages"][-1]["content"])
        user_msgs = [m for m in batch["messages"] if m.get("role") == "user"]
        facts = []
        for idx, msg in enumerate(user_msgs):
            excerpts = msg.get("excerpts") or []
            if excerpts:
                facts.append(
                    {
                        "key": f"pref_{msg['id']}_{idx}",
                        "kind": "preference",
                        "confidence": 0.98,
                        "importance": 0.9,
                        "ttlDays": 0,
                        "sources": [{"messageId": msg["id"], "quote": excerpts[0]}],
                    }
                )
        encoded = json.dumps(
            {
                "id": "chatcmpl-mux-fixture",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body.get("model", "fixture"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {"facts": facts, "episode": []}, ensure_ascii=False
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
            }
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        try:
            self.wfile.write(encoded)
        except OSError:
            pass


def _start_server() -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _RecorderHandler)
    srv.calls = []
    srv.get_calls = []
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, th, f"http://127.0.0.1:{srv.server_port}"


def _scrub_launch_env(launch_home: Path, appdata: Path) -> None:
    for key in list(os.environ):
        if any(
            m in key
            for m in (
                "TOKEN",
                "API_KEY",
                "SECRET",
                "AUTH",
                "HERMES_",
                "OPENAI_",
                "OPENROUTER_",
                "OPENCODE_",
                "ANTHROPIC_",
                "DEEPSEEK_",
                "GLM_",
                "ZAI_",
                "Z_AI_",
            )
        ):
            os.environ.pop(key, None)
    os.environ["HERMES_HOME"] = str(launch_home)
    os.environ["HERMES_DATA_DIR_SUFFIX"] = "_ellie_mux_test"
    os.environ["LOCALAPPDATA"] = str(appdata)
    os.environ["ELLIE_EMBEDDING_DIRECTORY"] = ""
    os.environ["HERMES_DISABLE_LAZY_INSTALLS"] = "1"


def _install_ellie(home: Path) -> None:
    dest = home / "plugins" / "ellie"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(
        ELLIE_SRC, dest, ignore=shutil.ignore_patterns("__pycache__", "models")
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


def _setup_ellie_main(home: Path, *, idle_seconds: int = 1) -> Path:
    from hermes_cli.plugins import discover_plugins, get_plugin_manager

    discover_plugins(force=True)
    parser = argparse.ArgumentParser()
    get_plugin_manager()._cli_commands["ellie"]["setup_fn"](parser)

    def choose(title, options, selected, *args):
        return 1 if title == "Recall" else 0

    _invoke_cli(parser, "setup", choose)
    cfg_path = home / "plugin-data" / "ellie" / "curation.json"
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    saved["idle_seconds"] = idle_seconds
    cfg_path.write_text(json.dumps(saved), encoding="utf-8")
    _invoke_cli(parser, "status", choose)
    discover_plugins(force=True)
    return cfg_path


def _desktop_turn(home: Path, profile_name: str, session_id: str, user_text: str):
    from gateway.config import Platform
    from gateway.owner_identity import host_owner_subject
    from gateway.session import SessionSource, build_session_key
    from hermes_cli.plugins import invoke_hook
    from plugins.memory import load_memory_provider

    owner = host_owner_subject()
    src = SessionSource(
        platform=Platform.LOCAL,
        chat_id=session_id,
        user_id=owner,
        chat_type="dm",
        profile=None if profile_name == "default" else profile_name,
    )
    gw_key = build_session_key(
        src, profile=None if profile_name == "default" else profile_name
    )
    provider = load_memory_provider("ellie")
    assert provider is not None
    try:
        provider.initialize(
            session_id,
            platform="desktop",
            hermes_home=str(home),
            agent_context="primary",
            agent_identity=profile_name,
            gateway_session_key=gw_key,
            chat_id=session_id,
            chat_type="dm",
            user_id=owner,
        )
        assert provider.engine is not None, f"Ellie engine inactive for {profile_name}"
        provider.on_turn_start(1, user_text)
        provider.sync_turn(user_text, "Noted.", session_id=session_id)
        invoke_hook(
            "on_session_end",
            platform="desktop",
            session_id=session_id,
            completed=True,
        )
    finally:
        provider.shutdown()


def _verify_cross_session_recall(
    home: Path, profile_name: str, session_id: str, expected_text: str, query: str
) -> None:
    from gateway.config import Platform
    from gateway.owner_identity import host_owner_subject
    from gateway.session import SessionSource, build_session_key
    from plugins.memory import load_memory_provider

    owner = host_owner_subject()
    src = SessionSource(
        platform=Platform.LOCAL,
        chat_id=session_id,
        user_id=owner,
        chat_type="dm",
        profile=None if profile_name == "default" else profile_name,
    )
    gw_key = build_session_key(
        src, profile=None if profile_name == "default" else profile_name
    )
    provider = load_memory_provider("ellie")
    assert provider is not None
    try:
        provider.initialize(
            session_id,
            platform="desktop",
            hermes_home=str(home),
            agent_context="primary",
            agent_identity=profile_name,
            gateway_session_key=gw_key,
            chat_id=session_id,
            chat_type="dm",
            user_id=owner,
        )
        brief = provider.system_prompt_block()
        recalled = provider.prefetch(query, session_id=session_id)
        assert expected_text in brief, f"Missing {expected_text!r} in opening brief: {brief!r}"
        assert expected_text in recalled, f"Missing {expected_text!r} in prefetch: {recalled!r}"
    finally:
        provider.shutdown()


def _wait_facts_and_drained(db_path: Path, expected_facts: int, timeout: float = 20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if db_path.is_file():
            with closing(sqlite3.connect(db_path)) as db:
                facts = db.execute(
                    "SELECT id, text FROM facts WHERE state='active' ORDER BY id"
                ).fetchall()
                pending = db.execute("SELECT count(*) FROM queue").fetchone()[0]
                if len(facts) >= expected_facts and pending == 0:
                    sources = db.execute(
                        "SELECT fact, message, quote FROM sources ORDER BY fact"
                    ).fetchall()
                    return facts, sources
        time.sleep(0.15)
    raise AssertionError(f"Timed out waiting for {expected_facts} curated facts in {db_path}")


def exercise_single_secondary(root: Path, isolation: str) -> None:
    """Secondary profile runs Ellie while launch profile has no Ellie and plants decoy creds."""
    launch = root / "launch"
    secondary = launch / "profiles" / "ellie"
    appdata = root / "appdata"
    secondary.mkdir(parents=True)
    appdata.mkdir(parents=True)
    _scrub_launch_env(launch, appdata)
    _install_ellie(secondary)

    sec_srv, sec_th, sec_url = _start_server()
    decoy_srv, decoy_th, decoy_url = _start_server()
    try:
        (launch / "config.yaml").write_text(
            json.dumps(
                {
                    "memory": {"provider": "builtin"},
                    "plugins": {"enabled": [], "load_timeout_seconds": 90},
                    "model": {
                        "provider": "custom",
                        "default": "launch-decoy-model",
                        "base_url": decoy_url + "/decoy/v1",
                        "api_key": "launch-decoy-secret",
                    },
                }
            ),
            encoding="utf-8",
        )
        (launch / ".env").write_text(
            "OPENAI_API_KEY=launch-decoy-env\nOPENCODE_GO_API_KEY=launch-decoy-go\n",
            encoding="utf-8",
        )
        (secondary / "config.yaml").write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "plugins": {
                        "enabled": ["ellie"],
                        "isolation": isolation,
                        "load_timeout_seconds": 90,
                    },
                    "agent": {"reasoning_effort": "max"},
                    "auxiliary": {"ellie_curator": {"reasoning_effort": "low"}},
                    "model": {
                        "provider": "custom",
                        "default": "ellie-curator-model",
                        "base_url": sec_url + "/ellie/v1",
                        "api_key": "secondary-secret",
                    },
                }
            ),
            encoding="utf-8",
        )

        from agent.runtime_scope import bind_profile_scope
        from agent.secret_scope import set_multiplex_active
        from hermes_cli.plugins import get_plugin_manager

        set_multiplex_active(True)
        try:
            with bind_profile_scope(secondary, hydrate_secrets=False, defer_terminal=True):
                _setup_ellie_main(secondary, idle_seconds=1)
                _desktop_turn(secondary, "ellie", "local-mux-s1", SAMPLE_SECONDARY)

            # Originating turn scope has EXITED; background curation must still succeed!
            db_path = secondary / "plugin-data" / "ellie" / "ellie.sqlite3"
            facts, sources = _wait_facts_and_drained(db_path, 1)
            assert [f[1] for f in facts] == [SAMPLE_SECONDARY], facts
            assert len(sources) == 1 and sources[0][2] == SAMPLE_SECONDARY, sources
            assert not decoy_srv.calls, f"Launch decoy received traffic: {decoy_srv.calls}"
            assert len(sec_srv.calls) == 1, sec_srv.calls
            call = sec_srv.calls[0]
            assert call["path"] == "/ellie/v1/chat/completions", call
            assert call["model"] == "ellie-curator-model", call
            assert call["auth"] == "Bearer secondary-secret", call
            assert call["reasoning_effort"] == "low", call
            assert call["temperature"] == 0, call

            # In in_process mode, verify the captured turn context was released once idle.
            if isolation == "in_process":
                import sys

                wiz_mods = [
                    m
                    for n, m in sys.modules.items()
                    if n.endswith(".wizard") and hasattr(m, "HostCurator")
                ]
                assert wiz_mods
                # Wait briefly for the post-apply empty claim to trigger on_idle.
                time.sleep(1.4)
                for fn_holder in get_plugin_manager()._hooks.get("on_session_end", []):
                    cb = getattr(fn_holder, "callback", fn_holder)
                    for cell in getattr(cb, "__closure__", None) or ():
                        val = cell.cell_contents
                        if isinstance(val, dict):
                            for hc in val.values():
                                if hasattr(hc, "_call_context"):
                                    assert hc._call_context is None, "Turn context leaked after idle"

            with bind_profile_scope(secondary, hydrate_secrets=False, defer_terminal=True):
                _verify_cross_session_recall(
                    secondary, "ellie", "local-mux-s2", SAMPLE_SECONDARY, "cobalt blue teapots"
                )
        finally:
            with bind_profile_scope(secondary, hydrate_secrets=False, defer_terminal=True):
                get_plugin_manager().unload()
    finally:
        sec_srv.shutdown()
        decoy_srv.shutdown()
        sec_th.join(2)
        decoy_th.join(2)
    print(
        f"PASS {isolation} mux-single · secondary profile owned task post-turn, low!=max, zero launch decoy traffic"
    )


def exercise_dual_profiles(root: Path, isolation: str) -> None:
    """BOTH launch and secondary profiles register ellie_curator with distinct routes & credentials."""
    launch = root / "launch"
    secondary = launch / "profiles" / "ellie"
    appdata = root / "appdata"
    secondary.mkdir(parents=True)
    appdata.mkdir(parents=True)
    _scrub_launch_env(launch, appdata)
    _install_ellie(launch)
    _install_ellie(secondary)

    launch_srv, launch_th, launch_url = _start_server()
    sec_srv, sec_th, sec_url = _start_server()
    try:
        (launch / "config.yaml").write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "plugins": {
                        "enabled": ["ellie"],
                        "isolation": isolation,
                        "load_timeout_seconds": 90,
                    },
                    "agent": {"reasoning_effort": "max"},
                    "auxiliary": {"ellie_curator": {"reasoning_effort": "high"}},
                    "model": {
                        "provider": "custom",
                        "default": "launch-only-model",
                        "base_url": launch_url + "/launch/v1",
                        "api_key": "launch-only-secret",
                    },
                }
            ),
            encoding="utf-8",
        )
        (secondary / "config.yaml").write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "plugins": {
                        "enabled": ["ellie"],
                        "isolation": isolation,
                        "load_timeout_seconds": 90,
                    },
                    "agent": {"reasoning_effort": "max"},
                    "auxiliary": {"ellie_curator": {"reasoning_effort": "low"}},
                    "model": {
                        "provider": "custom",
                        "default": "ellie-only-model",
                        "base_url": sec_url + "/ellie/v1",
                        "api_key": "ellie-only-secret",
                    },
                }
            ),
            encoding="utf-8",
        )

        from agent.runtime_scope import bind_profile_scope
        from agent.secret_scope import set_multiplex_active
        from hermes_cli.plugins import get_plugin_manager

        set_multiplex_active(True)
        try:
            with bind_profile_scope(launch, hydrate_secrets=False, defer_terminal=True):
                _setup_ellie_main(launch, idle_seconds=1)
            with bind_profile_scope(secondary, hydrate_secrets=False, defer_terminal=True):
                _setup_ellie_main(secondary, idle_seconds=1)

            # 1. Run a turn on secondary profile, exit scope -> ONLY sec_srv with ellie-only-secret!
            with bind_profile_scope(secondary, hydrate_secrets=False, defer_terminal=True):
                _desktop_turn(secondary, "ellie", "local-dual-sec-1", SAMPLE_SECONDARY)

            sec_db = secondary / "plugin-data" / "ellie" / "ellie.sqlite3"
            sec_facts, sec_sources = _wait_facts_and_drained(sec_db, 1)
            assert [f[1] for f in sec_facts] == [SAMPLE_SECONDARY], sec_facts
            assert len(sec_sources) == 1 and sec_sources[0][2] == SAMPLE_SECONDARY
            assert not launch_srv.calls, f"Secondary turn leaked to launch server: {launch_srv.calls}"
            assert len(sec_srv.calls) == 1, sec_srv.calls
            assert sec_srv.calls[0]["path"] == "/ellie/v1/chat/completions"
            assert sec_srv.calls[0]["model"] == "ellie-only-model"
            assert sec_srv.calls[0]["auth"] == "Bearer ellie-only-secret"
            assert sec_srv.calls[0]["reasoning_effort"] == "low"

            # 2. Run a turn on launch profile, exit scope -> ONLY launch_srv with launch-only-secret!
            with bind_profile_scope(launch, hydrate_secrets=False, defer_terminal=True):
                _desktop_turn(launch, "default", "local-dual-launch-1", SAMPLE_LAUNCH)

            launch_db = launch / "plugin-data" / "ellie" / "ellie.sqlite3"
            launch_facts, launch_sources = _wait_facts_and_drained(launch_db, 1)
            assert [f[1] for f in launch_facts] == [SAMPLE_LAUNCH], launch_facts
            assert len(launch_sources) == 1 and launch_sources[0][2] == SAMPLE_LAUNCH
            assert len(sec_srv.calls) == 1, f"Launch turn leaked to secondary server: {sec_srv.calls}"
            assert len(launch_srv.calls) == 1, launch_srv.calls
            assert launch_srv.calls[0]["path"] == "/launch/v1/chat/completions"
            assert launch_srv.calls[0]["model"] == "launch-only-model"
            assert launch_srv.calls[0]["auth"] == "Bearer launch-only-secret"
            assert launch_srv.calls[0]["reasoning_effort"] == "high"

            # 3. Verify strict cross-session recall separation between the two profiles.
            with bind_profile_scope(secondary, hydrate_secrets=False, defer_terminal=True):
                _verify_cross_session_recall(
                    secondary, "ellie", "local-dual-sec-2", SAMPLE_SECONDARY, "teapots"
                )
            with bind_profile_scope(launch, hydrate_secrets=False, defer_terminal=True):
                _verify_cross_session_recall(
                    launch, "default", "local-dual-launch-2", SAMPLE_LAUNCH, "compasses"
                )
        finally:
            with bind_profile_scope(secondary, hydrate_secrets=False, defer_terminal=True):
                get_plugin_manager().unload()
            with bind_profile_scope(launch, hydrate_secrets=False, defer_terminal=True):
                get_plugin_manager().unload()
    finally:
        launch_srv.shutdown()
        sec_srv.shutdown()
        launch_th.join(2)
        sec_th.join(2)
    print(
        f"PASS {isolation} mux-dual · both profiles registered ellie_curator with zero cross-profile traffic/creds"
    )


def exercise_cred_lifecycle(root: Path, isolation: str) -> None:
    """Prove credential rotation, removal (pause with 0 sends & 0 retries), and restoration across turns."""
    launch = root / "launch"
    secondary = launch / "profiles" / "ellie"
    appdata = root / "appdata"
    secondary.mkdir(parents=True)
    appdata.mkdir(parents=True)
    _scrub_launch_env(launch, appdata)
    _install_ellie(secondary)

    sec_srv, sec_th, sec_url = _start_server()
    try:
        (launch / "config.yaml").write_text(
            json.dumps(
                {
                    "memory": {"provider": "builtin"},
                    "plugins": {"enabled": [], "load_timeout_seconds": 90},
                }
            ),
            encoding="utf-8",
        )
        (launch / ".env").write_text("OPENAI_API_KEY=launch-decoy-key\n", encoding="utf-8")

        def write_sec_config(api_key: str | None) -> None:
            model_cfg = {
                "provider": "custom",
                "default": "cred-fixture-model",
                "base_url": sec_url + "/v1",
            }
            if api_key is not None:
                model_cfg["api_key"] = api_key
            (secondary / "config.yaml").write_text(
                json.dumps(
                    {
                        "memory": {"provider": "ellie"},
                        "plugins": {
                            "enabled": ["ellie"],
                            "isolation": isolation,
                            "load_timeout_seconds": 90,
                        },
                        "agent": {"reasoning_effort": "max"},
                        "auxiliary": {"ellie_curator": {"reasoning_effort": "low"}},
                        "model": model_cfg,
                    }
                ),
                encoding="utf-8",
            )

        from agent.runtime_scope import bind_profile_scope
        from agent.secret_scope import set_multiplex_active
        from hermes_cli.plugins import get_plugin_manager

        set_multiplex_active(True)
        try:
            # Phase 1: Custom config.yaml key rotation -> removal (pause) -> restoration (both modes).
            write_sec_config("sec-key-v1")
            with bind_profile_scope(secondary, hydrate_secrets=False, defer_terminal=True):
                _setup_ellie_main(secondary, idle_seconds=1)
                _desktop_turn(secondary, "ellie", "local-cred-1", SAMPLE_SECONDARY)

            db_path = secondary / "plugin-data" / "ellie" / "ellie.sqlite3"
            _wait_facts_and_drained(db_path, 1)
            assert [c["auth"] for c in sec_srv.calls] == ["Bearer sec-key-v1"], sec_srv.calls

            # Rotate key to v2 -> Turn 2 sends v2 (no stale v1!).
            write_sec_config("sec-key-v2")
            with bind_profile_scope(secondary, hydrate_secrets=False, defer_terminal=True):
                _desktop_turn(secondary, "ellie", "local-cred-2", SAMPLE_SECONDARY_2)
            _wait_facts_and_drained(db_path, 2)
            assert [c["auth"] for c in sec_srv.calls] == [
                "Bearer sec-key-v1",
                "Bearer sec-key-v2",
            ], sec_srv.calls

            # Remove key -> Turn 3 pauses cleanly with 0 outbound calls and 0 retry attempts!
            write_sec_config(None)
            with bind_profile_scope(secondary, hydrate_secrets=False, defer_terminal=True):
                _desktop_turn(secondary, "ellie", "local-cred-3", SAMPLE_SECONDARY_3)
            time.sleep(1.8)
            assert len(sec_srv.calls) == 2, f"Removed key still sent request: {sec_srv.calls}"
            with closing(sqlite3.connect(db_path)) as db:
                assert db.execute("SELECT attempts, retry, lease FROM queue").fetchall() == [
                    (0, 0, None)
                ]

            # Restore key v3 -> Turn 4 resumes and drains BOTH Turn 3 and Turn 4 with v3!
            write_sec_config("sec-key-v3")
            with bind_profile_scope(secondary, hydrate_secrets=False, defer_terminal=True):
                _desktop_turn(secondary, "ellie", "local-cred-4", SAMPLE_SECONDARY_4)
            facts, _ = _wait_facts_and_drained(db_path, 4)
            assert len(facts) == 4
            assert sec_srv.calls[-1]["auth"] == "Bearer sec-key-v3", sec_srv.calls
            assert all(c["auth"] != "Bearer launch-decoy-key" for c in sec_srv.calls)

            # Phase 2 (in_process): .env-backed built-in provider (openai-api) rotation, removal &
            # restoration across turns proves HostCurator refreshes turn context instead of freezing Turn 1.
            if isolation == "in_process":
                with bind_profile_scope(secondary, hydrate_secrets=False, defer_terminal=True):
                    get_plugin_manager().unload()
                sec_srv.calls.clear()
                env_home = launch / "profiles" / "ellie_env"
                env_home.mkdir(parents=True)
                _install_ellie(env_home)
                (env_home / "config.yaml").write_text(
                    json.dumps(
                        {
                            "memory": {"provider": "ellie"},
                            "plugins": {
                                "enabled": ["ellie"],
                                "isolation": "in_process",
                                "load_timeout_seconds": 90,
                            },
                            "agent": {"reasoning_effort": "max"},
                            "auxiliary": {"ellie_curator": {"reasoning_effort": "low"}},
                            "model": {"provider": "openai-api", "default": "gpt-5-mini"},
                        }
                    ),
                    encoding="utf-8",
                )
                env_file = env_home / ".env"
                env_file.write_text(
                    f"OPENAI_API_KEY=env-v1\nOPENAI_BASE_URL={sec_url}/v1\n",
                    encoding="utf-8",
                )
                try:
                    with bind_profile_scope(env_home, hydrate_secrets=False, defer_terminal=True):
                        _setup_ellie_main(env_home, idle_seconds=1)
                        _desktop_turn(env_home, "ellie_env", "local-env-1", SAMPLE_SECONDARY)
                    env_db = env_home / "plugin-data" / "ellie" / "ellie.sqlite3"
                    _wait_facts_and_drained(env_db, 1)
                    assert [c["auth"] for c in sec_srv.calls] == ["Bearer env-v1"], sec_srv.calls

                    # Rotate .env key -> Turn 2 must send env-v2, NOT frozen env-v1!
                    if (env_home / "auth.json").is_file():
                        (env_home / "auth.json").unlink()
                    env_file.write_text(
                        f"OPENAI_API_KEY=env-v2\nOPENAI_BASE_URL={sec_url}/v1\n",
                        encoding="utf-8",
                    )
                    with bind_profile_scope(env_home, hydrate_secrets=False, defer_terminal=True):
                        _desktop_turn(env_home, "ellie_env", "local-env-2", SAMPLE_SECONDARY_2)
                    _wait_facts_and_drained(env_db, 2)
                    assert [c["auth"] for c in sec_srv.calls] == [
                        "Bearer env-v1",
                        "Bearer env-v2",
                    ], sec_srv.calls

                    # Remove .env key (+ auth pool entry) -> Turn 3 pauses cleanly with 0 sends & 0 attempts!
                    if (env_home / "auth.json").is_file():
                        (env_home / "auth.json").unlink()
                    env_file.write_text(
                        f"OPENAI_BASE_URL={sec_url}/v1\n", encoding="utf-8"
                    )
                    with bind_profile_scope(env_home, hydrate_secrets=False, defer_terminal=True):
                        _desktop_turn(env_home, "ellie_env", "local-env-3", SAMPLE_SECONDARY_3)
                    time.sleep(1.8)
                    assert len(sec_srv.calls) == 2, f"Removed .env key still sent: {sec_srv.calls}"
                    with closing(sqlite3.connect(env_db)) as db:
                        assert db.execute("SELECT attempts, retry, lease FROM queue").fetchall() == [
                            (0, 0, None)
                        ]

                    # Restore .env key env-v3 -> Turn 4 drains pending turns with env-v3!
                    env_file.write_text(
                        f"OPENAI_API_KEY=env-v3\nOPENAI_BASE_URL={sec_url}/v1\n",
                        encoding="utf-8",
                    )
                    with bind_profile_scope(env_home, hydrate_secrets=False, defer_terminal=True):
                        _desktop_turn(env_home, "ellie_env", "local-env-4", SAMPLE_SECONDARY_4)
                    _wait_facts_and_drained(env_db, 4)
                    assert sec_srv.calls[-1]["auth"] == "Bearer env-v3", sec_srv.calls
                    assert all(c["auth"] != "Bearer launch-decoy-key" for c in sec_srv.calls)
                finally:
                    with bind_profile_scope(env_home, hydrate_secrets=False, defer_terminal=True):
                        get_plugin_manager().unload()
        finally:
            with bind_profile_scope(secondary, hydrate_secrets=False, defer_terminal=True):
                get_plugin_manager().unload()
    finally:
        sec_srv.shutdown()
        sec_th.join(2)
    print(
        f"PASS {isolation} mux-cred-lifecycle · rotated, removed (0 sends/0 retries), and restored cleanly"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("isolation", choices=["in_process", "host"])
    p.add_argument("--dual-profiles", action="store_true")
    p.add_argument("--cred-lifecycle", action="store_true")
    args = p.parse_args()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        root = Path(td)
        if args.dual_profiles:
            exercise_dual_profiles(root, args.isolation)
        elif args.cred_lifecycle:
            exercise_cred_lifecycle(root, args.isolation)
        else:
            exercise_single_secondary(root, args.isolation)

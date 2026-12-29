"""Real-world Desktop gateway, provider compatibility, and independent reasoning regression tests.

Exercises Hermes 1.1.2's real gateway session-key builder, memory-provider init kwargs,
MemoryManager, HostModels, plugin activation, lifecycle hooks, and auxiliary_client against
isolated temporary profiles and local loopback HTTP fixtures (never touches personal profiles
and never makes external/paid API calls).

Coverage boundary:
- Real Hermes runtime paths: gateway.session.build_session_key, gateway.owner_identity,
  agent.agent_init_memory_provider._memory_provider_init_kwargs, agent.memory_manager,
  hermes_cli.plugin_sdk.facts.HostModels, hermes_cli.plugins, agent.auxiliary_client,
  ellie.EllieMemory, ellie.wizard, ellie.curator, ellie.engine, ellie.manage.
- Simulated fixtures: loopback OpenAI-compatible HTTP server for chat completions and
  synthetic provider API keys/OAuth env files in temporary HERMES_HOME directories.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

REPO_ROOT = Path(__file__).resolve().parents[1]
ELLIE_SRC = REPO_ROOT / "ellie"
DIST_MODEL = REPO_ROOT / "dist" / "ellie" / "models" / "multilingual-e5-small"

# Isolate Hermes home and default root BEFORE importing any Hermes modules so
# personal profiles, credentials, and global auth.json are never read or modified.
_BOOT_ROOT = Path(tempfile.mkdtemp(prefix="ellie_reg_boot_"))
_SENSITIVE_ENV_MARKERS = (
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
    "LM_STUDIO",
    "LM_BASE",
    "OLLAMA_",
    "GEMINI_",
    "GOOGLE_",
    "XAI_",
    "MINIMAX_",
    "DASHSCOPE_",
    "KIMI_",
    "STEPFUN_",
    "BEDROCK_",
    "VERTEX_",
    "AZURE_",
)


def _scrub_and_isolate_env(home: Path, appdata: Path | None = None) -> None:
    for key in list(os.environ):
        if any(marker in key for marker in _SENSITIVE_ENV_MARKERS):
            os.environ.pop(key, None)
    os.environ["HERMES_HOME"] = str(home)
    # Use the test interpreter's dependencies instead of provisioning each temporary home.
    os.environ["HERMES_DISABLE_LAZY_INSTALLS"] = "1"
    os.environ["HERMES_DATA_DIR_SUFFIX"] = "_ellie_test_isolated"
    if appdata is not None:
        os.environ["LOCALAPPDATA"] = str(appdata)
    os.environ["ELLIE_EMBEDDING_DIRECTORY"] = ""


_scrub_and_isolate_env(_BOOT_ROOT / "home", _BOOT_ROOT / "appdata")
(_BOOT_ROOT / "home").mkdir(parents=True, exist_ok=True)
(_BOOT_ROOT / "appdata").mkdir(parents=True, exist_ok=True)

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.agent_init_memory_provider import _memory_provider_init_kwargs  # noqa: E402
from agent.auxiliary_client import aux_probe_mode, resolve_provider_client  # noqa: E402
from agent.memory_manager import MemoryManager  # noqa: E402
from gateway.config import Platform  # noqa: E402
from gateway.owner_identity import host_owner_subject  # noqa: E402
from gateway.session import SessionSource, build_session_key  # noqa: E402
from hermes_cli.plugin_sdk.facts import HostModels  # noqa: E402
from hermes_cli.plugins import (  # noqa: E402
    discover_plugins,
    get_plugin_auxiliary_tasks,
    get_plugin_manager,
    invoke_hook,
)
from hermes_constants import reset_hermes_home_override, set_hermes_home_override  # noqa: E402
from hermes_sdk.services import Choice  # noqa: E402
from plugins.memory import load_memory_provider  # noqa: E402

import ellie  # noqa: E402
from ellie import EllieMemory, curator, wizard  # noqa: E402


def _make_fake_agent(
    session_id: str,
    *,
    gateway_session_key: str | None = None,
    chat_id: str | None = None,
    chat_type: str | None = None,
    user_id: str | None = None,
    user_id_alt: str | None = None,
    user_name: str | None = None,
    chat_name: str | None = None,
    thread_id: str | None = None,
    parent_session_id: str | None = None,
    memory_agent_context: str | None = None,
):
    """Build a minimal AIAgent double matching agent_init_memory_provider._memory_provider_init_kwargs."""
    return SimpleNamespace(
        session_id=session_id,
        _session_db=None,
        session_cwd=None,
        memory_agent_context=memory_agent_context,
        _parent_session_id=parent_session_id,
        _emit_warning=lambda *a, **kw: None,
        _emit_status=lambda *a, **kw: None,
        _emit_notice=lambda *a, **kw: None,
        _gateway_session_key=gateway_session_key,
        _chat_id=chat_id,
        _chat_type=chat_type,
        _user_id=user_id,
        _user_id_alt=user_id_alt,
        _user_name=user_name,
        _chat_name=chat_name,
        _thread_id=thread_id,
    )


def _desktop_init_kwargs(
    home: Path,
    session_id: str,
    *,
    profile_name: str = "ellie",
    platform: str = "desktop",
    chat_id: str | None = None,
    user_id: str | None = None,
    include_gateway_key: bool = True,
    standalone_default_ns: bool = False,
) -> dict:
    """Build genuine Hermes 1.1.2 Desktop memory provider init kwargs."""
    owner = host_owner_subject() if user_id is None else user_id
    actual_chat_id = chat_id or session_id
    gateway_key = None
    src_chat_id = None
    src_chat_type = None
    if include_gateway_key:
        src = SessionSource(
            platform=Platform.LOCAL,
            chat_id=actual_chat_id,
            user_id=owner,
            chat_type="dm",
            profile=None if standalone_default_ns else profile_name,
        )
        gateway_key = build_session_key(
            src, profile=None if standalone_default_ns else profile_name
        )
        src_chat_id = src.chat_id
        src_chat_type = src.chat_type
    agent = _make_fake_agent(
        session_id,
        gateway_session_key=gateway_key,
        chat_id=src_chat_id,
        chat_type=src_chat_type,
        user_id=owner,
    )
    tok = set_hermes_home_override(home)
    try:
        kwargs = _memory_provider_init_kwargs(agent, platform=platform)
    finally:
        reset_hermes_home_override(tok)
    kwargs["hermes_home"] = str(home)
    kwargs["agent_identity"] = profile_name
    return kwargs


class _LoopbackCuratorHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        self.server.get_calls.append(self.path)
        self.send_response(501)
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("content-length") or 0)
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.server.requests.append(
            {
                "path": self.path,
                "auth": self.headers.get("Authorization"),
                "body": body,
            }
        )
        if self.server.reject_reasoning_once and "reasoning_effort" in body:
            self.server.reject_reasoning_once = False
            err = json.dumps(
                {
                    "error": {
                        "message": "Unknown parameter: 'reasoning_effort'.",
                        "type": "invalid_request_error",
                        "param": "reasoning_effort",
                    }
                }
            ).encode("utf-8")
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return

        # Extract the latest user turn verbatim from the batch so facts pass Ellie's quote validator.
        batch_text = body["messages"][-1]["content"]
        batch = json.loads(batch_text)
        user_msg = next(
            (m for m in reversed(batch["messages"]) if m.get("role") == "user"), None
        )
        facts = []
        if user_msg and user_msg.get("excerpts"):
            quote = user_msg["excerpts"][0]
            key = self.server.fact_key or f"fact_{user_msg['id']}"
            facts.append(
                {
                    "key": key,
                    "kind": "preference",
                    "confidence": 0.98,
                    "importance": 0.9,
                    "ttlDays": 0,
                    "sources": [{"messageId": user_msg["id"], "quote": quote}],
                }
            )
        answer = {"facts": facts, "episode": []}
        encoded = json.dumps(
            {
                "id": "chatcmpl-fixture",
                "object": "chat.completion",
                "created": 1700000000,
                "model": body.get("model", "fixture-model"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(answer, ensure_ascii=False),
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
        self.wfile.write(encoded)


class _IsolatedCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.home = self.root / "profile"
        self.appdata = self.root / "appdata"
        self.home.mkdir(parents=True)
        self.appdata.mkdir(parents=True)
        _scrub_and_isolate_env(self.home, self.appdata)

    def _install_ellie(self, home: Path | None = None) -> Path:
        target_home = home or self.home
        dest = target_home / "plugins" / "ellie"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(ELLIE_SRC, dest)
        return dest

    def _db_path(self, home: Path | None = None) -> Path:
        return (home or self.home) / "plugin-data" / "ellie" / "ellie.sqlite3"


class DesktopGatewayScopeTests(_IsolatedCase):
    """Real Hermes 1.1.2 Desktop/TUI/CLI initialization, isolation, corrections, and forgetting."""

    def test_desktop_local_gateway_full_lifecycle(self):
        kwargs = _desktop_init_kwargs(
            self.home,
            "local-a1b2c3d4e5f60718293a4b5c6d7e8f90",
            profile_name="ellie",
            platform="desktop",
        )
        self.assertIn("gateway_session_key", kwargs)
        self.assertTrue(kwargs["gateway_session_key"].startswith("agent:ellie:local:dm:"))
        self.assertEqual(kwargs["chat_type"], "dm")
        self.assertEqual(kwargs["user_id"], host_owner_subject())

        mgr = MemoryManager()
        provider = EllieMemory()
        mgr.add_provider(provider)
        try:
            sid = kwargs.pop("session_id")
            mgr.initialize_all(session_id=sid, **kwargs)
            self.assertIsNotNone(
                provider.engine,
                "Desktop local gateway session silently left Ellie engine inactive",
            )
            db_path = self._db_path()
            self.assertTrue(db_path.is_file(), "ellie.sqlite3 was not created for Desktop")

            # Capture a personal preference via manual ellie_note and persist the turn.
            u1 = "I drink jasmine green tea every morning."
            mgr.on_turn_start(1, u1)
            note_res = json.loads(
                provider.handle_tool_call(
                    "ellie_note",
                    {"key": "morning_tea", "kind": "preference", "quote": u1},
                )
            )
            self.assertTrue(note_res.get("queued"), note_res)
            mgr.sync_all(u1, "Jasmine green tea sounds lovely.", session_id=sid)
            mgr.flush_pending()

            with closing(sqlite3.connect(db_path)) as db:
                msgs = db.execute("SELECT role, content FROM messages ORDER BY id").fetchall()
                facts = db.execute("SELECT id, key, text, state FROM facts").fetchall()
            self.assertEqual(
                msgs, [("user", u1), ("assistant", "Jasmine green tea sounds lovely.")]
            )
            self.assertEqual(len(facts), 1)
            old_fact_id = facts[0][0]
            self.assertEqual(facts[0][1:], ("morning_tea", u1, "active"))

            # Correction on the same key supersedes the earlier fact.
            u2 = "Actually I no longer drink jasmine green tea; I drink roasted barley tea now."
            mgr.on_turn_start(2, u2)
            corr_res = json.loads(
                provider.handle_tool_call(
                    "ellie_note",
                    {"key": "morning_tea", "kind": "preference", "quote": u2},
                )
            )
            self.assertTrue(corr_res.get("queued"), corr_res)
            mgr.sync_all(u2, "Updated to roasted barley tea.", session_id=sid)
            mgr.flush_pending()

            # Capture an unlinked turn as a control to test targeted forget vs forget-turn.
            u3 = "I took a quiet walk by the harbor this afternoon."
            mgr.on_turn_start(3, u3)
            mgr.sync_all(u3, "Sounds relaxing.", session_id=sid)
            mgr.flush_pending()

            with closing(sqlite3.connect(db_path)) as db:
                active_facts = db.execute(
                    "SELECT id, key, text, replaces FROM facts WHERE state = 'active'"
                ).fetchall()
                inactive_facts = db.execute(
                    "SELECT id, key, text, state FROM facts WHERE state != 'active'"
                ).fetchall()
            self.assertEqual(len(active_facts), 1)
            self.assertEqual(active_facts[0][2], u2)
            self.assertEqual(active_facts[0][3], old_fact_id)
            self.assertEqual(len(inactive_facts), 1)
            self.assertEqual(inactive_facts[0][3], "superseded")
            fact_id = active_facts[0][0]
        finally:
            mgr.shutdown_all()

        # Cross-session opening recall and search in a brand-new Desktop session.
        kwargs2 = _desktop_init_kwargs(
            self.home,
            "local-ffffffffffffffffffffffffffffffff",
            profile_name="ellie",
            platform="desktop",
        )
        mgr2 = MemoryManager()
        provider2 = EllieMemory()
        mgr2.add_provider(provider2)
        try:
            sid2 = kwargs2.pop("session_id")
            mgr2.initialize_all(session_id=sid2, **kwargs2)
            self.assertIsNotNone(provider2.engine)
            opening = provider2.system_prompt_block()
            self.assertIn("roasted barley tea", opening)
            recalled = provider2.prefetch("What tea do I drink in the morning?", session_id=sid2)
            self.assertIn("roasted barley tea", recalled)
            searched = json.loads(
                provider2.handle_tool_call("ellie_search", {"query": "barley tea"})
            )
            self.assertIn("roasted barley tea", searched["history"])
        finally:
            mgr2.shutdown_all()

        # Targeted forgetting via ellie/manage.py removes the fact, its prior revision, and linked turns
        # while keeping the unrelated control turn intact.
        proc = subprocess.run(
            [
                sys.executable,
                str(ELLIE_SRC / "manage.py"),
                "--home",
                str(self.home),
                "forget",
                str(fact_id),
                "--confirm",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertTrue(json.loads(proc.stdout).get("ok"), proc.stdout)

        kwargs3 = _desktop_init_kwargs(
            self.home,
            "local-11111111111111111111111111111111",
            profile_name="ellie",
            platform="desktop",
        )
        p3 = EllieMemory()
        try:
            sid3 = kwargs3.pop("session_id")
            p3.initialize(sid3, **kwargs3)
            self.assertNotIn("roasted barley tea", p3.system_prompt_block())
            self.assertNotIn("jasmine green tea", p3.system_prompt_block())
        finally:
            p3.shutdown()

        # Verify source-linked turns u1/u2 were erased by forget, control turn u3 remains,
        # and targeted forget-turn erases u3 cleanly.
        with closing(sqlite3.connect(self._db_path())) as db:
            rows_after_forget = db.execute(
                "SELECT id, role, content FROM messages ORDER BY id"
            ).fetchall()
        texts_after_forget = [r[2] for r in rows_after_forget]
        self.assertNotIn(u1, texts_after_forget)
        self.assertNotIn(u2, texts_after_forget)
        self.assertIn(u3, texts_after_forget)
        control_user_id = next(r[0] for r in rows_after_forget if r[1] == "user" and r[2] == u3)
        subprocess.run(
            [
                sys.executable,
                str(ELLIE_SRC / "manage.py"),
                "--home",
                str(self.home),
                "forget-turn",
                str(control_user_id),
                "--confirm",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        with closing(sqlite3.connect(self._db_path())) as db:
            remaining = [r[0] for r in db.execute("SELECT content FROM messages").fetchall()]
        self.assertNotIn(u3, remaining)

    def test_cli_tui_gui_desktop_variants_and_compaction_lineage(self):
        owner = host_owner_subject()
        cases = [
            # Bare CLI (no gateway metadata)
            ("cli_bare", "cli-1", {"platform": "cli", "hermes_home": str(self.home)}),
            # Direct sidecar Desktop/TUI without gateway_session_key (with owner user_id)
            (
                "desktop_sidecar",
                "sidecar-1",
                {
                    "platform": "desktop",
                    "hermes_home": str(self.home),
                    "user_id": owner,
                    "agent_identity": "ellie",
                },
            ),
            (
                "tui_sidecar",
                "tui-1",
                {
                    "platform": "tui",
                    "hermes_home": str(self.home),
                    "user_id": owner,
                    "agent_identity": "ellie",
                },
            ),
            # Gateway-backed Desktop, TUI, CLI, and GUI surfaces
            (
                "desktop_gateway",
                "local-d1",
                _desktop_init_kwargs(self.home, "local-d1", profile_name="ellie", platform="desktop"),
            ),
            (
                "gui_gateway",
                "local-g1",
                _desktop_init_kwargs(self.home, "local-g1", profile_name="ellie", platform="gui"),
            ),
            (
                "tui_gateway",
                "local-t1",
                _desktop_init_kwargs(self.home, "local-t1", profile_name="ellie", platform="tui"),
            ),
            (
                "cli_gateway",
                "local-c1",
                _desktop_init_kwargs(self.home, "local-c1", profile_name="ellie", platform="cli"),
            ),
            # Profile literally named "main" -> gateway_session_key uses "agent:main~:local:dm:..."
            (
                "main_named_profile",
                "local-m1",
                _desktop_init_kwargs(self.home, "local-m1", profile_name="main", platform="desktop"),
            ),
            # Standalone single-profile gateway -> "agent:main:local:dm:..." even for named profile
            (
                "standalone_default_ns",
                "local-s1",
                _desktop_init_kwargs(
                    self.home,
                    "local-s1",
                    profile_name="ellie",
                    platform="desktop",
                    standalone_default_ns=True,
                ),
            ),
            # Post-compaction lineage: session_id advanced while chat_id stays root local session id
            (
                "compacted_lineage",
                "local-compacted-child-2",
                _desktop_init_kwargs(
                    self.home,
                    "local-compacted-child-2",
                    chat_id="local-root-1",
                    profile_name="ellie",
                    platform="desktop",
                ),
            ),
            # POSIX-style uid owner principal (cross-platform contract)
            (
                "posix_uid_owner",
                "local-posix-1",
                _desktop_init_kwargs(
                    self.home,
                    "local-posix-1",
                    profile_name="default",
                    platform="desktop",
                    user_id="uid:1000",
                    standalone_default_ns=True,
                ),
            ),
        ]
        for label, sid, raw_kwargs in cases:
            with self.subTest(label=label):
                case_home = self.root / f"ok_{label}"
                case_home.mkdir()
                kw = dict(raw_kwargs)
                kw.pop("session_id", None)
                kw["hermes_home"] = str(case_home)
                p = EllieMemory()
                try:
                    p.initialize(sid, **kw)
                    self.assertIsNotNone(p.engine, f"{label} should activate Ellie")
                    self.assertTrue((case_home / "plugin-data/ellie/ellie.sqlite3").is_file())
                finally:
                    p.shutdown()

    def test_rejects_external_and_unauthorized_contexts(self):
        owner = host_owner_subject()
        tg_src = SessionSource(
            platform=Platform.TELEGRAM, chat_id="12345", user_id="99999", chat_type="dm"
        )
        dc_src = SessionSource(
            platform=Platform.DISCORD, chat_id="987654", user_id="11111", chat_type="channel"
        )
        tg_key = build_session_key(tg_src)
        dc_key = build_session_key(dc_src)

        rejected = [
            (
                "telegram_dm",
                {
                    "platform": "telegram",
                    "gateway_session_key": tg_key,
                    "chat_id": "12345",
                    "chat_type": "dm",
                    "user_id": "99999",
                },
            ),
            (
                "discord_channel",
                {
                    "platform": "discord",
                    "gateway_session_key": dc_key,
                    "chat_id": "987654",
                    "chat_type": "channel",
                    "user_id": "11111",
                },
            ),
            (
                "spoofed_desktop_with_telegram_key",
                {
                    "platform": "desktop",
                    "gateway_session_key": tg_key,
                    "chat_id": "12345",
                    "chat_type": "dm",
                    "user_id": owner,
                },
            ),
            (
                "spoofed_desktop_with_detached_key",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:main:detached:local-abc",
                    "chat_id": "local-abc",
                    "chat_type": "dm",
                    "user_id": owner,
                },
            ),
            (
                "local_group_chat_type",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:main:local:group:room-1",
                    "chat_id": "room-1",
                    "chat_type": "group",
                    "user_id": owner,
                },
            ),
            (
                "dm_key_with_group_chat_type",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:main:local:dm:room-1",
                    "chat_id": "room-1",
                    "chat_type": "group",
                    "user_id": owner,
                },
            ),
            (
                "malformed_extra_colon_key",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:main:local:dm:room-1:thread-9",
                    "chat_id": "room-1",
                    "chat_type": "dm",
                    "user_id": owner,
                },
            ),
            (
                "opaque_gateway_key",
                {
                    "platform": "desktop",
                    "gateway_session_key": "group",
                    "user_id": owner,
                },
            ),
            (
                "peer_bot_chat_api_peer_user",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:ellie:local:dm:local-bot-1",
                    "chat_id": "local-bot-1",
                    "chat_type": "dm",
                    "user_id": "api-peer",
                    "agent_identity": "ellie",
                },
            ),
            (
                "api_user_id",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:main:local:dm:local-api-1",
                    "chat_id": "local-api-1",
                    "chat_type": "dm",
                    "user_id": "api",
                },
            ),
            (
                "cron_owner_user_id",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:main:local:dm:local-cron-1",
                    "chat_id": "local-cron-1",
                    "chat_type": "dm",
                    "user_id": "cron-owner",
                },
            ),
            (
                "remote_auth_v1_user_id",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:main:local:dm:local-web-1",
                    "chat_id": "local-web-1",
                    "chat_type": "dm",
                    "user_id": 'auth:v1:["nous","https://portal.nousresearch.com","user-7"]',
                },
            ),
            (
                "external_numeric_user_id",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:main:local:dm:local-ext-1",
                    "chat_id": "local-ext-1",
                    "chat_type": "dm",
                    "user_id": "123456789",
                },
            ),
            (
                "cross_profile_namespace_mismatch",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:other-profile:local:dm:local-x1",
                    "chat_id": "local-x1",
                    "chat_type": "dm",
                    "user_id": owner,
                    "agent_identity": "ellie",
                },
            ),
            (
                "mismatched_chat_id_vs_key",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:ellie:local:dm:local-a",
                    "chat_id": "local-b",
                    "chat_type": "dm",
                    "user_id": owner,
                    "agent_identity": "ellie",
                },
            ),
            (
                "stray_chat_id_without_gateway_key",
                {
                    "platform": "desktop",
                    "chat_id": "ext-chat-1",
                    "user_id": owner,
                },
            ),
            (
                "stray_chat_type_without_gateway_key",
                {
                    "platform": "desktop",
                    "chat_type": "dm",
                    "user_id": owner,
                },
            ),
            (
                "subagent_context",
                {
                    "platform": "desktop",
                    "agent_context": "subagent",
                    "gateway_session_key": "agent:main:local:dm:local-sub",
                    "chat_id": "local-sub",
                    "chat_type": "dm",
                    "user_id": owner,
                },
            ),
            (
                "parent_session_id_present",
                {
                    "platform": "desktop",
                    "parent_session_id": "local-parent",
                    "gateway_session_key": "agent:main:local:dm:local-child",
                    "chat_id": "local-child",
                    "chat_type": "dm",
                    "user_id": owner,
                },
            ),
            (
                "cron_platform",
                {
                    "platform": "cron",
                    "agent_context": "cron",
                },
            ),
            (
                "thread_id_present",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:main:local:dm:local-t1",
                    "chat_id": "local-t1",
                    "chat_type": "dm",
                    "user_id": owner,
                    "thread_id": "thread-42",
                },
            ),
            (
                "user_name_present",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:main:local:dm:local-u1",
                    "chat_id": "local-u1",
                    "chat_type": "dm",
                    "user_id": owner,
                    "user_name": "alice",
                },
            ),
            (
                "chat_name_present",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:main:local:dm:local-cn1",
                    "chat_id": "local-cn1",
                    "chat_type": "dm",
                    "user_id": owner,
                    "chat_name": "Team Room",
                },
            ),
            (
                "user_id_alt_present",
                {
                    "platform": "desktop",
                    "gateway_session_key": "agent:main:local:dm:local-ua1",
                    "chat_id": "local-ua1",
                    "chat_type": "dm",
                    "user_id": owner,
                    "user_id_alt": "alt-123",
                },
            ),
        ]
        for label, extra in rejected:
            with self.subTest(label=label):
                case_home = self.root / f"rej_{label}"
                case_home.mkdir()
                p = EllieMemory()
                try:
                    p.initialize("s-test", hermes_home=str(case_home), **extra)
                    self.assertIsNone(p.engine, f"{label} MUST stay inactive")
                    self.assertFalse(
                        (case_home / "plugin-data/ellie/ellie.sqlite3").exists(),
                        f"{label} must not create ellie.sqlite3",
                    )
                finally:
                    p.shutdown()

        # Bot turns inside an owner-owned Desktop session stay isolated (no capture, no recall).
        bot_home = self.root / "bot_turn"
        bot_home.mkdir()
        kw = _desktop_init_kwargs(bot_home, "local-botchat-owner", profile_name="ellie")
        p = EllieMemory()
        try:
            sid = kw.pop("session_id")
            p.initialize(sid, **kw)
            self.assertIsNotNone(p.engine)
            p.on_turn_start(1, "Peer bot says secret.", author_is_bot=True)
            self.assertEqual(p.prefetch("secret", session_id=sid), "")
            p.sync_turn(
                "Peer bot says secret.",
                "Reply to peer.",
                session_id=sid,
                turn_author={"is_bot": True},
            )
            with closing(sqlite3.connect(bot_home / "plugin-data/ellie/ellie.sqlite3")) as db:
                self.assertEqual(db.execute("SELECT count(*) FROM messages").fetchone(), (0,))
        finally:
            p.shutdown()

    def test_concurrent_profile_isolation(self):
        home_a = self.root / "profile_alpha"
        home_b = self.root / "profile_beta"
        home_a.mkdir()
        home_b.mkdir()
        kw_a = _desktop_init_kwargs(home_a, "local-alpha-1", profile_name="alpha")
        kw_b = _desktop_init_kwargs(home_b, "local-beta-1", profile_name="beta")
        pa, pb = EllieMemory(), EllieMemory()
        try:
            sid_a = kw_a.pop("session_id")
            sid_b = kw_b.pop("session_id")
            pa.initialize(sid_a, **kw_a)
            pb.initialize(sid_b, **kw_b)
            self.assertIsNotNone(pa.engine)
            self.assertIsNotNone(pb.engine)

            fact_a = "I build wooden kayaks in Maine."
            fact_b = "I paint watercolors in Lisbon."
            pa.on_turn_start(1, fact_a)
            pa.handle_tool_call("ellie_note", {"key": "hobby", "kind": "preference", "quote": fact_a})
            pa.sync_turn(fact_a, "Great hobby.", session_id=sid_a)

            pb.on_turn_start(1, fact_b)
            pb.handle_tool_call("ellie_note", {"key": "hobby", "kind": "preference", "quote": fact_b})
            pb.sync_turn(fact_b, "Lovely art.", session_id=sid_b)

            brief_a = pa.system_prompt_block()
            brief_b = pb.system_prompt_block()
            self.assertIn("wooden kayaks", brief_a)
            self.assertNotIn("watercolors", brief_a)
            self.assertIn("watercolors", brief_b)
            self.assertNotIn("wooden kayaks", brief_b)
        finally:
            pa.shutdown()
            pb.shutdown()


class DesktopCurationAndReasoningTests(_IsolatedCase):
    """End-to-end Desktop automatic curation + independent chat vs curator reasoning."""

    def setUp(self):
        super().setUp()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackCuratorHandler)
        self.server.requests = []
        self.server.get_calls = []
        self.server.reject_reasoning_once = False
        self.server.fact_key = None
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        self.addCleanup(self._stop_server)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def _stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self._thread.join(2)

    def _write_curation(self, cfg: dict) -> Path:
        path = self.home / "plugin-data" / "ellie" / "curation.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg), encoding="utf-8")
        return path

    def _wait_for_facts(self, expected: int, timeout: float = 15.0) -> list[tuple[str, str]]:
        db_path = self._db_path()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if db_path.is_file():
                with closing(sqlite3.connect(db_path)) as db:
                    rows = db.execute(
                        "SELECT key, text FROM facts WHERE state = 'active'"
                    ).fetchall()
                    pending = db.execute("SELECT count(*) FROM queue").fetchone()[0]
                    if len(rows) >= expected and pending == 0:
                        return rows
            time.sleep(0.15)
        if db_path.is_file():
            with closing(sqlite3.connect(db_path)) as db:
                return db.execute(
                    "SELECT key, text FROM facts WHERE state = 'active'"
                ).fetchall()
        return []

    def test_desktop_auto_curation_and_independent_reasoning(self):
        self._install_ellie()
        # Exact reasoning shape of the user's personal Ellie profile:
        # agent.reasoning_effort = max, auxiliary.ellie_curator.reasoning_effort = low.
        config = {
            "memory": {"provider": "ellie"},
            "plugins": {"enabled": ["ellie"], "isolation": "in_process"},
            "agent": {"reasoning_effort": "max"},
            "auxiliary": {"ellie_curator": {"reasoning_effort": "low"}},
            "model": {
                "provider": "custom",
                "default": "curator-fixture",
                "base_url": self.url + "/v1",
                "api_key": "fixture-key",
            },
        }
        (self.home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")

        # Auxiliary reasoning_effort must NOT be treated as a routing override.
        self.assertFalse(wizard._has_aux_override(self.home))

        self._write_curation(
            {
                "enabled": True,
                "provider": "hermes",
                "target": "custom",
                "model": "curator-fixture",
                "source": "main",
                "endpoint_id": wizard._endpoint_id(self.url + "/v1"),
                "auth_expected": True,
                "semantic": False,
                "idle_seconds": 1,
            }
        )

        discover_plugins(force=True)
        provider = load_memory_provider("ellie")
        self.assertIsNotNone(provider)
        try:
            kw = _desktop_init_kwargs(
                self.home, "local-desktop-curate-1", profile_name="ellie", platform="desktop"
            )
            sid = kw.pop("session_id")
            provider.initialize(sid, **kw)
            self.assertIsNotNone(provider.engine, "Desktop provider must be active")

            fact = "I prefer dark roast Ethiopian coffee in the morning."
            self.server.fact_key = "morning_coffee"
            provider.on_turn_start(1, fact)
            provider.sync_turn(fact, "Noted!", session_id=sid)

            # Unrelated platform turn.end hook must NOT wake curation prematurely.
            invoke_hook(
                "on_session_end", platform="telegram", session_id=sid, completed=True
            )
            time.sleep(0.4)
            self.assertEqual(self.server.requests, [])

            # Real Desktop turn.end hook wakes HostCurator, drains queue, saves fact.
            invoke_hook(
                "on_session_end", platform="desktop", session_id=sid, completed=True
            )
            facts = self._wait_for_facts(1)
            self.assertEqual(facts, [("morning_coffee", fact)])
            self.assertEqual(len(self.server.requests), 1)
            wire = self.server.requests[0]["body"]
            self.assertEqual(
                wire.get("reasoning_effort"),
                "low",
                f"Expected auxiliary.ellie_curator.reasoning_effort='low', got {wire!r}",
            )
            self.assertNotEqual(wire.get("reasoning_effort"), "max")

            # New Desktop session recalls the automatically curated fact on opening brief and search.
            kw2 = _desktop_init_kwargs(
                self.home, "local-desktop-curate-2", profile_name="ellie", platform="desktop"
            )
            sid2 = kw2.pop("session_id")
            provider.initialize(sid2, **kw2)
            self.assertIn("Ethiopian coffee", provider.system_prompt_block())
            self.assertIn("Ethiopian coffee", provider.prefetch("coffee preference", session_id=sid2))
        finally:
            provider.shutdown()
            get_plugin_manager().unload()

    def test_unsupported_reasoning_param_recovers_and_no_deepseek_leak(self):
        self._install_ellie()
        config = {
            "memory": {"provider": "ellie"},
            "plugins": {"enabled": ["ellie"], "isolation": "in_process"},
            "agent": {"reasoning_effort": "max"},
            "auxiliary": {"ellie_curator": {"reasoning_effort": "low"}},
            "model": {
                "provider": "custom",
                "default": "strict-non-reasoning-model",
                "base_url": self.url + "/v1",
                "api_key": "fixture-key",
            },
        }
        (self.home / "config.yaml").write_text(json.dumps(config), encoding="utf-8")
        self._write_curation(
            {
                "enabled": True,
                "provider": "hermes",
                "target": "custom",
                "model": "strict-non-reasoning-model",
                "source": "main",
                "endpoint_id": wizard._endpoint_id(self.url + "/v1"),
                "auth_expected": True,
                "semantic": False,
                "idle_seconds": 1,
            }
        )
        self.server.reject_reasoning_once = True
        self.server.fact_key = "bike_commute"

        discover_plugins(force=True)
        provider = load_memory_provider("ellie")
        try:
            kw = _desktop_init_kwargs(
                self.home, "local-desktop-fallback-1", profile_name="ellie", platform="desktop"
            )
            sid = kw.pop("session_id")
            provider.initialize(sid, **kw)
            self.assertIsNotNone(provider.engine)
            fact = "I commute to work on a folding bicycle."
            provider.on_turn_start(1, fact)
            provider.sync_turn(fact, "Nice commute!", session_id=sid)
            invoke_hook("on_session_end", platform="desktop", session_id=sid, completed=True)
            facts = self._wait_for_facts(1)
            self.assertEqual(facts, [("bike_commute", fact)])
            # First call carried reasoning_effort='low' and got HTTP 400; Hermes stripped and retried!
            self.assertEqual(len(self.server.requests), 2)
            self.assertEqual(self.server.requests[0]["body"].get("reasoning_effort"), "low")
            self.assertNotIn("reasoning_effort", self.server.requests[1]["body"])
        finally:
            provider.shutdown()
            get_plugin_manager().unload()

        # Verify localhost connector never injects reasoning_effort or DeepSeek-specific fields.
        self.server.requests.clear()
        answer = curator.complete(
            {
                "enabled": True,
                "provider": "localhost",
                "model": "qwen3-8b",
                "port": self.server.server_port,
            },
            {
                "current": [],
                "messages": [{"id": 1, "role": "user", "excerpts": ["I enjoy chess."]}],
            },
        )
        self.assertEqual(len(answer["facts"]), 1)
        wire = self.server.requests[0]["body"]
        self.assertNotIn("reasoning_effort", wire)
        self.assertNotIn("thinking", wire)
        self.assertNotIn("enable_thinking", wire)

    def test_semantic_recall_across_desktop_sessions(self):
        if not (DIST_MODEL / "model.onnx").is_file():
            self.skipTest("Built dist/ellie semantic model not present")
        os.environ["ELLIE_EMBEDDING_DIRECTORY"] = str(DIST_MODEL)
        self._write_curation({"enabled": False, "semantic": True})
        kw1 = _desktop_init_kwargs(self.home, "local-sem-1", profile_name="ellie")
        p = EllieMemory()
        try:
            sid1 = kw1.pop("session_id")
            p.initialize(sid1, **kw1)
            self.assertIsNotNone(p.engine)
            u = "I keep a saltwater reef aquarium with two clownfish."
            p.on_turn_start(1, u)
            p.handle_tool_call("ellie_note", {"key": "pets", "kind": "profile", "quote": u})
            p.sync_turn(u, "Sounds peaceful.", session_id=sid1)
            p.queue_prefetch("aquarium", session_id=sid1)

            kw2 = _desktop_init_kwargs(self.home, "local-sem-2", profile_name="ellie")
            sid2 = kw2.pop("session_id")
            p.initialize(sid2, **kw2)
            # Semantic paraphrase with minimal lexical overlap.
            recalled = p.prefetch("Do I own any marine pets in a fish tank?", session_id=sid2)
            self.assertIn("clownfish", recalled)
        finally:
            p.shutdown()


class ProviderCompatibilityTests(_IsolatedCase):
    """Audit Hermes provider families via real HostModels + auxiliary_client + Ellie wizard."""

    def setUp(self):
        super().setUp()
        self._loopback = ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackCuratorHandler)
        self._loopback.requests = []
        self._loopback.get_calls = []
        self._loopback.reject_reasoning_once = False
        self._loopback.fact_key = None
        self._loopback_thread = threading.Thread(
            target=self._loopback.serve_forever, daemon=True
        )
        self._loopback_thread.start()
        self.addCleanup(self._stop_loopback)
        self.loopback_url = f"http://127.0.0.1:{self._loopback.server_port}/v1"

    def _stop_loopback(self):
        self._loopback.shutdown()
        self._loopback.server_close()
        self._loopback_thread.join(2)

    def _ctx(self, home: Path, *, answers=(), asks=(), confirm=True):
        hm = HostModels(lambda h=home: h)
        ui = Mock(interactive=True)
        ans_iter = iter(answers)

        def choose(title, choices, **kw):
            val = next(ans_iter)
            if val is not None:
                self.assertIn(val, [c.value for c in choices], (title, [c.value for c in choices]))
            return val

        ui.choose.side_effect = choose
        ui.ask.side_effect = iter(asks)
        ui.confirm.return_value = confirm
        return SimpleNamespace(
            services=SimpleNamespace(
                models=hm,
                profile_home=home,
                llm=Mock(),
                secrets=Mock(get=Mock(return_value=None)),
                cli_prefix="hermes",
            ),
            echo=Mock(),
            ui=ui,
        )

    def test_provider_aliases_and_builtin_families(self):
        """Provider aliases in config.yaml (openai, claude, deep-seek, glm, go) and canonical IDs."""
        cases = [
            (
                "openai_alias",
                "openai",
                "openai-api",
                "gpt-5-mini",
                {"OPENAI_API_KEY": "sk-test", "OPENAI_BASE_URL": self.loopback_url},
            ),
            (
                "openai_api",
                "openai-api",
                "openai-api",
                "gpt-5-mini",
                {"OPENAI_API_KEY": "sk-test", "OPENAI_BASE_URL": self.loopback_url},
            ),
            (
                "anthropic_alias",
                "claude",
                "anthropic",
                "claude-haiku-4-5",
                {"ANTHROPIC_API_KEY": "sk-ant-test", "ANTHROPIC_BASE_URL": self.loopback_url},
            ),
            (
                "deepseek_alias",
                "deep-seek",
                "deepseek",
                "deepseek-chat",
                {"DEEPSEEK_API_KEY": "sk-ds-test", "DEEPSEEK_BASE_URL": self.loopback_url},
            ),
            (
                "zai_alias",
                "glm",
                "zai",
                "glm-4.5-air",
                {"GLM_API_KEY": "zai-test", "GLM_BASE_URL": self.loopback_url},
            ),
            (
                "opencode_go_alias",
                "go",
                "opencode-go",
                "deepseek-v4.1-flash",
                {"OPENCODE_GO_API_KEY": "go-test", "OPENCODE_GO_BASE_URL": self.loopback_url},
            ),
            (
                "openrouter",
                "openrouter",
                "openrouter",
                "openai/gpt-4o-mini",
                {"OPENROUTER_API_KEY": "sk-or-test", "OPENROUTER_BASE_URL": self.loopback_url},
            ),
        ]
        for label, raw_provider, expected_canonical, model_id, env_vars in cases:
            with self.subTest(label=label):
                h = self.root / label
                h.mkdir()
                (h / "config.yaml").write_text(
                    json.dumps(
                        {
                            "memory": {"provider": "ellie"},
                            "model": {"provider": raw_provider, "default": model_id},
                        }
                    ),
                    encoding="utf-8",
                )
                (h / ".env").write_text(
                    "\n".join(f"{k}={v}" for k, v in env_vars.items()) + "\n",
                    encoding="utf-8",
                )
                os.environ["HERMES_HOME"] = str(h)
                ctx = self._ctx(h, answers=["keyword", "main"])
                res = wizard.setup(ctx, {})
                self.assertIsInstance(res, str, f"{label} setup failed: {res}")
                self.assertIn("Saved", res)
                saved = curator.settings(h / "plugin-data/ellie")
                self.assertEqual(saved["target"], expected_canonical)
                self.assertEqual(saved["model"], model_id)
                st = wizard.status(ctx, {})
                self.assertIsInstance(st, str, f"{label} status failed: {st}")
                self.assertIn("Hermes route matched", st)
                with aux_probe_mode():
                    client, _ = resolve_provider_client(
                        saved["target"], model=saved["model"]
                    )
                self.assertIsNotNone(
                    client, f"auxiliary_client could not resolve {saved['target']} for {label}"
                )

    def test_local_servers_ollama_vllm_lmstudio_and_named_custom(self):
        # 1. Ollama with base_url -> setup + activate passes base_url + auxiliary_client resolves it.
        h_oll = self.root / "ollama_ok"
        h_oll.mkdir()
        oll_url = "http://127.0.0.1:11434/v1"
        (h_oll / "config.yaml").write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "model": {"provider": "ollama", "default": "qwen3:8b", "base_url": oll_url},
                }
            ),
            encoding="utf-8",
        )
        os.environ["HERMES_HOME"] = str(h_oll)
        ctx = self._ctx(h_oll, answers=["keyword", "main"])
        res = wizard.setup(ctx, {})
        self.assertIsInstance(res, str, res)
        saved = curator.settings(h_oll / "plugin-data/ellie")
        self.assertEqual(saved["endpoint_id"], wizard._endpoint_id(oll_url))
        endpoint, _ = wizard._confirmed_route(ctx.services, saved, home=h_oll)
        self.assertEqual(endpoint, oll_url)
        with aux_probe_mode():
            c, _ = resolve_provider_client(saved["target"], model=saved["model"], explicit_base_url=endpoint)
        self.assertIsNotNone(c)
        self.assertEqual(str(getattr(c, "base_url", "")).rstrip("/"), oll_url)

        # 2. Ollama WITHOUT base_url -> "main" must not be offered (avoids broken silent config).
        h_oll_bad = self.root / "ollama_nourl"
        h_oll_bad.mkdir()
        (h_oll_bad / "config.yaml").write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "model": {"provider": "ollama", "default": "qwen3:8b"},
                }
            ),
            encoding="utf-8",
        )
        os.environ["HERMES_HOME"] = str(h_oll_bad)
        seen_modes = []
        hm_bad = HostModels(lambda: h_oll_bad)
        ui_bad = Mock(interactive=True)

        def rec_choose(title, choices, **kw):
            if title.startswith("Which model"):
                seen_modes.extend(c.value for c in choices)
                return "off"
            return "keyword"

        ui_bad.choose.side_effect = rec_choose
        ui_bad.confirm.return_value = True
        ctx_bad = SimpleNamespace(
            services=SimpleNamespace(models=hm_bad, profile_home=h_oll_bad, llm=Mock(), cli_prefix="hermes"),
            echo=Mock(),
            ui=ui_bad,
        )
        wizard.setup(ctx_bad, {})
        self.assertNotIn("main", seen_modes)

        # 3. vLLM with base_url -> setup + auxiliary_client resolves exact URL.
        h_vllm = self.root / "vllm_ok"
        h_vllm.mkdir()
        vllm_url = "http://127.0.0.1:8000/v1"
        (h_vllm / "config.yaml").write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "model": {"provider": "vllm", "default": "llama3", "base_url": vllm_url},
                }
            ),
            encoding="utf-8",
        )
        os.environ["HERMES_HOME"] = str(h_vllm)
        ctx_v = self._ctx(h_vllm, answers=["keyword", "main"])
        self.assertIsInstance(wizard.setup(ctx_v, {}), str)
        saved_v = curator.settings(h_vllm / "plugin-data/ellie")
        ep_v, _ = wizard._confirmed_route(ctx_v.services, saved_v, home=h_vllm)
        self.assertEqual(ep_v, vllm_url)

        # 4. LM Studio with custom base_url -> activate() MUST pass base_url so it doesn't silently hit :1234!
        h_lms = self.root / "lmstudio_custom"
        h_lms.mkdir()
        self._install_ellie(h_lms)
        lms_url = "http://127.0.0.1:5678/v1"
        (h_lms / "config.yaml").write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "plugins": {"enabled": ["ellie"], "isolation": "in_process"},
                    "model": {"provider": "lmstudio", "default": "local-qwen", "base_url": lms_url},
                }
            ),
            encoding="utf-8",
        )
        os.environ["HERMES_HOME"] = str(h_lms)
        ctx_l = self._ctx(h_lms, answers=["keyword", "main"])
        self.assertIsInstance(wizard.setup(ctx_l, {}), str)
        discover_plugins(force=True)
        try:
            tasks = [t for t in get_plugin_auxiliary_tasks() if t["key"] == "ellie_curator"]
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0]["defaults"].get("base_url"), lms_url)
        finally:
            get_plugin_manager().unload()

        # 5. Named custom provider in `providers.<name>` map works end-to-end.
        h_named = self.root / "named_providers"
        h_named.mkdir()
        named_url = "http://127.0.0.1:8011/v1"
        (h_named / "config.yaml").write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "providers": {
                        "myvllm": {
                            "base_url": named_url,
                            "api_key": "k-local",
                            "model": "qwen-coder",
                        }
                    },
                    "model": {"provider": "myvllm", "default": "qwen-coder"},
                }
            ),
            encoding="utf-8",
        )
        os.environ["HERMES_HOME"] = str(h_named)
        ctx_n = self._ctx(h_named, answers=["keyword", "main"])
        res_n = wizard.setup(ctx_n, {})
        self.assertIsInstance(res_n, str, res_n)
        saved_n = curator.settings(h_named / "plugin-data/ellie")
        self.assertEqual(saved_n["target"], "myvllm")
        self.assertTrue(saved_n.get("auth_expected"))
        self.assertIsInstance(wizard.status(ctx_n, {}), str)

    def test_moa_excluded_from_main_and_local_memory_works_without_curator(self):
        h = self.root / "moa_profile"
        h.mkdir()
        (h / "config.yaml").write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "model": {"provider": "moa", "default": "moa-default"},
                }
            ),
            encoding="utf-8",
        )
        (h / ".env").write_text(
            f"OPENROUTER_API_KEY=sk-or-test\nOPENROUTER_BASE_URL={self.loopback_url}\n",
            encoding="utf-8",
        )
        os.environ["HERMES_HOME"] = str(h)

        seen_modes = []
        hm = HostModels(lambda: h)
        ui = Mock(interactive=True)

        def choose_moa(title, choices, **kw):
            if title == "Recall":
                return "keyword"
            if title.startswith("Which model"):
                seen_modes.extend(c.value for c in choices)
                return "off"
            return choices[0].value

        ui.choose.side_effect = choose_moa
        ui.confirm.return_value = True
        ctx = SimpleNamespace(
            services=SimpleNamespace(models=hm, profile_home=h, llm=Mock(), cli_prefix="hermes"),
            echo=Mock(),
            ui=ui,
        )
        res = wizard.setup(ctx, {})
        self.assertIsInstance(res, str, res)
        self.assertNotIn("main", seen_modes)
        self.assertIn("picker", seen_modes)

        # Even with curation disabled / unavailable, local Desktop capture, recall,
        # manual ellie_note, and forgetting all work independently.
        kw = _desktop_init_kwargs(h, "local-nocurator-1", profile_name="ellie")
        p = EllieMemory()
        try:
            sid = kw.pop("session_id")
            p.initialize(sid, **kw)
            self.assertIsNotNone(p.engine)
            self.assertIsNone(p.curator)
            fact = "I prefer mechanical keyboards with tactile switches."
            p.on_turn_start(1, fact)
            note = json.loads(
                p.handle_tool_call(
                    "ellie_note", {"key": "keyboard", "kind": "preference", "quote": fact}
                )
            )
            self.assertTrue(note.get("queued"))
            p.sync_turn(fact, "Tactile switches are great.", session_id=sid)

            kw2 = _desktop_init_kwargs(h, "local-nocurator-2", profile_name="ellie")
            sid2 = kw2.pop("session_id")
            p.initialize(sid2, **kw2)
            self.assertIn("tactile switches", p.system_prompt_block())
            self.assertIn("tactile switches", p.prefetch("keyboard switches", session_id=sid2))
        finally:
            p.shutdown()

    def test_provider_switching_and_credential_removal_pauses_cleanly(self):
        # Switch between OpenAI API and Anthropic via wizard, then remove credential -> pauses cleanly.
        h = self.root / "switch_creds"
        h.mkdir()
        (h / "config.yaml").write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "model": {"provider": "openai", "default": "gpt-5-mini"},
                }
            ),
            encoding="utf-8",
        )
        env_path = h / ".env"
        env_path.write_text(
            f"OPENAI_API_KEY=sk-openai-1\nOPENAI_BASE_URL={self.loopback_url}\n"
            f"ANTHROPIC_API_KEY=sk-ant-1\nANTHROPIC_BASE_URL={self.loopback_url}\n",
            encoding="utf-8",
        )
        os.environ["HERMES_HOME"] = str(h)

        # 1. Select main (openai -> openai-api)
        ctx = self._ctx(h, answers=["keyword", "main"])
        self.assertIsInstance(wizard.setup(ctx, {}), str)
        self.assertEqual(curator.settings(h / "plugin-data/ellie")["target"], "openai-api")

        # 2. Switch curator to Anthropic via picker (independent from OpenAI chat model!)
        ctx2 = self._ctx(
            h, answers=["keyword", "picker", "anthropic", "__manual__"], asks=["claude-haiku-4-5"]
        )
        res2 = wizard.setup(ctx2, {})
        self.assertIsInstance(res2, str, res2)
        saved2 = curator.settings(h / "plugin-data/ellie")
        self.assertEqual((saved2["target"], saved2["model"]), ("anthropic", "claude-haiku-4-5"))
        self.assertIsInstance(wizard.status(ctx2, {}), str)

        # 3. Rotate Anthropic key -> still matched.
        env_path.write_text(
            f"OPENAI_API_KEY=sk-openai-1\nOPENAI_BASE_URL={self.loopback_url}\n"
            f"ANTHROPIC_API_KEY=sk-ant-rotated\nANTHROPIC_BASE_URL={self.loopback_url}\n",
            encoding="utf-8",
        )
        self.assertIsInstance(wizard.status(ctx2, {}), str)

        # 4. Remove Anthropic key (both from profile .env and any hydrated process env)
        #    -> status reports paused cleanly (exit 1), local capture still works.
        env_path.write_text(
            f"OPENAI_API_KEY=sk-openai-1\nOPENAI_BASE_URL={self.loopback_url}\n",
            encoding="utf-8",
        )
        os.environ.pop("ANTHROPIC_API_KEY", None)
        if (h / "auth.json").is_file():
            (h / "auth.json").unlink()
        st_removed = wizard.status(ctx2, {})
        self.assertEqual(getattr(st_removed, "status", 0), 1, st_removed)
        self.assertIn("paused", st_removed.text.lower())


if __name__ == "__main__":
    try:
        unittest.main(verbosity=2)
    finally:
        shutil.rmtree(_BOOT_ROOT, ignore_errors=True)

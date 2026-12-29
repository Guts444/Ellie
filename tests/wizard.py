"""Offline tests of Ellie setup, route consent and profile-local model selection."""

import hashlib
import importlib.util
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ellie import assets, curator, embedder, engine as ellie_engine, wizard  # noqa: E402
from ellie.engine import Engine  # noqa: E402


def _load_build_tool():
    path = Path(__file__).resolve().parents[1] / "tools" / "build.py"
    spec = importlib.util.spec_from_file_location("_ellie_build_tool", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


build_tool = _load_build_tool()


class WizardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.directory = self.home / "plugin-data/ellie"
        self.path = self.directory / "curation.json"
        self.profile = self.home / "config.yaml"
        self.profile.write_text("memory:\n  provider: ellie\n", encoding="utf-8")
        self.enterContext(
            patch.dict(
                os.environ, {"HERMES_HOME": tmp.name, "ELLIE_EMBEDDING_DIRECTORY": ""}
            )
        )
        self.models = Mock()
        self.models.route.return_value = SimpleNamespace(
            provider="provider-one",
            model="main-model",
            base_url="https://example.invalid/v1",
        )
        self.models.providers.return_value = [
            SimpleNamespace(
                id="provider-one",
                label="One",
                base_url="",
                sign_in=False,
            ),
            SimpleNamespace(
                id="provider-two",
                label="Other",
                base_url="",
                sign_in=False,
            ),
        ]
        self.models.models.return_value = ("small-model",)
        self.ctx = SimpleNamespace(
            services=SimpleNamespace(
                models=self.models,
                profile_home=self.home,
                llm=Mock(),
                cli_prefix="hermes",
            ),
            echo=Mock(),
            ui=Mock(interactive=True),
        )
        self.ctx.ui.confirm.return_value = True
        self.enterContext(
            patch.object(
                embedder, "check_semantic_dependencies", return_value=(True, [])
            )
        )
        self.enterContext(
            patch.object(embedder, "default_model_directory", return_value=None)
        )
        self.fetch = self.enterContext(patch.object(assets, "fetch"))

    def run_setup(self, *answers):
        def choose(title, choices, **kwargs):
            value = next(responses)
            if value is not None:
                self.assertIn(value, [choice.value for choice in choices])
            return value

        responses = iter(answers)
        self.ctx.ui.choose.side_effect = choose
        return wizard.setup(self.ctx, {})

    def echoed_text(self):
        return "\n".join(str(call.args[0]) for call in self.ctx.echo.call_args_list)

    def test_cancel_and_conflicting_edit(self):
        self.directory.mkdir(parents=True)
        self.path.write_bytes(b'{"enabled":false}')
        self.assertIn("Cancelled", self.run_setup("semantic", None))
        self.ctx.ui.confirm.return_value = False
        self.assertIn("Cancelled", self.run_setup("semantic", "main"))
        self.assertEqual(self.path.read_bytes(), b'{"enabled":false}')
        self.fetch.assert_not_called()

        def changed(*a, **kw):
            self.path.write_text('{"enabled":false,"semantic":true}')
            return True

        self.ctx.ui.confirm.side_effect = changed
        self.assertEqual(self.run_setup("keyword", "main").status, 1)
        self.assertTrue(json.loads(self.path.read_text())["semantic"])

    def test_no_credentials_copied_or_model_called(self):
        original = self.profile.read_bytes()
        self.models.route.return_value = SimpleNamespace(
            provider="provider-one",
            model="main-model",
            base_url="https://user:secret-pass@example.invalid/v1?api_key=sk-leak#frag",
        )
        self.assertIn("Saved", self.run_setup("keyword", "main"))
        cfg = curator.settings(self.directory)
        self.assertEqual(
            set(cfg),
            {
                "provider",
                "target",
                "model",
                "endpoint_id",
                "source",
                "enabled",
                "semantic",
                "idle_seconds",
            },
        )
        raw_saved = self.path.read_text()
        self.assertNotIn("example.invalid", raw_saved)
        self.assertNotIn("secret-pass", raw_saved)
        self.assertNotIn("sk-leak", raw_saved)
        echoed = self.echoed_text()
        self.assertIn("Endpoint · https://example.invalid/v1", echoed)
        self.assertNotIn("secret-pass", echoed)
        self.assertNotIn("sk-leak", echoed)
        self.assertEqual(self.profile.read_bytes(), original)
        st = wizard.status(self.ctx, {})
        self.assertIn("route matched", st)
        self.assertIn("Endpoint · https://example.invalid/v1", st)
        self.assertNotIn("secret-pass", st)
        self.assertNotIn("sk-leak", st)
        self.ctx.services.llm.complete.assert_not_called()
        self.fetch.assert_not_called()
        self.assertIsNone(embedder.default_embedder(self.directory))
        diag = ellie_engine.diagnose_profile(self.home)
        self.assertEqual(diag["retrievalReason"], "disabled_in_settings")

    def test_manual_model_choice_and_disable(self):
        self.ctx.ui.ask.return_value = "custom-small"
        self.run_setup("keyword", "picker", "provider-two", "__manual__")
        cfg = curator.settings(self.directory)
        self.assertEqual(
            (cfg["target"], cfg["model"]), ("provider-two", "custom-small")
        )
        echoed = self.echoed_text()
        self.assertIn("not fingerprinted", echoed)
        self.assertIn("cannot detect account switches", echoed)
        self.models.providers.return_value = []
        self.assertEqual(wizard.status(self.ctx, {}).status, 1)
        # Keep queue visibility even after curation is turned off.
        with Engine(self.home) as eng:
            eng.call(
                "capture",
                session="s1",
                user="I prefer green tea.",
                assistant="Noted.",
                notes=[],
                sources=[],
                generation=0,
                curate=True,
                route=curator.route_id(cfg),
            )
        self.assertIn("Saved", self.run_setup("keyword", "off"))
        self.assertIsNone(curator.settings(self.directory))
        self.assertIsNone(embedder.default_embedder(self.directory))
        st_off = wizard.status(self.ctx, {})
        self.assertIn("Curation · off", st_off)
        self.assertIn("1 pending", st_off)

    def test_local_server_and_bad_port_and_model_validation(self):
        self.ctx.ui.ask.side_effect = [
            "auto",
            "bad\nmodel",
            "mini",
            "70000",
            "mini",
            "1234",
        ]
        self.assertEqual(self.run_setup("keyword", "localhost").status, 1)
        self.assertEqual(self.run_setup("keyword", "localhost").status, 1)
        self.assertEqual(self.run_setup("keyword", "localhost").status, 1)
        self.assertFalse(self.path.exists())
        self.run_setup("keyword", "localhost")
        self.assertEqual(curator.settings(self.directory)["port"], 1234)
        self.assertIn("127.0.0.1:1234", wizard.status(self.ctx, {}))

    def test_download_failure_corrupted_repair_and_override(self):
        self.fetch.side_effect = ValueError("untrusted detail")
        result = self.run_setup("semantic", "off")
        self.assertEqual(result.status, 1)
        self.assertNotIn("untrusted detail", result.text)
        self.assertFalse(self.path.exists())

        # Corrupted profile model files must trigger download/repair instead of failing forever.
        self.fetch.side_effect = None
        folder = self.directory / "models" / "multilingual-e5-small"
        folder.mkdir(parents=True)
        for f in assets.FILES:
            (folder / f["Local"]).write_bytes(b"corrupted-bytes")
        with patch.object(embedder.DeferredEmbedder, "prepare") as prepare:
            self.assertIn("Saved", self.run_setup("semantic", "off"))
            prepare.assert_called_once()
        self.assertEqual(self.fetch.call_count, 2)

        # Intact local files (verified by SHA-256) skip downloading.
        good_files = [
            {**f, "Hash": hashlib.sha256(b"corrupted-bytes").hexdigest()}
            for f in assets.FILES
        ]
        with (
            patch.object(assets, "FILES", good_files),
            patch.object(embedder.DeferredEmbedder, "prepare") as prepare,
        ):
            self.assertIn("Saved", self.run_setup("semantic", "off"))
            prepare.assert_called_once()
        self.assertEqual(self.fetch.call_count, 2)
        self.assertIsNotNone(embedder.default_embedder(self.directory))
        self.assertIsNone(embedder.default_embedder(self.home / "other"))

        # Empty ELLIE_EMBEDDING_DIRECTORY must fail cleanly even if profile_model exists.
        empty_override = self.home / "empty-override"
        empty_override.mkdir()
        with patch.dict(os.environ, {"ELLIE_EMBEDDING_DIRECTORY": str(empty_override)}):
            res = self.run_setup("semantic", "off")
            self.assertEqual(res.status, 1)
            self.assertIn("embedding directory override is missing", res.text)

    def test_empty_custom_endpoint_and_auto_main_model_rejected(self):
        # Empty unnamed custom endpoint is not offered as "main" and rejected if picked.
        self.models.route.return_value = SimpleNamespace(
            provider="custom", model="fixture", base_url=""
        )
        self.models.providers.return_value = [
            SimpleNamespace(id="custom", label="Custom", base_url="", sign_in=False)
        ]
        seen_choices = []

        def record_choose(title, choices, **kw):
            if title.startswith("Which model"):
                seen_choices.extend(c.value for c in choices)
                return "picker"
            if "provider" in title:
                return "custom"
            return "fixture"

        self.ctx.ui.choose.side_effect = record_choose
        res = wizard.setup(self.ctx, {})
        self.assertNotIn("main", seen_choices)
        self.assertEqual(res.status, 1)
        self.assertIn("Custom endpoint URL is missing", res.text)
        # Also rejected by validate_settings if written manually to curation.json.
        with self.assertRaises(ValueError):
            curator.validate_settings(
                {
                    "enabled": True,
                    "provider": "hermes",
                    "target": "custom",
                    "model": "fixture",
                    "source": "main",
                    "endpoint_id": hashlib.sha256(b"").hexdigest(),
                }
            )

        # main.model == "auto" must not be offered as "main".
        self.models.route.return_value = SimpleNamespace(
            provider="provider-one", model="auto", base_url="https://example.invalid/v1"
        )
        seen_choices.clear()

        def choose_off(title, choices, **kw):
            if title.startswith("Which model"):
                seen_choices.extend(c.value for c in choices)
                return "off"
            return "keyword"

        self.ctx.ui.choose.side_effect = choose_off
        self.assertIn("Saved", wizard.setup(self.ctx, {}))
        self.assertNotIn("main", seen_choices)

    def test_oauth_disclosure_aux_override_and_cli_prefix(self):
        self.ctx.services.cli_prefix = "hermes -p sandbox"
        self.profile.write_text(
            "memory:\n  provider: other\nauxiliary:\n  ellie_curator:\n    provider: openrouter\n",
            encoding="utf-8",
        )
        self.models.route.return_value = SimpleNamespace(
            provider="openai-codex", model="gpt-5-codex", base_url=""
        )
        self.models.providers.return_value = [
            SimpleNamespace(
                id="openai-codex",
                label="OpenAI Codex",
                base_url="",
                sign_in=True,
            )
        ]
        saved_msg = self.run_setup("keyword", "main")
        self.assertIn("hermes -p sandbox memory setup ellie", saved_msg)
        echoed = self.echoed_text()
        self.assertIn("managed by Hermes sign-in", echoed)
        self.assertIn("hermes -p sandbox ellie setup", echoed)
        self.assertIn("auxiliary.ellie_curator override", echoed)

        st_unselected = wizard.status(self.ctx, {})
        self.assertEqual(st_unselected.status, 1)
        self.assertIn("hermes -p sandbox memory setup ellie", st_unselected.text)

        self.profile.write_text(
            "memory:\n  provider: ellie\nauxiliary:\n  ellie_curator:\n    provider: openrouter\n",
            encoding="utf-8",
        )
        st_selected = wizard.status(self.ctx, {})
        self.assertEqual(st_selected.status, 1)
        self.assertIn("auxiliary.ellie_curator", st_selected.text)

    def test_lean_install_without_pyyaml_uses_ruamel(self):
        with patch.dict(sys.modules, {"yaml": None}):
            self.assertTrue(wizard._selected_memory(self.home))
            self.profile.write_text("memory:\n  provider: other\n", encoding="utf-8")
            self.assertFalse(wizard._selected_memory(self.home))

    def test_route_mismatch_missing_creds_and_deactivation_preserve_queue_retries(self):
        self.run_setup("keyword", "main")
        cfg = curator.settings(self.directory)
        cfg["idle_seconds"] = 1
        self.path.write_text(json.dumps(cfg), encoding="utf-8")
        worker = wizard.HostCurator(self.ctx.services, cfg, wizard.TASK_NAME)
        self.addCleanup(worker.close)
        route = self.models.route.return_value

        # Endpoint change pauses with RoutePausedError.
        route.base_url = "https://moved.invalid/v1"
        with self.assertRaises(curator.RoutePausedError):
            worker.complete([])
        self.assertEqual(wizard.status(self.ctx, {}).status, 1)
        route.base_url = "https://example.invalid/v1"

        # Missing credentials on main provider also pauses before calling llm.complete.
        saved_providers = self.models.providers.return_value
        self.models.providers.return_value = []
        with self.assertRaises(curator.RoutePausedError):
            worker.complete([])
        self.assertEqual(wizard.status(self.ctx, {}).status, 1)
        self.models.providers.return_value = saved_providers

        # Memory provider switch, profile mismatch, and disabling curation all pause cleanly.
        self.profile.write_text("memory:\n  provider: other\n", encoding="utf-8")
        with self.assertRaises(curator.RoutePausedError):
            worker.complete([])
        self.profile.write_text("memory:\n  provider: ellie\n", encoding="utf-8")
        self.ctx.services.profile_home = self.home / "other"
        with self.assertRaises(curator.RoutePausedError):
            worker.complete([])
        self.ctx.services.profile_home = self.home

        # Verify Curator._run() does NOT claim or burn attempts when check_ready() raises RoutePausedError.
        with Engine(self.home) as eng:
            eng.call(
                "capture",
                session="s1",
                user="I prefer dark roast coffee.",
                assistant="Noted.",
                notes=[],
                sources=[],
                generation=0,
                curate=True,
                route=curator.route_id(cfg),
            )
        route.model = "switched-model"
        with Engine(self.home) as eng:
            c = curator.Curator(eng, cfg, llm=worker.complete, ready=worker.check_ready)
            c.due = 0
            c.wake.set()
            try:
                import time

                time.sleep(0.25)
            finally:
                c.close()
        with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
            rows = db.execute("SELECT attempts, retry, lease FROM queue").fetchall()
        self.assertEqual(rows, [(0, 0, None)])

        route.model = "main-model"
        self.run_setup("keyword", "off")
        with self.assertRaises(curator.RoutePausedError):
            worker.complete([])
        self.ctx.services.llm.complete.assert_not_called()

    def test_single_static_auxiliary_task_resets_across_reloads(self):
        from hermes_sdk import Plugin

        plug = Plugin()
        wizard.register_wizard(plug)
        aux_items = [e for e in plug.extensions if e.name == wizard.TASK_NAME]
        self.assertEqual(len(aux_items), 1)
        self.assertEqual(aux_items[0].defaults["provider"], "auto")

        cleanups = []
        setup_ctx = SimpleNamespace(
            services=self.ctx.services,
            on_cleanup=cleanups.append,
        )
        # Route 1 activation updates the single task's defaults.
        self.run_setup("keyword", "main")
        plug.initializer(setup_ctx)
        self.assertEqual(
            [e.name for e in plug.extensions if e.name.startswith("ellie_curator")],
            [wizard.TASK_NAME],
        )
        self.assertEqual(aux_items[0].defaults["provider"], "provider-one")
        self.assertEqual(aux_items[0].defaults["model"], "main-model")

        # Reload after switching to Route 2 replaces defaults without adding a second task.
        for cb in cleanups:
            cb()
        cleanups.clear()
        self.ctx.ui.ask.return_value = "other-model"
        self.run_setup("keyword", "picker", "provider-two", "__manual__")
        plug.initializer(setup_ctx)
        self.assertEqual(
            [e.name for e in plug.extensions if e.name.startswith("ellie_curator")],
            [wizard.TASK_NAME],
        )
        self.assertEqual(aux_items[0].defaults["provider"], "provider-two")
        self.assertEqual(aux_items[0].defaults["model"], "other-model")

        # Reload after disabling curation resets defaults cleanly.
        for cb in cleanups:
            cb()
        cleanups.clear()
        self.run_setup("keyword", "off")
        plug.initializer(setup_ctx)
        self.assertEqual(aux_items[0].defaults["provider"], "auto")
        self.assertEqual(aux_items[0].defaults["model"], "")
        self.assertNotIn("base_url", aux_items[0].defaults)

    def test_queue_and_fact_isolation(self):
        self.run_setup("keyword", "main")
        first = curator.settings(self.directory)
        route = curator.route_id(first)
        other = curator.route_id({**first, "model": "another"})
        self.assertNotEqual(route, other)
        with Engine(self.home) as engine:
            for ix, scope in enumerate(["", route, other]):
                text = f"My preferred testing number is {ix}."
                engine.call(
                    "capture",
                    user=text,
                    assistant="Fine.",
                    session=f"s{ix}",
                    route=scope,
                    generation=0,
                    curate=bool(scope),
                    notes=[
                        {"key": f"number_{ix}", "kind": "preference", "quote": text}
                    ],
                )
            self.assertEqual(len(engine.call("facts")), 3)
            batch = engine.call("claim", route=other)
            self.assertEqual([f["key"] for f in batch["current"]], ["number_2"])
            self.assertNotIn("number is 1", str(batch["messages"]))
            engine.call("release", token=batch["token"], failed=False)
            batch = engine.call("claim", route=route)
            self.assertEqual([f["key"] for f in batch["current"]], ["number_1"])
            self.assertNotIn("number is 2", str(batch["messages"]))

    def test_aux_override_pauses_curation_and_resumes_when_removed(self):
        import time

        self.run_setup("keyword", "main")
        cfg = curator.settings(self.directory)
        cfg["idle_seconds"] = 1
        self.path.write_text(json.dumps(cfg), encoding="utf-8")
        with Engine(self.home) as eng:
            eng.call(
                "capture",
                session="s1",
                user="I prefer oolong tea in winter.",
                assistant="Noted.",
                notes=[],
                sources=[],
                generation=0,
                curate=True,
                route=curator.route_id(cfg),
            )
        worker = wizard.HostCurator(self.ctx.services, cfg, wizard.TASK_NAME)
        self.addCleanup(worker.close)

        # Adding any routing override (provider/model/base_url/fallback_chain/provider:auto) pauses cleanly.
        for override_yaml in (
            "memory:\n  provider: ellie\nauxiliary:\n  ellie_curator:\n    provider: custom\n    base_url: http://127.0.0.1:9999/alt/v1\n    model: other\n",
            "memory:\n  provider: ellie\nauxiliary:\n  ellie_curator:\n    provider: auto\n",
            "memory:\n  provider: ellie\nauxiliary:\n  ellie_curator:\n    fallback_chain:\n      - provider: openrouter\n",
        ):
            self.profile.write_text(override_yaml, encoding="utf-8")
            st = wizard.status(self.ctx, {})
            self.assertEqual(getattr(st, "status", 0), 1)
            self.assertIn("auxiliary.ellie_curator", getattr(st, "text", str(st)))
            with self.assertRaises(curator.RoutePausedError):
                worker.check_ready()
            with self.assertRaises(curator.RoutePausedError):
                worker.complete([])

        # Worker loop must not claim or burn attempts while override is active.
        with Engine(self.home) as eng:
            c = curator.Curator(eng, cfg, llm=worker.complete, ready=worker.check_ready)
            c.due = 0
            c.wake.set()
            try:
                time.sleep(0.25)
            finally:
                c.close()
        self.ctx.services.llm.complete.assert_not_called()
        with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
            self.assertEqual(
                db.execute("SELECT attempts, retry, lease FROM queue").fetchall(),
                [(0, 0, None)],
            )

        # Non-routing overrides (timeout or independent reasoning_effort) do not pause curation.
        for ok_yaml in (
            "memory:\n  provider: ellie\nauxiliary:\n  ellie_curator:\n    timeout: 60\n",
            "memory:\n  provider: ellie\nagent:\n  reasoning_effort: max\nauxiliary:\n  ellie_curator:\n    reasoning_effort: low\n",
        ):
            self.profile.write_text(ok_yaml, encoding="utf-8")
            worker.check_ready()
            self.assertIsInstance(wizard.status(self.ctx, {}), str)

        # Removing the override resumes cleanly.
        self.profile.write_text("memory:\n  provider: ellie\n", encoding="utf-8")
        worker.check_ready()
        self.assertIsInstance(wizard.status(self.ctx, {}), str)

    def test_provider_aliases_moa_exclusion_and_local_server_base_url(self):
        from hermes_sdk import Plugin

        alias_map = {
            "openai": "openai",
            "claude": "anthropic",
            "glm": "zai",
            "ollama": "custom",
            "lmstudio": "lmstudio",
        }
        self.models.normalize_provider.side_effect = lambda name: alias_map.get(
            name.strip().lower(), name.strip().lower()
        )

        # 1. Alias "openai" canonicalizes to "openai-api" and confirms against "openai" main route.
        self.models.route.return_value = SimpleNamespace(
            provider="openai", model="gpt-5-mini", base_url="https://api.openai.com/v1"
        )
        self.models.providers.return_value = [
            SimpleNamespace(id="openai-api", label="OpenAI API", base_url="", sign_in=False)
        ]
        self.assertIn("Saved", self.run_setup("keyword", "main"))
        saved = curator.settings(self.directory)
        self.assertEqual(saved["target"], "openai-api")
        self.assertIsInstance(wizard.status(self.ctx, {}), str)

        # 2. Virtual "moa" is excluded from "main" mode; picker remains offered.
        self.models.route.return_value = SimpleNamespace(
            provider="moa", model="moa-default", base_url=""
        )
        seen_modes = []

        def pick_off(title, choices, **kw):
            if title.startswith("Which model"):
                seen_modes.extend(c.value for c in choices)
                return "off"
            return "keyword"

        self.ctx.ui.choose.side_effect = pick_off
        wizard.setup(self.ctx, {})
        self.assertNotIn("main", seen_modes)
        self.assertIn("picker", seen_modes)

        # 3. Local server alias (ollama / custom-URL lmstudio) forwards base_url in activate().
        for prov, url in (
            ("ollama", "http://127.0.0.1:11434/v1"),
            ("lmstudio", "http://127.0.0.1:5678/v1"),
        ):
            self.models.route.return_value = SimpleNamespace(
                provider=prov, model="local-model", base_url=url
            )
            self.models.providers.return_value = []
            self.assertIn("Saved", self.run_setup("keyword", "main"))
            plug = Plugin()
            wizard.register_wizard(plug)
            cleanups = []
            plug.initializer(
                SimpleNamespace(services=self.ctx.services, on_cleanup=cleanups.append)
            )
            try:
                task = next(
                    item
                    for item in plug.extensions
                    if getattr(item, "name", None) == wizard.TASK_NAME
                )
                self.assertEqual(task.defaults.get("provider"), prov)
                self.assertEqual(task.defaults.get("base_url"), url)
            finally:
                for cb in cleanups:
                    cb()

    def test_task_trust_denial_pauses_cleanly_without_retry_burn_or_repeated_claims(self):
        import time

        self.assertIn("Saved", self.run_setup("keyword", "main"))
        cfg = curator.settings(self.directory)
        cfg["idle_seconds"] = 1
        self.path.write_text(json.dumps(cfg), encoding="utf-8")

        class PluginLlmTrustError(PermissionError):
            pass

        class FakeHostTrustError(RuntimeError):
            type_name = "PluginLlmTrustError"

        for label, err in (
            (
                "in_process",
                PluginLlmTrustError(
                    "Plugin 'ellie' cannot route through auxiliary task 'ellie_curator' secret-leak-check"
                ),
            ),
            ("host", FakeHostTrustError("remote PluginLlmTrustError secret-leak-check")),
        ):
            with self.subTest(label=label):
                with Engine(self.home) as eng:
                    eng.call("forget-all")
                    eng.call(
                        "capture",
                        session=f"trust-{label}",
                        user="I prefer dark roast coffee.",
                        assistant="Noted.",
                        notes=[],
                        sources=[],
                        generation=eng.call("meta")["generation"],
                        curate=True,
                        route=curator.route_id(cfg),
                    )
                self.ctx.services.llm.complete.reset_mock()
                self.ctx.services.llm.complete.side_effect = err
                worker = wizard.HostCurator(self.ctx.services, cfg, wizard.TASK_NAME)
                self.addCleanup(worker.close)
                with self.assertLogs("ellie.curator", level="WARNING") as logs:
                    worker.notify()
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline and self.ctx.services.llm.complete.call_count < 1:
                        time.sleep(0.05)
                    time.sleep(0.25)
                    # A subsequent turn notification in the same broken activation must not
                    # re-claim or re-invoke the denied task.
                    worker.notify()
                    time.sleep(0.25)
                self.assertEqual(self.ctx.services.llm.complete.call_count, 1)
                self.assertIsNone(worker._call_context)
                self.assertIsNotNone(worker._trust_denied)
                with self.assertRaises(curator.RoutePausedError) as cm:
                    worker.check_ready()
                self.assertIn("Hermes denied auxiliary task ellie_curator", str(cm.exception))
                self.assertNotIn("secret-leak-check", str(cm.exception))
                self.assertNotIn("secret-leak-check", "\n".join(logs.output))
                with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
                    self.assertEqual(
                        db.execute("SELECT attempts, retry, lease FROM queue").fetchall(),
                        [(0, 0, None)],
                    )
                worker.close()

    def test_prior_idle_callback_preserves_next_turn_context(self):
        import contextvars
        import threading

        self.assertIn("Saved", self.run_setup("keyword", "main"))
        cfg = curator.settings(self.directory)
        cfg["idle_seconds"] = 1
        self.path.write_text(json.dumps(cfg), encoding="utf-8")
        tag = contextvars.ContextVar("turn", default="unbound")
        seen = []
        parked = threading.Event()
        resume = threading.Event()
        drained = threading.Event()

        def complete(messages, **kwargs):
            seen.append(tag.get())
            return json.dumps({"facts": [], "episode": []})

        self.ctx.services.llm.complete.side_effect = complete
        host = wizard.HostCurator(self.ctx.services, cfg, wizard.TASK_NAME)
        self.addCleanup(host.close)
        self.addCleanup(resume.set)
        release = host._release_call_context

        def delayed_release():
            if not parked.is_set():
                parked.set()
                resume.wait(8)
                release()
            else:
                release()
                drained.set()

        with patch.object(host, "_release_call_context", delayed_release):
            for session in ("first", "second"):
                with Engine(self.home) as eng:
                    eng.call(
                        "capture",
                        session=session,
                        user="I like woodworking.",
                        assistant="OK",
                        notes=[],
                        sources=[],
                        generation=0,
                        curate=True,
                        route=curator.route_id(cfg),
                    )
                token = tag.set(session)
                try:
                    host.notify()
                finally:
                    tag.reset(token)
                if session == "first":
                    self.assertTrue(parked.wait(6))
                else:
                    resume.set()
            self.assertTrue(drained.wait(6))
        self.assertEqual(seen, ["first", "second"])
        self.assertIsNone(host._call_context)
        with self.assertRaises(curator.RoutePausedError):
            host.complete([])
        self.assertEqual(len(seen), 2)

    def test_host_curator_refreshes_turn_context_and_releases_when_idle(self):
        import contextvars
        import time

        self.assertIn("Saved", self.run_setup("keyword", "main"))
        cfg = curator.settings(self.directory)
        cfg["idle_seconds"] = 1
        self.path.write_text(json.dumps(cfg), encoding="utf-8")

        tag_var = contextvars.ContextVar("ellie_test_turn_tag", default="none")
        seen_tags = []

        def fake_complete(messages, **kwargs):
            seen_tags.append(tag_var.get())
            return json.dumps({"facts": [], "episode": []})

        self.ctx.services.llm.complete.side_effect = fake_complete
        worker = wizard.HostCurator(self.ctx.services, cfg, wizard.TASK_NAME)
        self.addCleanup(worker.close)

        with Engine(self.home) as eng:
            eng.call(
                "capture",
                session="ctx-s1",
                user="I enjoy woodworking.",
                assistant="Great.",
                notes=[],
                sources=[],
                generation=0,
                curate=True,
                route=curator.route_id(cfg),
            )

        tok1 = tag_var.set("turn-1")
        try:
            worker.notify()
        finally:
            tag_var.reset(tok1)
        # Originating turn context already exited (tag_var back to "none").
        self.assertEqual(tag_var.get(), "none")

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and (len(seen_tags) < 1 or worker._call_context is not None):
            time.sleep(0.05)
        self.assertEqual(seen_tags, ["turn-1"])
        # Once queue drains to empty, the captured turn context is released.
        self.assertIsNone(worker._call_context)

        # Turn 2 with a refreshed context value must run with "turn-2", not frozen "turn-1".
        with Engine(self.home) as eng:
            eng.call(
                "capture",
                session="ctx-s2",
                user="I enjoy sailing.",
                assistant="Nice.",
                notes=[],
                sources=[],
                generation=0,
                curate=True,
                route=curator.route_id(cfg),
            )
        tok2 = tag_var.set("turn-2")
        try:
            worker.notify()
        finally:
            tag_var.reset(tok2)

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and (len(seen_tags) < 2 or worker._call_context is not None):
            time.sleep(0.05)
        self.assertEqual(seen_tags, ["turn-1", "turn-2"])
        self.assertIsNone(worker._call_context)
        worker.close()

    def test_custom_credential_removal_rotation_and_keyless_local_server(self):
        # 1. Unnamed custom with model.api_key: rotation passes, removal pauses, restore resumes.
        self.profile.write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "model": {
                        "provider": "custom",
                        "default": "fixture",
                        "base_url": "http://127.0.0.1:4321/v1",
                        "api_key": "secret-one",
                    },
                }
            ),
            encoding="utf-8",
        )
        self.models.route.return_value = SimpleNamespace(
            provider="custom", model="fixture", base_url="http://127.0.0.1:4321/v1"
        )
        self.assertIn("Saved", self.run_setup("keyword", "main"))
        raw = self.path.read_text(encoding="utf-8")
        self.assertNotIn("secret-one", raw)
        cfg = curator.settings(self.directory)
        self.assertIs(cfg.get("auth_expected"), True)
        worker = wizard.HostCurator(self.ctx.services, cfg, wizard.TASK_NAME)
        self.addCleanup(worker.close)
        worker.check_ready()

        # Rotate key -> still ready.
        self.profile.write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "model": {
                        "provider": "custom",
                        "default": "fixture",
                        "base_url": "http://127.0.0.1:4321/v1",
                        "api_key": "secret-two",
                    },
                }
            ),
            encoding="utf-8",
        )
        worker.check_ready()
        self.assertIsInstance(wizard.status(self.ctx, {}), str)

        # Remove key -> pauses cleanly without claiming/sending.
        self.profile.write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "model": {
                        "provider": "custom",
                        "default": "fixture",
                        "base_url": "http://127.0.0.1:4321/v1",
                    },
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaises(curator.RoutePausedError):
            worker.check_ready()
        st_missing = wizard.status(self.ctx, {})
        self.assertEqual(getattr(st_missing, "status", 0), 1)
        self.assertNotIn("secret-", getattr(st_missing, "text", str(st_missing)))

        # 2. Named custom provider with api_key removed -> pauses cleanly.
        self.profile.write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "custom_providers": [
                        {
                            "name": "LabFixture",
                            "base_url": "http://127.0.0.1:4321/alt/v1",
                            "api_key": "named-secret",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        self.models.providers.return_value = [
            SimpleNamespace(
                id="custom:labfixture",
                label="LabFixture",
                base_url="http://127.0.0.1:4321/alt/v1",
                custom=True,
                sign_in=False,
            )
        ]
        self.models.models.return_value = ["alt-model"]
        self.assertIn(
            "Saved", self.run_setup("keyword", "picker", "custom:labfixture", "alt-model")
        )
        named_cfg = curator.settings(self.directory)
        self.assertIs(named_cfg.get("auth_expected"), True)
        self.assertNotIn("named-secret", self.path.read_text(encoding="utf-8"))
        named_worker = wizard.HostCurator(self.ctx.services, named_cfg, wizard.TASK_NAME)
        self.addCleanup(named_worker.close)
        named_worker.check_ready()
        self.profile.write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "custom_providers": [
                        {
                            "name": "LabFixture",
                            "base_url": "http://127.0.0.1:4321/alt/v1",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaises(curator.RoutePausedError):
            named_worker.check_ready()
        self.assertEqual(getattr(wizard.status(self.ctx, {}), "status", 0), 1)

        # 3. Deliberately keyless custom local server stays working and discloses keyless mode.
        self.ctx.echo.reset_mock()
        self.profile.write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "model": {
                        "provider": "custom",
                        "default": "local-llama",
                        "base_url": "http://127.0.0.1:11434/v1",
                    },
                }
            ),
            encoding="utf-8",
        )
        self.models.route.return_value = SimpleNamespace(
            provider="custom", model="local-llama", base_url="http://127.0.0.1:11434/v1"
        )
        self.assertIn("Saved", self.run_setup("keyword", "main"))
        keyless_cfg = curator.settings(self.directory)
        self.assertIs(keyless_cfg.get("auth_expected"), False)
        self.assertIn("without authentication", self.echoed_text().lower())
        keyless_worker = wizard.HostCurator(
            self.ctx.services, keyless_cfg, wizard.TASK_NAME
        )
        self.addCleanup(keyless_worker.close)
        keyless_worker.check_ready()
        st_keyless = wizard.status(self.ctx, {})
        self.assertIsInstance(st_keyless, str)
        self.assertIn("keyless", st_keyless.lower())

    def test_rule11_no_dotenv_or_auth_json_reads_and_sdk_secrets_for_opencode_go(self):
        # Plant .env and auth.json files and verify neither wizard nor curator reads them.
        (self.home / ".env").write_text(
            'ELLIE_OPENCODE_GO_API_KEY="dotenv-must-not-be-read"\n'
            'OPENCODE_GO_API_KEY="dotenv-must-not-be-read"\n',
            encoding="utf-8",
        )
        (self.home / "auth.json").write_text(
            json.dumps(
                {
                    "credential_pool": {
                        "custom": [{"access_token": "auth-json-must-not-be-read"}]
                    }
                }
            ),
            encoding="utf-8",
        )
        # Even with auth.json present, custom_credential_status inspects only config.yaml.
        self.profile.write_text(
            json.dumps(
                {
                    "memory": {"provider": "ellie"},
                    "model": {
                        "provider": "custom",
                        "default": "local-llama",
                        "base_url": "http://127.0.0.1:11434/v1",
                    },
                }
            ),
            encoding="utf-8",
        )
        self.assertEqual(
            wizard._custom_credential_status(
                self.home, "custom", "http://127.0.0.1:11434/v1"
            ),
            (False, False),
        )
        # With routed profile (HERMES_HOME != self.home), .env is ignored when secrets is None.
        cfg_go = {"enabled": True, "provider": "opencode-go", "model": "deepseek-v4.1-flash"}
        with patch.dict(os.environ, {"HERMES_HOME": str(self.home / "other-profile")}):
            self.assertIsNone(curator.resolve_api_key(cfg_go, hermes_home=self.home))

            # Through public SDK Services.secrets, setup, status, and activate work cleanly.
            stored = {"ELLIE_OPENCODE_GO_API_KEY": "sdk-scoped-key"}
            self.ctx.services.secrets = SimpleNamespace(get=stored.get)
            self.ctx.ui.ask.side_effect = ["deepseek-v4.1-flash"]
            self.assertIn("Saved", self.run_setup("keyword", "opencode-go"))
            self.assertNotIn("sdk-scoped-key", self.path.read_text(encoding="utf-8"))
            st = wizard.status(self.ctx, {})
            self.assertIsInstance(st, str)
            self.assertIn("opencode-go / deepseek-v4.1-flash", st)

            # Removing the scoped secret from Services.secrets pauses status & check_ready.
            stored.clear()
            st_missing = wizard.status(self.ctx, {})
            self.assertEqual(getattr(st_missing, "status", 0), 1)

            # Restoring secret lets activate() bind an SDK-backed opencode-go HostCurator.
            stored["OPENCODE_GO_API_KEY"] = "sdk-scoped-key-2"
            from hermes_sdk import Plugin

            plug = Plugin()
            wizard.register_wizard(plug)
            cleanups = []
            plug.initializer(
                SimpleNamespace(services=self.ctx.services, on_cleanup=cleanups.append)
            )
            self.assertEqual(len(cleanups), 1)
            for cb in cleanups:
                cb()

    def test_opencode_go_sdk_only_queueing_activity_markers_and_single_consumer(self):
        import threading
        import time

        from hermes_sdk import Plugin

        from ellie import EllieMemory

        # Credential exists ONLY in Services.secrets; also test that a competing
        # os.environ key never creates a second consumer or leaks across profiles.
        stored_a = {"OPENCODE_GO_API_KEY": "sdk-only-profile-a"}
        self.ctx.services.secrets = SimpleNamespace(get=stored_a.get)
        self.ctx.ui.ask.side_effect = ["deepseek-v4.1-flash"]
        self.assertIn("Saved", self.run_setup("keyword", "opencode-go"))
        cfg = curator.settings(self.directory)
        cfg["idle_seconds"] = 1
        self.path.write_text(json.dumps(cfg), encoding="utf-8")

        plug = Plugin()
        wizard.register_wizard(plug)
        cleanups = []
        plug.initializer(
            SimpleNamespace(services=self.ctx.services, on_cleanup=cleanups.append)
        )
        self.addCleanup(lambda: [cb() for cb in cleanups])
        self.assertEqual(len(cleanups), 1)
        turn_end_hooks = [
            sub.callback
            for sub in plug.subscriptions
            if getattr(getattr(sub, "hook", None), "name", None) == "on_session_end"
        ]
        self.assertEqual(len(turn_end_hooks), 1)

        sample = "I prefer cobalt blue teapots."
        seen_keys = []
        done = threading.Event()

        def fake_complete(config, batch, *, api_key=None, **kwargs):
            seen_keys.append(api_key)
            user_msg = next(m for m in batch["messages"] if m["role"] == "user")
            done.set()
            return {
                "facts": [
                    {
                        "key": "teapot_color",
                        "kind": "preference",
                        "importance": 0.9,
                        "confidence": 0.98,
                        "ttlDays": 0,
                        "sources": [{"messageId": user_msg["id"], "quote": sample}],
                    }
                ],
                "episode": [],
            }

        # Phase 1: os.environ has NO OpenCode Go keys at all (SDK-only Services.secrets).
        with (
            patch.dict(os.environ, {"HERMES_HOME": str(self.home)}, clear=False),
            patch.object(curator, "complete", side_effect=fake_complete),
        ):
            os.environ.pop("OPENCODE_GO_API_KEY", None)
            os.environ.pop("ELLIE_OPENCODE_GO_API_KEY", None)
            p = EllieMemory()
            self.addCleanup(p.shutdown)
            p.initialize("sdk-only-s1", platform="cli", hermes_home=str(self.home))
            # EllieMemory is producer/marker-only for opencode-go (no thread, stop unset).
            self.assertIsNotNone(p.curator)
            self.assertIsNone(p.curator.thread)
            self.assertFalse(p.curator.stop.is_set())

            # Foreground turn sets SQLite activity marker (blocking claim while active).
            p.on_turn_start(1, sample)
            with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
                self.assertEqual(
                    db.execute("SELECT count(*) FROM active_turns").fetchone(), (1,)
                )
            self.assertTrue(p.engine.call("claim", route="opencode-go").get("busy"))

            # sync_turn captures, queues under opencode-go, and clears foreground activity.
            p.sync_turn(sample, "Noted.", session_id="sdk-only-s1")
            with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
                self.assertEqual(
                    db.execute("SELECT count(*) FROM active_turns").fetchone(), (0,)
                )
                self.assertEqual(
                    db.execute("SELECT route, attempts FROM queue").fetchall(),
                    [("opencode-go", 0)],
                )

            # Single SDK-backed HostCurator consumes the queued turn with Services.secrets.
            turn_end_hooks[0](
                SimpleNamespace(services=self.ctx.services),
                SimpleNamespace(platform="cli"),
            )
            self.assertTrue(done.wait(5))
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
                    if db.execute("SELECT count(*) FROM queue").fetchone()[0] == 0:
                        break
                time.sleep(0.05)
            with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
                self.assertEqual(
                    db.execute("SELECT text FROM facts WHERE state='active'").fetchall(),
                    [(sample,)],
                )
                self.assertEqual(
                    db.execute("SELECT count(*) FROM queue").fetchone(), (0,)
                )
            self.assertEqual(seen_keys, ["sdk-only-profile-a"])

            # Shutdown clears an un-synced foreground activity marker on opencode-go too.
            p.on_turn_start(2, "Interrupted turn.")
            with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
                self.assertEqual(
                    db.execute("SELECT count(*) FROM active_turns").fetchone(), (1,)
                )
            p.shutdown()
            with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
                self.assertEqual(
                    db.execute("SELECT count(*) FROM active_turns").fetchone(), (0,)
                )

        # Phase 2: Even with competing os.environ keys set, EllieMemory spawns no
        # second consumer and Profile B (without Services.secrets) makes zero calls.
        with (
            patch.dict(
                os.environ,
                {
                    "HERMES_HOME": str(self.home),
                    "OPENCODE_GO_API_KEY": "env-decoy-must-never-be-used",
                    "ELLIE_OPENCODE_GO_API_KEY": "env-decoy-must-never-be-used",
                },
            ),
            patch.object(curator, "complete", side_effect=fake_complete),
        ):
            p_env = EllieMemory()
            self.addCleanup(p_env.shutdown)
            p_env.initialize("sdk-only-env", platform="cli", hermes_home=str(self.home))
            self.assertIsNone(p_env.curator.thread)
            self.assertFalse(p_env.curator.stop.is_set())
            p_env.shutdown()

            other_home = self.home / "profile-b"
            other_dir = other_home / "plugin-data" / "ellie"
            other_dir.mkdir(parents=True)
            (other_home / "config.yaml").write_text(
                "memory:\n  provider: ellie\n", encoding="utf-8"
            )
            (other_dir / "curation.json").write_text(json.dumps(cfg), encoding="utf-8")
            srv_b = SimpleNamespace(
                profile_home=other_home, secrets=SimpleNamespace(get=lambda _n: None)
            )
            host_b = wizard.HostCurator(srv_b, cfg, None)
            self.addCleanup(host_b.close)
            pb = EllieMemory()
            self.addCleanup(pb.shutdown)
            pb.initialize("sdk-only-b", platform="cli", hermes_home=str(other_home))
            pb.on_turn_start(1, "Profile B secret note.")
            pb.sync_turn("Profile B secret note.", "OK", session_id="sdk-only-b")
            host_b.notify()
            time.sleep(1.5)
            self.assertEqual(seen_keys, ["sdk-only-profile-a"])
            with closing(sqlite3.connect(other_dir / "ellie.sqlite3")) as db:
                self.assertEqual(
                    db.execute("SELECT attempts, retry, lease FROM queue").fetchall(),
                    [(0, 0, None)],
                )

    def test_opencode_go_credential_rotation_removal_midflight_and_restoration(self):
        import threading
        import time

        cfg = {
            "enabled": True,
            "provider": "opencode-go",
            "model": "deepseek-v4.1-flash",
            "semantic": False,
            "idle_seconds": 1,
        }
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(cfg), encoding="utf-8")

        stored = {"OPENCODE_GO_API_KEY": "key-v1"}
        srv = SimpleNamespace(
            profile_home=self.home, secrets=SimpleNamespace(get=stored.get)
        )
        host = wizard.HostCurator(srv, cfg, None, api_key="key-v1")
        self.addCleanup(host.close)

        calls = []
        entered = threading.Event()
        release = threading.Event()
        block_next = [False]
        turn_done = threading.Event()

        def fake_complete(config, batch, *, api_key=None, **kwargs):
            calls.append((api_key, host.api_key))
            if block_next[0]:
                block_next[0] = False
                entered.set()
                release.wait(5)
            user_msg = next(m for m in batch["messages"] if m["role"] == "user")
            text = user_msg["excerpts"][0]
            key_name = f"fact_{user_msg['id']}"
            turn_done.set()
            return {
                "facts": [
                    {
                        "key": key_name,
                        "kind": "preference",
                        "importance": 0.9,
                        "confidence": 0.98,
                        "ttlDays": 0,
                        "sources": [{"messageId": user_msg["id"], "quote": text}],
                    }
                ],
                "episode": [],
            }

        def enqueue(session, text):
            host.worker.engine.call(
                "capture",
                session=session,
                user=text,
                assistant="Noted.",
                notes=[],
                sources=[],
                generation=0,
                curate=True,
                route="opencode-go",
            )

        def wait_facts(expected):
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
                    if (
                        db.execute(
                            "SELECT count(*) FROM facts WHERE state='active'"
                        ).fetchone()[0]
                        == expected
                        and db.execute("SELECT count(*) FROM queue").fetchone()[0] == 0
                    ):
                        return True
                time.sleep(0.05)
            return False

        with patch.object(curator, "complete", side_effect=fake_complete):
            # 1. Start worker with key-v1, rotate to key-v2 BEFORE first completion.
            host.notify()
            enqueue("r1", "I collect ceramic bowls.")
            stored["OPENCODE_GO_API_KEY"] = "key-v2"
            self.assertTrue(wait_facts(1))
            self.assertEqual(calls, [("key-v2", "key-v2")])

            # 2. Dedicated ELLIE_OPENCODE_GO_API_KEY overrides OPENCODE_GO_API_KEY live.
            stored["ELLIE_OPENCODE_GO_API_KEY"] = "dedicated-v3"
            enqueue("r2", "I collect cedar flutes.")
            host.notify()
            self.assertTrue(wait_facts(2))
            self.assertEqual(calls[-1], ("dedicated-v3", "dedicated-v3"))

            # 3. Remove all keys -> pauses without network calls or retry burn.
            stored.clear()
            enqueue("r3", "I collect brass compasses.")
            host.notify()
            time.sleep(1.5)
            self.assertEqual(len(calls), 2)
            self.assertIsNone(host.api_key)
            with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
                self.assertEqual(
                    db.execute("SELECT attempts, retry, lease FROM queue").fetchall(),
                    [(0, 0, None)],
                )

            # 4. Restore key -> resumes cleanly and commits queued turn with new key.
            stored["OPENCODE_GO_API_KEY"] = "restored-v4"
            host.notify()
            self.assertTrue(wait_facts(3))
            self.assertEqual(calls[-1], ("restored-v4", "restored-v4"))

            # 5. Mid-flight key removal -> late response discarded, 0 retry burn.
            block_next[0] = True
            entered.clear()
            release.clear()
            enqueue("r4", "I collect linen notebooks.")
            host.notify()
            self.assertTrue(entered.wait(5))
            stored.clear()
            release.set()
            time.sleep(0.4)
            self.assertIsNone(host.api_key)
            with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
                self.assertEqual(
                    db.execute(
                        "SELECT count(*) FROM facts WHERE state='active'"
                    ).fetchone(),
                    (3,),
                )
                self.assertEqual(
                    db.execute("SELECT attempts, retry, lease FROM queue").fetchall(),
                    [(0, 0, None)],
                )

            # 6. Restore again -> resumes cleanly with latest credential and drains queue.
            stored["OPENCODE_GO_API_KEY"] = "restored-v5"
            host.notify()
            self.assertTrue(wait_facts(4))
            self.assertEqual(calls[-1], ("restored-v5", "restored-v5"))

    def test_localhost_port_and_model_route_isolation_and_legacy_rows(self):
        import threading
        import time
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class CaptureHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                self.server.calls.append((body.get("model"), str(body.get("messages"))))
                encoded = json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": json.dumps({"facts": [], "episode": []})
                                }
                            }
                        ]
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

        with (
            ThreadingHTTPServer(("127.0.0.1", 0), CaptureHandler) as srv_a,
            ThreadingHTTPServer(("127.0.0.1", 0), CaptureHandler) as srv_b,
        ):
            srv_a.calls = []
            srv_b.calls = []
            ta = threading.Thread(target=srv_a.serve_forever, daemon=True)
            tb = threading.Thread(target=srv_b.serve_forever, daemon=True)
            ta.start()
            tb.start()
            try:
                cfg_a = dict(
                    enabled=True,
                    semantic=False,
                    provider="localhost",
                    port=srv_a.server_port,
                    model="model-a",
                    idle_seconds=1,
                )
                cfg_b = dict(
                    enabled=True,
                    semantic=False,
                    provider="localhost",
                    port=srv_b.server_port,
                    model="model-b",
                    idle_seconds=1,
                )
                # Manual config without explicit port defaults to 1234 and validates cleanly.
                manual_default = curator.validate_settings(
                    {"enabled": True, "provider": "localhost", "model": "model-a"}
                )
                self.assertEqual(
                    curator.route_id(manual_default),
                    curator.route_id({**manual_default, "port": 1234}),
                )
                route_a = curator.route_id(cfg_a)
                route_b = curator.route_id(cfg_b)
                self.assertNotEqual(route_a, route_b)
                self.assertNotEqual(route_a, "localhost")
                self.assertNotEqual(route_b, "localhost")
                self.assertNotEqual(
                    route_a, curator.route_id({**cfg_a, "model": "model-other"})
                )

                self.directory.mkdir(parents=True, exist_ok=True)
                with Engine(self.home) as eng:
                    # Historical untagged localhost row + Server A turn + Server A fact + untagged note + Server B turn.
                    eng.call(
                        "capture",
                        session="legacy",
                        user="Legacy localhost queued preference.",
                        assistant="OK",
                        notes=[],
                        sources=[],
                        generation=0,
                        curate=True,
                        route="localhost",
                    )
                    eng.call(
                        "capture",
                        session="sa",
                        user="Server A exclusive preference is cedar.",
                        assistant="OK",
                        notes=[
                            {
                                "key": "wood_a",
                                "kind": "preference",
                                "quote": "Server A exclusive preference is cedar.",
                            }
                        ],
                        sources=[],
                        generation=0,
                        curate=True,
                        route=route_a,
                    )
                    eng.call(
                        "capture",
                        session="untagged",
                        user="Untagged note is maple.",
                        assistant="OK",
                        notes=[
                            {
                                "key": "wood_open",
                                "kind": "preference",
                                "quote": "Untagged note is maple.",
                            }
                        ],
                        sources=[],
                        generation=0,
                        curate=False,
                        route="",
                    )
                    eng.call(
                        "capture",
                        session="sb",
                        user="Server B exclusive preference is birch.",
                        assistant="OK",
                        notes=[],
                        sources=[],
                        generation=0,
                        curate=True,
                        route=route_b,
                    )

                    # Run Server B worker: must ONLY receive Server B's turn (and untagged facts), never Server A or legacy localhost.
                    self.path.write_text(json.dumps(cfg_b), encoding="utf-8")
                    wb = curator.Curator(eng, cfg_b)
                    wb.due = 0
                    wb.wake.set()
                    try:
                        deadline = time.monotonic() + 5
                        while time.monotonic() < deadline and not srv_b.calls:
                            time.sleep(0.05)
                        time.sleep(0.25)
                    finally:
                        wb.close()
                    self.assertEqual(len(srv_b.calls), 1)
                    self.assertEqual(srv_b.calls[0][0], "model-b")
                    self.assertIn("birch", srv_b.calls[0][1])
                    self.assertIn("maple", srv_b.calls[0][1])
                    self.assertNotIn("cedar", srv_b.calls[0][1])
                    self.assertNotIn("Legacy localhost", srv_b.calls[0][1])

                    # Restore Server A: must ONLY receive Server A's turn; legacy localhost stays parked.
                    self.path.write_text(json.dumps(cfg_a), encoding="utf-8")
                    wa = curator.Curator(eng, cfg_a)
                    wa.due = 0
                    wa.wake.set()
                    try:
                        deadline = time.monotonic() + 5
                        while time.monotonic() < deadline and not srv_a.calls:
                            time.sleep(0.05)
                        time.sleep(0.25)
                    finally:
                        wa.close()
                    self.assertEqual(len(srv_a.calls), 1)
                    self.assertEqual(srv_a.calls[0][0], "model-a")
                    self.assertIn("cedar", srv_a.calls[0][1])
                    self.assertNotIn("Legacy localhost", srv_a.calls[0][1])

                with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
                    remaining = db.execute(
                        "SELECT route, attempts FROM queue"
                    ).fetchall()
                self.assertEqual(remaining, [("localhost", 0)])
            finally:
                srv_a.shutdown()
                srv_b.shutdown()
                ta.join(2)
                tb.join(2)

    def test_late_completion_after_deselection_discards_result_without_retry_burn(self):
        import threading
        import time

        self.run_setup("keyword", "main")
        cfg = curator.settings(self.directory)
        cfg["idle_seconds"] = 1
        self.path.write_text(json.dumps(cfg), encoding="utf-8")
        sample = "I prefer cobalt blue teapots."
        with Engine(self.home) as eng:
            eng.call(
                "capture",
                session="s1",
                user=sample,
                assistant="OK",
                notes=[],
                sources=[],
                generation=0,
                curate=True,
                route=curator.route_id(cfg),
            )

        entered = threading.Event()
        release = threading.Event()
        calls = 0

        def slow_llm(messages):
            nonlocal calls
            calls += 1
            if calls == 1:
                entered.set()
                release.wait(5)
            return json.dumps(
                {
                    "facts": [
                        {
                            "key": "teapot",
                            "kind": "preference",
                            "confidence": 0.98,
                            "importance": 0.9,
                            "ttlDays": 0,
                            "sources": [{"messageId": 1, "quote": sample}],
                        }
                    ],
                    "episode": [],
                }
            )

        worker = wizard.HostCurator(self.ctx.services, cfg, wizard.TASK_NAME)
        self.addCleanup(worker.close)
        with Engine(self.home) as eng:
            c = curator.Curator(eng, cfg, llm=slow_llm, ready=worker.check_ready)
            c.due = 0
            c.wake.set()
            try:
                self.assertTrue(entered.wait(5))
                # Deselect Ellie mid-flight WITHOUT closing/unloading the worker.
                self.profile.write_text("memory:\n  provider: other\n", encoding="utf-8")
                release.set()
                time.sleep(0.35)
                with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM facts").fetchone(), (0,))
                    self.assertEqual(
                        db.execute("SELECT attempts, retry, lease FROM queue").fetchall(),
                        [(0, 0, None)],
                    )

                # Restore Ellie and wake: late result was discarded, now clean resumption commits the fact.
                self.profile.write_text("memory:\n  provider: ellie\n", encoding="utf-8")
                c.due = 0
                c.wake.set()
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
                        if db.execute("SELECT count(*) FROM facts").fetchone()[0] == 1:
                            break
                    time.sleep(0.05)
                with closing(sqlite3.connect(self.directory / "ellie.sqlite3")) as db:
                    self.assertEqual(db.execute("SELECT count(*) FROM facts").fetchone(), (1,))
                    self.assertEqual(db.execute("SELECT count(*) FROM queue").fetchone(), (0,))
            finally:
                c.close()

    def test_setup_remembers_verified_profile_when_bundle_has_same_size_damage(self):
        bundled = self.home / "bundle"
        profile = self.directory / "models" / "multilingual-e5-small"
        bundled.mkdir()
        profile.mkdir(parents=True)
        files = []
        for entry in assets.FILES:
            data = entry["Local"].encode()
            files.append(dict(entry, Hash=hashlib.sha256(data).hexdigest(), Size=len(data)))
            (profile / entry["Local"]).write_bytes(data)
            (bundled / entry["Local"]).write_bytes(b"x" * len(data))

        with (
            patch.object(assets, "FILES", files),
            patch.object(embedder, "default_model_directory", return_value=bundled),
            patch.object(embedder, "_bundled_model_directory", return_value=bundled),
            patch.object(embedder.DeferredEmbedder, "prepare", autospec=True) as prepare,
        ):
            self.assertTrue(assets.sizes_match(bundled))
            self.assertFalse(assets.verify_local(bundled))
            self.assertIn("Saved", self.run_setup("semantic", "off"))
            self.assertEqual(prepare.call_args.args[0].directory, profile)
            self.fetch.assert_not_called()
            with patch.object(assets, "_sha256", side_effect=AssertionError):
                self.assertEqual(embedder.resolve_model_directory(self.directory), profile)
            # Explicit overrides still take priority. Repaired packages can be reselected.
            with patch.dict(os.environ, {"ELLIE_EMBEDDING_DIRECTORY": str(bundled)}):
                self.assertEqual(embedder.resolve_model_directory(self.directory), bundled)
            for entry in files:
                name = entry["Local"]
                (bundled / name).write_bytes((profile / name).read_bytes())
            self.assertIn("Saved", self.run_setup("semantic", "off"))
            self.assertEqual(embedder.resolve_model_directory(self.directory), bundled)

    def test_bundled_semantic_agrees_with_runtime_despite_corrupt_profile_copy(self):
        # Create a valid bundled model directory and a damaged/truncated profile copy.
        bundled = self.home / "fake-bundle" / "models" / "multilingual-e5-small"
        bundled.mkdir(parents=True)
        good_data = [b"valid-onnx-model-bytes", b"valid-tokenizer-bytes"]
        good_files = [
            {
                **f,
                "Hash": hashlib.sha256(item).hexdigest(),
                "Size": len(item),
            }
            for f, item in zip(assets.FILES, good_data, strict=True)
        ]
        for f, item in zip(good_files, good_data, strict=True):
            (bundled / f["Local"]).write_bytes(item)

        profile_model = self.directory / "models" / "multilingual-e5-small"
        profile_model.mkdir(parents=True)
        for f in good_files:
            (profile_model / f["Local"]).write_bytes(b"trunc")

        verified_dirs = []
        with (
            patch.object(assets, "FILES", good_files),
            patch.object(embedder, "default_model_directory", return_value=bundled),
            patch.object(
                embedder,
                "_bundled_model_directory",
                return_value=bundled,
                create=True,
            ),
            patch.object(
                embedder.DeferredEmbedder,
                "prepare",
                autospec=True,
                side_effect=lambda inst: verified_dirs.append(inst.directory),
            ),
        ):
            self.assertIn("Saved", self.run_setup("semantic", "off"))
            self.assertEqual(verified_dirs, [bundled])
            # User's damaged profile files are NOT deleted.
            self.assertEqual((profile_model / "model.onnx").read_bytes(), b"trunc")
            # Runtime and status select the EXACT same bundled candidate that setup verified.
            runtime_emb = embedder.default_embedder(self.directory)
            self.assertIsNotNone(runtime_emb)
            self.assertEqual(runtime_emb.directory, bundled)
            st = wizard.status(self.ctx, {})
            self.assertIsInstance(st, str)
            self.assertIn("semantic assets present", st)


class AssetTests(unittest.TestCase):
    def test_bad_second_file_keeps_existing_assets(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            data = [b"model", b"tokenizer"]
            files = [
                {**f, "Hash": hashlib.sha256(item).hexdigest()}
                for f, item in zip(assets.FILES, data, strict=True)
            ]
            previous = dest / "model.onnx"
            previous.write_bytes(b"previous")
            with (
                patch.object(assets, "FILES", files),
                patch.object(
                    assets.urllib.request,
                    "urlopen",
                    side_effect=[io.BytesIO(x) for x in [data[0], b"corrupt", *data]],
                ) as download,
            ):
                with self.assertRaises(ValueError):
                    assets.fetch(dest)
                self.assertEqual(list(dest.iterdir()), [previous])
                self.assertEqual(previous.read_bytes(), b"previous")
                assets.fetch(dest)
                self.assertTrue(assets.verify_local(dest))
                assets.fetch(dest)
                self.assertEqual(download.call_count, 4)
                self.assertEqual(
                    [(dest / f["Local"]).read_bytes() for f in files], data
                )

    def test_oversized_download_and_non_https_redirect_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            data = [b"0123456789abcdef", b"tok"]
            files = [
                {**f, "Hash": hashlib.sha256(item).hexdigest()}
                for f, item in zip(assets.FILES, data, strict=True)
            ]
            with (
                patch.object(assets, "FILES", files),
                patch.object(assets, "_MAX_BYTES", {"model.onnx": 8, "tokenizer.json": 8}),
                patch.object(
                    assets.urllib.request,
                    "urlopen",
                    side_effect=[io.BytesIO(data[0])],
                ),
            ):
                with self.assertRaisesRegex(ValueError, "size limit"):
                    assets.fetch(dest)
                self.assertEqual(list(dest.iterdir()), [])

        handler = assets._HttpsOnlyRedirectHandler()
        with self.assertRaisesRegex(ValueError, "non-HTTPS"):
            handler.redirect_request(
                None, None, 302, "Found", {}, "http://example.invalid/model.onnx"
            )
        with self.assertRaisesRegex(ValueError, "non-HTTPS"):
            handler.redirect_request(
                None, None, 302, "Found", {}, "file:///etc/passwd"
            )


class BuildManifestStripTests(unittest.TestCase):
    def test_strip_python_dependencies_flow_and_block(self):
        flow = (
            "name: ellie\n"
            'python_dependencies: ["numpy>=1.26", "onnxruntime>=1.18"]\n'
            "optional_env: [FOO]\n"
        )
        self.assertEqual(
            build_tool._strip_python_dependencies(flow),
            "name: ellie\noptional_env: [FOO]\n",
        )
        block = (
            "name: ellie\n"
            "python_dependencies:\n"
            "  - numpy>=1.26\n"
            "  - onnxruntime>=1.18\n"
            "  # comment\n"
            "optional_env: [FOO]\n"
        )
        self.assertEqual(
            build_tool._strip_python_dependencies(block),
            "name: ellie\noptional_env: [FOO]\n",
        )

    def test_load_tokenizer_supports_v0_and_v1_apis(self):
        from ellie.embedder import _load_tokenizer

        class FakeV0Tokenizer:
            def __init__(self):
                self.truncated = True

            @classmethod
            def from_file(cls, path):
                return cls()

            def no_truncation(self):
                self.truncated = False

            def encode(self, text, add_special_tokens=True):
                return SimpleNamespace(ids=[0, 1, 2])

        class FakeV1Compiled:
            def encode(self, text, add_special_tokens=True):
                return SimpleNamespace(ids=[0, 4, 2])

        class FakeV1Tokenizer:
            def __init__(self):
                self.truncation = {"max_length": 512}
                self.compiled = False

            @classmethod
            def from_file(cls, path):
                return cls()

            def compile(self):
                self.compiled = True
                self.truncation_at_compile = self.truncation
                return FakeV1Compiled()

        v0 = _load_tokenizer(FakeV0Tokenizer, Path("tokenizer.json"))
        self.assertFalse(v0.truncated)
        self.assertEqual(v0.encode("hi").ids, [0, 1, 2])

        holder = {}

        class CapturingV1(FakeV1Tokenizer):
            @classmethod
            def from_file(cls, path):
                inst = cls()
                holder["inst"] = inst
                return inst

        v1 = _load_tokenizer(CapturingV1, Path("tokenizer.json"))
        self.assertTrue(holder["inst"].compiled)
        self.assertIsNone(holder["inst"].truncation_at_compile)
        self.assertEqual(v1.encode("hi").ids, [0, 4, 2])


if __name__ == "__main__":
    unittest.main(verbosity=2)

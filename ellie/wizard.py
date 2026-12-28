"""Interactive profile setup and the SDK side of background memory curation."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import urllib.parse
from pathlib import Path
from threading import Lock

from hermes_sdk import CliResult, turn
from hermes_sdk.services import Choice

from . import assets, embedder
from .curator import (
    Curator,
    RoutePausedError,
    _read_dotenv_secret,
    resolve_api_key,
    settings,
    validate_settings,
)
from .engine import Engine

LOG = logging.getLogger(__name__)
TASK_NAME = "ellie_curator"
_DEFAULT_TASK = {"provider": "auto", "model": "", "timeout": 45}
_LOCAL_ALIASES = frozenset(
    {"custom", "ollama", "vllm", "lmstudio", "llamacpp", "sglang", "local"}
)
_NO_PROBE_PROVIDER = "_none"
_AUX_ROUTING_KEYS = frozenset(
    {
        "provider",
        "model",
        "base_url",
        "api_key",
        "api_mode",
        "key_env",
        "api_key_env",
    }
)
_PLACEHOLDER_KEYS = frozenset({"no-key-required", "none", "null"})


class SetupError(Exception):
    """Messages safe to show directly in the terminal."""


class Cancelled(Exception):
    pass


def _selected(value):
    if value is None or not str(value).strip():
        raise Cancelled
    return str(value).strip()


def _cli(services) -> str:
    try:
        prefix = getattr(services, "cli_prefix", "")
        if isinstance(prefix, str) and prefix.strip():
            return prefix.strip()
    except Exception:
        pass
    return "hermes"


def _safe_endpoint(url) -> str:
    """Normalize an HTTP(S) endpoint without credentials, query, or fragment."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parts = urllib.parse.urlsplit(raw)
        port = parts.port
    except ValueError:
        return ""
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.hostname:
        return ""
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    netloc = f"{host}:{port}" if port is not None else host
    path = parts.path.rstrip("/")
    return urllib.parse.urlunsplit((scheme, netloc, path, "", ""))


def _endpoint_id(url) -> str:
    cleaned = _safe_endpoint(url) or (url or "").rstrip("/")
    return hashlib.sha256(cleaned.encode()).hexdigest()


def _read_profile_config(home: Path) -> dict | None:
    """Read <home>/config.yaml using ruamel.yaml (Hermes core) or PyYAML."""
    path = home / "config.yaml"
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return None
    try:
        from ruamel.yaml import YAML

        data = YAML(typ="safe").load(text)
    except ImportError:
        try:
            import yaml

            data = yaml.safe_load(text)
        except Exception:
            return None
    except Exception:
        return None
    return data if isinstance(data, dict) else None


def _selected_memory(home: Path) -> bool:
    # The general SDK plugin may still be enabled after the user switches
    # memory providers. Fail closed before waking or sending a queued batch.
    profile = _read_profile_config(home)
    if not isinstance(profile, dict):
        return False
    memory = profile.get("memory")
    return isinstance(memory, dict) and memory.get("provider") == "ellie"


def _has_aux_override(home: Path) -> bool:
    """Return True if config.yaml overrides auxiliary.ellie_curator routing."""
    profile = _read_profile_config(home)
    if not isinstance(profile, dict):
        return False
    aux = profile.get("auxiliary")
    if not isinstance(aux, dict):
        return False
    block = aux.get(TASK_NAME)
    if not isinstance(block, dict):
        return False
    if any(key in block for key in _AUX_ROUTING_KEYS):
        return True
    fallback = block.get("fallback_chain")
    extra_body = block.get("extra_body")
    return bool(
        (isinstance(fallback, list) and fallback)
        or (isinstance(extra_body, dict) and extra_body)
    )


def _profile_env(home: Path, name: str) -> str:
    """Read a profile-scoped environment variable without leaking another profile's env."""
    if not name:
        return ""
    scoped = _read_dotenv_secret(home, (name,))
    if scoped is not None:
        return scoped
    launch_raw = (os.environ.get("HERMES_HOME") or "").strip()
    if launch_raw:
        try:
            same_home = (
                Path(os.path.expanduser(str(home))).resolve()
                == Path(os.path.expanduser(launch_raw)).resolve()
            )
        except OSError:
            same_home = False
        if same_home:
            return (os.environ.get(name) or "").strip()
    return ""


def _usable_key(raw, home: Path) -> bool:
    """Return True if *raw* represents a non-placeholder credential (never retains secret)."""
    text = str(raw or "").strip()
    if not text or text.lower() in _PLACEHOLDER_KEYS:
        return False
    if text.startswith("${") and text.endswith("}"):
        inner = text[2:-1].strip()
        resolved = _profile_env(home, inner)
        return bool(resolved and resolved.lower() not in _PLACEHOLDER_KEYS)
    return True


def _entry_credential_status(entry: dict, home: Path) -> tuple[bool, bool]:
    """Return (has_credential, uses_key_cmd) for a config block without retaining secrets."""
    if not isinstance(entry, dict):
        return False, False
    if str(entry.get("key_cmd") or "").strip():
        return True, True
    if _usable_key(entry.get("api_key") or entry.get("api"), home):
        return True, False
    key_env = str(entry.get("key_env") or entry.get("api_key_env") or "").strip()
    if key_env and _usable_key(_profile_env(home, key_env), home):
        return True, False
    return False, False


def _custom_entries(profile: dict) -> list[tuple[str, dict]]:
    entries: list[tuple[str, dict]] = []
    providers = profile.get("providers")
    if isinstance(providers, dict):
        for key, entry in providers.items():
            if isinstance(entry, dict):
                entries.append((str(key), entry))
    custom_list = profile.get("custom_providers")
    if isinstance(custom_list, list):
        for entry in custom_list:
            if isinstance(entry, dict):
                entries.append(("", entry))
    return entries


def _entry_aliases(key: str, entry: dict) -> set[str]:
    aliases: set[str] = set()
    for val in (entry.get("name", ""), key):
        raw = str(val or "").strip().lower()
        if not raw:
            continue
        norm = raw.replace(" ", "-")
        slug = norm if norm.startswith("custom:") else f"custom:{norm}"
        aliases.update({raw, norm, slug})
        if norm.startswith("custom:"):
            suffix = norm.split(":", 1)[1]
            if suffix:
                aliases.add(suffix)
    return aliases


def _is_named_custom_target(home: Path, target: str) -> bool:
    wanted = target.strip().lower()
    if not wanted or wanted == "custom":
        return False
    if wanted.startswith("custom:"):
        return True
    profile = _read_profile_config(home) or {}
    return any(
        wanted in _entry_aliases(key, entry)
        for key, entry in _custom_entries(profile)
    )


def _origin_of(url: str) -> str:
    safe = _safe_endpoint(url)
    if not safe:
        return ""
    parts = urllib.parse.urlsplit(safe)
    return f"{parts.scheme}://{parts.netloc}"


def _auth_pool_has_custom_key(home: Path, pool_keys: set[str], endpoint: str) -> bool:
    """Check whether <home>/auth.json holds a usable credential pool entry for this route."""
    auth_path = home / "auth.json"
    if not auth_path.is_file():
        return False
    try:
        data = json.loads(auth_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    pools = data.get("credential_pool") if isinstance(data, dict) else None
    if not isinstance(pools, dict):
        return False
    wanted_origin = _origin_of(endpoint)
    lowered = {k.lower() for k in pool_keys if k}
    for pool_id, rows in pools.items():
        if str(pool_id).strip().lower() not in lowered or not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            if not _usable_key(row.get("access_token"), home):
                continue
            row_url = str(row.get("base_url") or "").strip()
            if not row_url or not wanted_origin or _origin_of(row_url) == wanted_origin:
                return True
    return False


def _custom_credential_status(
    home: Path, target: str, endpoint: str
) -> tuple[bool, bool]:
    """Return (has_credential, uses_key_cmd) for a custom Hermes route (booleans only)."""
    profile = _read_profile_config(home) or {}
    entries = _custom_entries(profile)
    safe_ep = _safe_endpoint(endpoint)
    wanted = target.strip().lower()
    if wanted == "custom":
        model_block = profile.get("model")
        if isinstance(model_block, dict):
            has_cred, key_cmd = _entry_credential_status(model_block, home)
            if has_cred:
                return True, key_cmd
        for key, entry in entries:
            if safe_ep and _safe_endpoint(entry.get("base_url")) == safe_ep:
                has_cred, key_cmd = _entry_credential_status(entry, home)
                if has_cred:
                    return True, key_cmd
        env_base = _safe_endpoint(_profile_env(home, "OPENAI_BASE_URL"))
        if (
            safe_ep
            and env_base
            and _origin_of(env_base) == _origin_of(safe_ep)
            and _usable_key(_profile_env(home, "OPENAI_API_KEY"), home)
        ):
            return True, False
        if _auth_pool_has_custom_key(home, {"custom"}, safe_ep):
            return True, False
        return False, False

    pool_keys = {wanted}
    if wanted.startswith("custom:"):
        pool_keys.add(wanted.split(":", 1)[1])
    else:
        pool_keys.add(f"custom:{wanted}")
    for key, entry in entries:
        aliases = _entry_aliases(key, entry)
        if wanted in aliases:
            pool_keys.update(aliases)
            has_cred, key_cmd = _entry_credential_status(entry, home)
            if has_cred:
                return True, key_cmd
    if _auth_pool_has_custom_key(home, pool_keys, safe_ep):
        return True, False
    return False, False


def _available(models, main):
    return models.providers(
        current_provider=main.provider,
        current_model=main.model,
        current_base_url=main.base_url,
    )


def _configured_providers(models):
    """Query configured providers without triggering custom-endpoint HTTP probes."""
    return models.providers(
        current_provider=_NO_PROBE_PROVIDER,
        current_model="",
        current_base_url="",
    )


def _find_provider(rows, target: str):
    exact = next((r for r in rows if r.id == target), None)
    if exact is not None:
        return exact
    lowered = target.lower()
    return next((r for r in rows if r.id.lower() == lowered), None)


def _hermes_config(models, main, ui, mode, cli, home: Path | None = None):
    sign_in = False
    row = None
    if mode == "main":
        target, model, url = main.provider, main.model, main.base_url
        if target.lower() == "custom" and not _safe_endpoint(url):
            raise SetupError(
                f"Custom endpoint URL is missing. Configure a custom base URL with {cli} model first."
            )
        if target.lower() not in _LOCAL_ALIASES:
            row = _find_provider(_configured_providers(models), target)
            if row is None:
                raise SetupError(
                    f"Provider {target} has no active credential in this profile. Configure it with {cli} model first."
                )
            sign_in = bool(getattr(row, "sign_in", False))
    else:
        rows = _available(models, main)
        if not rows:
            raise SetupError(f"Configure a provider with {cli} model first.")
        target = _selected(
            ui.choose(
                "Choose a configured provider",
                [Choice(row.id, row.label, row.id) for row in rows],
                searchable=True,
            )
        )
        row = _find_provider(rows, target)
        if row is None:
            raise SetupError("Selected provider is no longer available.")
        url = row.base_url
        sign_in = bool(getattr(row, "sign_in", False))
        if target.lower() == "custom" and not _safe_endpoint(url):
            raise SetupError(
                f"Custom endpoint URL is missing. Configure a custom base URL with {cli} model first."
            )
        current = main.model if target == main.provider else ""
        listed = models.models(target, current_model=current, current_base_url=url)
        manual = "__manual__"
        options = [Choice(m, m) for m in listed] + [Choice(manual, "Enter a model ID")]
        model = _selected(
            ui.choose(
                "Choose the curation model", options, selected=current, searchable=True
            )
        )
        if model == manual:
            model = _selected(ui.ask("Model ID", default=current))
    if not model or model.lower() == "auto" or any(not c.isprintable() for c in model):
        raise SetupError("Select a specific model.")
    safe_url = _safe_endpoint(url)
    cfg = dict(
        enabled=True,
        provider="hermes",
        target=target,
        model=model,
        source=mode,
        endpoint_id=_endpoint_id(safe_url),
    )
    meta = {
        "endpoint": safe_url,
        "sign_in": sign_in,
        "keyless": False,
        "key_cmd": False,
        "local_alias": False,
    }
    is_custom = (
        target.lower() == "custom"
        or (row is not None and bool(getattr(row, "custom", False)))
        or (home is not None and _is_named_custom_target(home, target))
    )
    if is_custom and home is not None:
        has_cred, uses_key_cmd = _custom_credential_status(home, target, safe_url)
        cfg["auth_expected"] = has_cred
        meta["keyless"] = not has_cred
        meta["key_cmd"] = uses_key_cmd
    elif target.lower() in _LOCAL_ALIASES:
        meta["local_alias"] = True
    return cfg, meta


def _curation(ctx, home, cli):
    ui = ctx.ui
    models = ctx.services.models
    choices = []
    try:
        main = models.route()
    except Exception:
        main = None
    main_ok = bool(
        main
        and main.provider
        and main.provider.lower() not in ("auto", "main")
        and main.model
        and main.model.strip().lower() != "auto"
        and (main.provider.lower() != "custom" or bool(_safe_endpoint(main.base_url)))
    )
    if main_ok:
        choices.append(
            Choice("main", "Use my Hermes model", f"{main.provider} / {main.model}")
        )
    if main:
        choices.append(Choice("picker", "Choose another Hermes provider or model"))
    choices.extend(
        [
            Choice("localhost", "Local OpenAI-compatible server", "127.0.0.1 only"),
            Choice(
                "opencode-go", "OpenCode Go directly", "Use this profile's existing key"
            ),
            Choice(
                "off",
                "No automatic curation",
                "Keep history, search and explicit notes",
            ),
        ]
    )
    mode = _selected(
        ui.choose("Which model should curate memories during idle time?", choices)
    )
    if mode == "off":
        return {"enabled": False}, {}
    meta = {}
    if mode in ("main", "picker"):
        cfg, meta = _hermes_config(models, main, ui, mode, cli, home=home)
    elif mode == "localhost":
        model = _selected(ui.ask("Local model ID"))
        if model.lower() == "auto" or any(not c.isprintable() for c in model):
            raise SetupError("Select a specific model.")
        port = _selected(ui.ask("Local server port", default="1234"))
        if not port.isdecimal() or len(port) > 5:
            raise SetupError("Enter a valid port.")
        cfg = dict(enabled=True, provider=mode, model=model, port=int(port))
    else:
        model = _selected(ui.ask("OpenCode Go model", default="deepseek-v4.1-flash"))
        if model.lower() == "auto" or any(not c.isprintable() for c in model):
            raise SetupError("Select a specific model.")
        cfg = dict(enabled=True, provider=mode, model=model)
        if not resolve_api_key(cfg, home):
            raise SetupError(
                "No scoped OpenCode Go key. Configure it in Hermes or choose a Hermes provider."
            )
    cfg["idle_seconds"] = 8
    try:
        validate_settings(cfg)
    except ValueError as exc:
        raise SetupError(str(exc)) from None
    return cfg, meta


def _save(path, cfg, previous):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False, mode="w", encoding="utf-8"
    ) as fp:
        tmp = Path(fp.name)
        try:
            json.dump(cfg, fp, ensure_ascii=False, indent=2)
            fp.write("\n")
        except BaseException:
            fp.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        if (
            path.is_symlink()
            or (path.read_bytes() if path.exists() else None) != previous
        ):
            raise SetupError("Settings changed. Run setup again.")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _description(cfg):
    if not cfg or not cfg.get("enabled"):
        return "off"
    route = cfg.get("target", cfg["provider"])
    if route == "localhost":
        route = f"127.0.0.1:{cfg.get('port', 1234)}"
    return f"{route} / {cfg['model']}"


def _endpoint_summary(
    endpoint: str,
    sign_in: bool,
    *,
    keyless: bool = False,
    key_cmd: bool = False,
    local_alias: bool = False,
) -> str:
    safe = _safe_endpoint(endpoint)
    if safe:
        if keyless:
            return f"{safe} (keyless; no profile credential configured)"
        if key_cmd:
            return f"{safe} (command-token auth managed by Hermes)"
        if local_alias:
            return f"{safe} (local server alias; Hermes does not attest to auth)"
        return safe
    if sign_in:
        return "managed by Hermes sign-in (account and endpoint changes are not fingerprinted)"
    if local_alias:
        return "managed by Hermes local server alias (keyless unless configured separately)"
    return "managed by Hermes (provider endpoint overrides are not fingerprinted)"


def setup(ctx, args):
    """Configure the serving profile without reading or rewriting Hermes config."""
    cli = _cli(getattr(ctx, "services", None))
    if not ctx.ui or not ctx.ui.interactive:
        return CliResult(f"Run {cli} ellie setup in an interactive terminal.", 1)
    try:
        home = Path(ctx.services.profile_home)
        directory = home / "plugin-data" / "ellie"
        path = directory / "curation.json"
        previous = path.read_bytes() if path.exists() else None
        ctx.echo("Ellie · Personal memory", style="header")
        if previous is not None:
            ctx.echo(
                "This replaces this profile's curation settings. Existing memories remain intact."
            )
        available, missing = embedder.check_semantic_dependencies()
        semantic = False
        override = (os.environ.get("ELLIE_EMBEDDING_DIRECTORY") or "").strip()
        bundled = embedder.default_model_directory()
        profile_model = directory / "models" / "multilingual-e5-small"
        if override:
            bundled_valid = False
            already_local = False
            corrupt_local = False
            bypassed_profile = False
            download = False
            chosen_folder = bundled
        else:
            bundled_valid = bundled is not None and assets.verify_local(bundled)
            profile_exists = any(
                (profile_model / f["Local"]).exists() for f in assets.FILES
            )
            if bundled_valid:
                already_local = True
                corrupt_local = False
                bypassed_profile = profile_exists and not assets.verify_local(
                    profile_model
                )
                download = False
                chosen_folder = bundled
            else:
                already_local = assets.verify_local(profile_model)
                corrupt_local = not already_local and profile_exists
                bypassed_profile = False
                download = not already_local
                chosen_folder = profile_model
        if available:
            if download and corrupt_local:
                semantic_desc = "Repair and download 135 MB from Hugging Face"
            elif download:
                semantic_desc = "Download 135 MB from Hugging Face"
            else:
                semantic_desc = "Use local multilingual E5"
            semantic = (
                _selected(
                    ctx.ui.choose(
                        "Recall",
                        [
                            Choice(
                                "semantic",
                                "Semantic + keyword",
                                semantic_desc,
                            ),
                            Choice("keyword", "Keyword only", "No model download"),
                        ],
                    )
                )
                == "semantic"
            )
        else:
            ctx.echo(
                "Using keyword recall. Semantic recall needs "
                + ", ".join(missing)
                + " in Hermes.",
                style="warning",
            )
        cfg, route_meta = _curation(ctx, home, cli)
        cfg["semantic"] = semantic
        if semantic and override and bundled is None:
            raise SetupError(
                "The embedding directory override is missing model files."
            )
        if semantic and bypassed_profile:
            ctx.echo(
                "Using the bundled semantic model; damaged files in this profile's model cache will be bypassed.",
                style="warning",
            )
        if cfg.get("enabled"):
            ctx.echo(
                "Ellie sends excerpts of eligible turns and up to 100 active facts from this route after 8 seconds of inactivity. Model calls may cost money."
            )
            if cfg["provider"] == "localhost":
                ctx.echo(
                    "The local server can also receive untagged facts. Its own forwarding rules apply."
                )
            if cfg["provider"] == "hermes":
                ctx.echo(
                    "Hermes manages credentials and routing, including provider overrides and fallbacks. A fallback can send data to another provider. Choose local server for loopback-only curation."
                )
                if route_meta.get("keyless"):
                    ctx.echo(
                        "This custom endpoint has no profile credential configured; Hermes will send requests without authentication.",
                        style="warning",
                    )
                elif route_meta.get("key_cmd"):
                    ctx.echo(
                        "This custom endpoint uses key_cmd; Hermes runs that command at send time and Ellie cannot verify token output ahead of time.",
                        style="warning",
                    )
                elif route_meta.get("local_alias"):
                    ctx.echo(
                        "Hermes treats this local server alias as keyless unless configured with its own provider credentials.",
                        style="warning",
                    )
                if route_meta.get("sign_in") or not route_meta.get("endpoint"):
                    ctx.echo(
                        f"Ellie cannot detect account switches or hidden endpoint changes for this provider. Re-run {cli} ellie setup if you switch accounts or endpoints.",
                        style="warning",
                    )
                if _has_aux_override(home):
                    ctx.echo(
                        f"Warning: config.yaml sets an auxiliary.{TASK_NAME} override. Curation will stay paused until that override is removed.",
                        style="warning",
                    )
        if semantic and download:
            ctx.echo(
                "The model download contacts Hugging Face. Conversation text stays out of the download."
            )
        summary_lines = [
            f"Recall · {'semantic + keyword' if semantic else 'keyword only'}",
            f"Curation · {_description(cfg)}",
        ]
        if cfg.get("enabled") and cfg["provider"] == "hermes":
            summary_lines.append(
                "Endpoint · "
                + _endpoint_summary(
                    route_meta.get("endpoint", ""),
                    bool(route_meta.get("sign_in")),
                    keyless=bool(route_meta.get("keyless")),
                    key_cmd=bool(route_meta.get("key_cmd")),
                    local_alias=bool(route_meta.get("local_alias")),
                )
            )
        ctx.echo("\n".join(summary_lines))
        if not ctx.ui.confirm("Save these choices for this profile?", default=False):
            raise Cancelled
        if semantic:
            if download:
                ctx.echo("Downloading and verifying multilingual E5…")
                try:
                    assets.fetch(profile_model)
                except (ValueError, OSError):
                    raise SetupError(
                        "Model download or verification failed. Settings unchanged. Retry or choose keyword recall."
                    ) from None
            try:
                embedder.DeferredEmbedder(chosen_folder).prepare()
                # A damaged bundle can still have the expected byte counts.
                # Remember the verified profile copy without persisting a path.
                if not override and bundled is not None and chosen_folder == profile_model:
                    cfg["prefer_profile_model"] = True
            except Exception:
                return CliResult(
                    "Local model verification failed. Settings unchanged. Retry setup or choose keyword recall.",
                    1,
                )
        _save(path, cfg, previous)
        if not _selected_memory(home):
            return (
                f"Saved. Select Ellie with {cli} memory setup ellie and restart Hermes."
            )
        return f"Saved. Restart Hermes to apply your choices. Check them with {cli} ellie status."
    except (Cancelled, KeyboardInterrupt, EOFError):
        return "Cancelled. Settings unchanged."
    except SetupError as exc:
        return CliResult(f"Setup stopped. {exc}", 1)
    except Exception as exc:
        return CliResult(
            f"Setup stopped ({type(exc).__name__}). Check your profile and connection. Settings unchanged.",
            1,
        )


def _confirmed_route(
    services,
    cfg,
    *,
    home: Path | None = None,
    check_override: bool = True,
    check_auth: bool = True,
) -> tuple[str, bool]:
    """Verify the saved Hermes route without probing custom endpoints over HTTP."""
    profile_home = home
    if profile_home is None:
        raw_home = getattr(services, "profile_home", None)
        if raw_home:
            profile_home = Path(raw_home)
    if check_override and profile_home is not None and _has_aux_override(profile_home):
        raise RoutePausedError(
            f"config.yaml overrides auxiliary.{TASK_NAME}; remove the override to resume"
        )
    main = services.models.route()
    target = cfg["target"]
    if target.lower() == "custom":
        if main.provider.lower() != "custom":
            raise RoutePausedError("Custom provider is no longer the active Hermes route")
        if cfg["source"] == "main" and main.model != cfg["model"]:
            raise RoutePausedError("Hermes model changed")
        endpoint = _safe_endpoint(main.base_url)
        if not endpoint:
            raise RoutePausedError("Custom endpoint URL is missing")
        if _endpoint_id(endpoint) != cfg["endpoint_id"]:
            raise RoutePausedError("Endpoint changed")
        if check_auth and cfg.get("auth_expected") is True and profile_home is not None:
            has_cred, _ = _custom_credential_status(profile_home, target, endpoint)
            if not has_cred:
                raise RoutePausedError("Custom provider credential removed")
        return endpoint, False
    if cfg["source"] == "main":
        if (main.provider, main.model) != (target, cfg["model"]):
            raise RoutePausedError("Hermes model changed")
        endpoint = _safe_endpoint(main.base_url)
        if _endpoint_id(endpoint) != cfg["endpoint_id"]:
            raise RoutePausedError("Endpoint changed")
        sign_in = False
        row = None
        if target.lower() not in _LOCAL_ALIASES:
            row = _find_provider(_configured_providers(services.models), target)
            if row is None:
                raise RoutePausedError("Provider unavailable or missing credentials")
            sign_in = bool(getattr(row, "sign_in", False))
        if check_auth and cfg.get("auth_expected") is True and profile_home is not None:
            is_custom = bool(row is not None and getattr(row, "custom", False)) or (
                _is_named_custom_target(profile_home, target)
            )
            if is_custom:
                has_cred, _ = _custom_credential_status(profile_home, target, endpoint)
                if not has_cred:
                    raise RoutePausedError("Custom provider credential removed")
        return endpoint, sign_in
    row = _find_provider(_configured_providers(services.models), target)
    if row is None:
        raise RoutePausedError("Provider unavailable")
    endpoint = _safe_endpoint(row.base_url)
    if _endpoint_id(endpoint) != cfg["endpoint_id"]:
        raise RoutePausedError("Endpoint changed")
    if check_auth and cfg.get("auth_expected") is True and profile_home is not None:
        is_custom = bool(getattr(row, "custom", False)) or _is_named_custom_target(
            profile_home, target
        )
        if is_custom:
            has_cred, _ = _custom_credential_status(profile_home, target, endpoint)
            if not has_cred:
                raise RoutePausedError("Custom provider credential removed")
    return endpoint, bool(getattr(row, "sign_in", False))


def status(ctx, args):
    cli = _cli(getattr(ctx, "services", None))
    home = Path(ctx.services.profile_home)
    directory = home / "plugin-data" / "ellie"
    try:
        if not _selected_memory(home):
            return CliResult(
                f"Ellie is not selected. Run {cli} memory setup ellie, then restart Hermes.",
                1,
            )
        cfg = settings(directory)
        model = embedder.default_embedder(directory)
        deps_ok = embedder.check_semantic_dependencies()[0]
        if model and deps_ok:
            if assets.sizes_match(model.directory):
                recall_line = "Recall · semantic assets present"
            else:
                recall_line = (
                    f"Recall · keyword (local model files look damaged; run {cli} ellie setup to repair)"
                )
        else:
            recall_line = "Recall · keyword"
        result = f"{recall_line}\nCuration · {_description(cfg)}"
        if cfg and cfg["provider"] == "opencode-go" and not resolve_api_key(cfg, home):
            return CliResult(
                f"No OpenCode Go credential in this profile. Run {cli} ellie setup.",
                1,
            )
        queue_line = ""
        if (directory / "ellie.sqlite3").is_file():
            with Engine(home) as engine:
                queue = engine.call("status")
            queue_line = f"\nQueue across all routes · {queue['pending']} pending, {queue['paused']} paused"
        if cfg and cfg["provider"] == "hermes":
            try:
                endpoint, sign_in = _confirmed_route(ctx.services, cfg, home=home)
            except RoutePausedError as exc:
                return CliResult(
                    f"{result}\nCuration paused · {exc}.{queue_line}\nCheck your config or run {cli} ellie setup.",
                    1,
                )
            keyless = False
            uses_key_cmd = False
            local_alias = False
            target = cfg["target"]
            if target.lower() == "custom" or _is_named_custom_target(home, target):
                has_cred, uses_key_cmd = _custom_credential_status(
                    home, target, endpoint
                )
                keyless = cfg.get("auth_expected") is False or not has_cred
            elif target.lower() in _LOCAL_ALIASES:
                local_alias = True
            result += (
                "\nEndpoint · "
                + _endpoint_summary(
                    endpoint,
                    sign_in,
                    keyless=keyless,
                    key_cmd=uses_key_cmd,
                    local_alias=local_alias,
                )
            )
            result += "\nHermes route matched. No test completion was sent."
        return result + queue_line
    except Exception:
        return CliResult(
            f"Check the configured model and run {cli} ellie setup again.", 1
        )


class HostCurator:
    """The SDK activation owns the model service. The memory provider owns capture."""

    def __init__(self, services, config, task):
        self.services = services
        self.home = Path(services.profile_home).resolve()
        self.config = config
        self.task = task
        self.guard = Lock()
        self.worker = None
        self.closed = False

    def check_ready(self):
        if self.closed or Path(self.services.profile_home).resolve() != self.home:
            raise RoutePausedError("Profile no longer active")
        if not _selected_memory(self.home):
            raise RoutePausedError("Ellie is no longer the selected memory provider")
        try:
            current = settings(self.home / "plugin-data" / "ellie")
        except (OSError, ValueError) as exc:
            raise RoutePausedError("Curation settings unavailable") from exc
        if current != self.config:
            raise RoutePausedError("Curation settings changed")
        _confirmed_route(self.services, self.config, home=self.home)
        if self.closed:
            raise RoutePausedError("Profile no longer active")

    def complete(self, messages):
        self.check_ready()
        return self.services.llm.complete(
            messages,
            task=self.task,
            max_tokens=4096,
            temperature=0,
            timeout=45,
            purpose="Ellie memory curation",
        )

    def notify(self):
        with self.guard:
            if self.closed:
                return
            if self.worker is None:
                engine = Engine(self.home)
                if (
                    not _selected_memory(self.home)
                    or settings(engine.directory) != self.config
                ):
                    return
                self.worker = Curator(
                    engine, self.config, llm=self.complete, ready=self.check_ready
                )
            else:
                self.worker.schedule()

    def close(self):
        with self.guard:
            self.closed = True
            if self.worker is not None:
                self.worker.close()
                self.worker.engine.close()


def _set_task_defaults(plugin, values: dict[str, object]) -> None:
    """Update the single statically declared AuxiliaryTask's defaults before bind."""
    for item in plugin.extensions:
        if getattr(item, "name", None) == TASK_NAME and isinstance(
            getattr(item, "defaults", None), dict
        ):
            item.defaults.clear()
            item.defaults.update(values)
            return


def register_wizard(plugin):
    plugin.cli_command("ellie setup", "Choose recall and background curation")(setup)
    plugin.cli_command("ellie status", "Check local Ellie settings")(status)
    # Single static auxiliary task declaration. The public Hermes SDK LlmService.complete()
    # routes by task key (no per-call provider/model/base_url parameters), so activate()
    # updates this task's public defaults dict before Hermes binds extensions.
    plugin.auxiliary_task(
        TASK_NAME,
        display_name="Ellie memory",
        description="Extract personal memories after an idle period",
        defaults=dict(_DEFAULT_TASK),
    )
    active = {}

    @plugin.setup
    def activate(ctx):
        _set_task_defaults(plugin, _DEFAULT_TASK)
        home = Path(ctx.services.profile_home).resolve()
        cli = _cli(ctx.services)
        try:
            cfg = settings(home / "plugin-data" / "ellie")
            if not cfg or cfg["provider"] != "hermes" or not _selected_memory(home):
                return
            if _has_aux_override(home):
                LOG.warning(
                    "Ellie curation paused: config.yaml overrides auxiliary.%s. Remove the override to resume, or check %s ellie status.",
                    TASK_NAME,
                    cli,
                )
            # Avoid discovery requests at plugin startup. Only the unnamed
            # custom route needs its endpoint passed explicitly to Hermes.
            endpoint = (
                _confirmed_route(
                    ctx.services,
                    cfg,
                    home=home,
                    check_override=False,
                    check_auth=False,
                )[0]
                if cfg["target"].lower() == "custom"
                else None
            )
        except Exception:
            LOG.warning(
                "Ellie curation paused. Check the provider with %s ellie status.", cli
            )
            return
        defaults = {"provider": cfg["target"], "model": cfg["model"], "timeout": 45}
        if cfg["target"].lower() == "custom" and endpoint:
            defaults["base_url"] = endpoint
        _set_task_defaults(plugin, defaults)
        consumer = HostCurator(ctx.services, cfg, TASK_NAME)
        active[home] = consumer

        def close():
            if active.get(home) is consumer:
                active.pop(home, None)
            consumer.close()

        ctx.on_cleanup(close)

    @plugin.on(turn.end)
    def finished(ctx, event):
        if (
            not active
            or event.platform
            and event.platform.lower() not in {"cli", "tui", "gui", "desktop"}
        ):
            return
        consumer = active.get(Path(ctx.services.profile_home).resolve())
        if consumer is not None:
            cli = _cli(ctx.services)
            try:
                consumer.notify()
            except (ValueError, OSError):
                LOG.warning(
                    "Ellie curation settings unavailable. Run %s ellie status.", cli
                )

"""Offline owner actions and lightweight diagnostics. No model-facing delete or restore tool."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path


def _load_engine_module():
    # Support running as a standalone script (`python path/to/ellie/manage.py`)
    # without importing `ellie/__init__.py` (which requires `hermes_sdk`).
    if __package__:
        from . import engine

        return engine
    pkg_dir = Path(__file__).resolve().parent
    pkg_name = "_ellie_cli_pkg"
    if pkg_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            pkg_dir / "__init__.py",
            submodule_search_locations=[str(pkg_dir)],
        )
        mod = importlib.util.module_from_spec(spec)
        mod.__path__ = [str(pkg_dir)]
        sys.modules[pkg_name] = mod
    eng_name = f"{pkg_name}.engine"
    if eng_name in sys.modules:
        return sys.modules[eng_name]
    eng_spec = importlib.util.spec_from_file_location(eng_name, pkg_dir / "engine.py")
    eng_mod = importlib.util.module_from_spec(eng_spec)
    sys.modules[eng_name] = eng_mod
    eng_spec.loader.exec_module(eng_mod)
    return eng_mod


def _load_engine_class():
    return _load_engine_module().Engine


def main():
    parser = argparse.ArgumentParser(
        description="Inspect diagnostics or manage Ellie's own profile database. Close Hermes before editing."
    )
    parser.add_argument(
        "--home", type=Path, required=True, help="Exact Hermes profile home"
    )
    commands = parser.add_subparsers(dest="op", required=True)
    commands.add_parser("facts")
    commands.add_parser("status")
    commands.add_parser("retry")
    diag_cmd = commands.add_parser(
        "diagnostics",
        help="Report retrieval mode, model availability, dependencies and indexing counts (no private content).",
    )
    diag_cmd.add_argument(
        "--verify",
        action="store_true",
        help="Verify pinned model SHA-256 checksums and test semantic model initialization.",
    )
    commands.add_parser("history").add_argument("query", nargs="?", default="")
    for operation in ("forget", "forget-turn", "restore", "forget-all", "clear-queue"):
        command = commands.add_parser(operation)
        if operation not in ("forget-all", "clear-queue"):
            command.add_argument("id", type=int)
        command.add_argument("--confirm", action="store_true", required=True)
    args = parser.parse_args()
    directory = args.home.resolve() / "plugin-data" / "ellie"
    eng_mod = _load_engine_module()

    if args.op == "diagnostics":
        result = eng_mod.diagnose_profile(
            args.home, data_directory=directory, verify=bool(args.verify)
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if not (directory / "ellie.sqlite3").is_file():
        parser.error("No Ellie database for that profile.")
    engine = eng_mod.Engine(args.home, data_directory=directory)
    try:
        result = engine.call(
            args.op,
            id=getattr(args, "id", 0),
            query=getattr(args, "query", ""),
        )
    except RuntimeError as exc:
        if args.op == "forget-turn":
            parser.error(
                "Use a user message ID from history. For a fact source, use forget with its fact ID."
            )
        parser.error(str(exc))
    finally:
        engine.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

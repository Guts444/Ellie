"""Offline owner actions. No model-facing delete or restore tool."""

import argparse
import os
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(
        description="Inspect or erase Ellie's own profile database. Close Hermes first."
    )
    parser.add_argument(
        "--home", type=Path, required=True, help="Exact Hermes profile home"
    )
    commands = parser.add_subparsers(dest="op", required=True)
    commands.add_parser("facts")
    commands.add_parser("status")
    commands.add_parser("retry")
    commands.add_parser("history").add_argument("query", nargs="?", default="")
    for operation in ("forget", "forget-turn", "restore", "forget-all"):
        command = commands.add_parser(operation)
        if operation != "forget-all":
            command.add_argument("id", type=int)
        command.add_argument("--confirm", action="store_true", required=True)
    args = parser.parse_args()
    directory = args.home.resolve() / "plugin-data" / "ellie"
    if not (directory / "ellie.sqlite3").is_file():
        parser.error("No Ellie database for that profile.")
    exe = (
        Path(__file__).resolve().parent
        / "engine"
        / ("EllieBridge.exe" if os.name == "nt" else "EllieBridge")
    )
    request = {
        "op": args.op,
        "id": getattr(args, "id", 0),
        "query": getattr(args, "query", ""),
    }
    run = subprocess.run(
        [str(exe), str(directory)],
        input=json.dumps(request) + "\n",
        encoding="utf-8",
        capture_output=True,
        timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if run.returncode:
        parser.error("Ellie engine failed.")
    result = json.loads(run.stdout)
    if isinstance(result, dict) and "error" in result:
        if args.op == "forget-turn":
            parser.error(
                "Use a user message ID from history. For a fact source, use forget with its fact ID."
            )
        parser.error(result["error"])
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Evaluate evidence retrieval and automatic memory curation on synthetic histories."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from evaluation.corpus import SEEDS
from evaluation.scoring import SYSTEMS, validate

ROOT = Path(__file__).resolve().parents[1]


def run_retrieval(out):
    rows = []
    for seed in SEEDS:
        for system in SYSTEMS:
            env = os.environ.copy()
            python = sys.executable
            if system == "mem0":
                python = ROOT / (
                    ".venv/Scripts/python.exe"
                    if os.name == "nt"
                    else ".venv/bin/python"
                )
                env.pop("PYTHONPATH", None)
            print(f"Retrieving with {system}, seed {seed}", flush=True)
            output = subprocess.check_output(
                [python, "-B", __file__, "--worker", system, "--seed", str(seed)],
                env=dict(env, PYTHONUTF8="1"),
                encoding="utf8",
            )
            rows.extend(json.loads(output.splitlines()[-1]))
    validate(rows)
    (out / "retrieval.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf8"
    )


def check_build(system):
    package = ROOT / ("dist" if system == "semantic" else "dist-keyword") / "ellie"
    for source in (ROOT / "ellie").glob("*.py"):
        if source.read_bytes() != (package / source.name).read_bytes():
            raise SystemExit(f"Stale {system} build. Rebuild before measuring.")
    if system == "semantic":
        import hashlib

        model = package / "engine/Models/multilingual-e5-small"
        provenance = json.loads(
            (model / "provenance.json").read_text(encoding="utf-8-sig")
        )
        for entry in provenance["files"]:
            with (model / entry["Local"]).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != entry["Hash"]:
                    raise SystemExit("Embedding asset mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=SYSTEMS, help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, choices=SEEDS, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts/evaluation")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Send six synthetic batches to OpenCode Go using account allowance",
    )
    parser.add_argument(
        "--track", choices=("all", "retrieval", "lifecycle", "report"), default="all"
    )
    args = parser.parse_args()
    if args.worker:
        from evaluation.retrieve import run

        print(json.dumps(run(args.worker, args.seed)))
        return
    out = args.out.resolve()
    if args.live and args.out == ROOT / "artifacts/evaluation":
        out = ROOT / "artifacts/evaluation-live"
    if args.live and args.track not in ("all", "lifecycle"):
        parser.error("--live requires the lifecycle track")
    if args.live and not (
        os.getenv("ELLIE_OPENCODE_GO_API_KEY") or os.getenv("OPENCODE_GO_API_KEY")
    ):
        parser.error("Supply a scoped OpenCode Go key in the environment")
    if (
        args.live
        and (out / "proposals.json").resolve()
        == (ROOT / "benchmarks/evaluation/proposals.json").resolve()
    ):
        parser.error("Choose a separate output directory for new live results")
    out.mkdir(exist_ok=True, parents=True)
    if args.track != "report":
        check_build("semantic")
    if args.track in ("retrieval", "all"):
        check_build("keyword")
        run_retrieval(out)
    if args.track in ("lifecycle", "all"):
        from evaluation.lifecycle import run

        run(out, live=args.live)
    if args.track in ("all", "report"):
        from evaluation.report import render

        render(out)
        print(out / "report.md")


if __name__ == "__main__":
    main()

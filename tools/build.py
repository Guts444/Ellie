"""Build Ellie semantic (`dist/ellie`) or keyword-only (`dist-keyword/ellie`) plugin folders safely."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_PYTHON_MODULES = (
    "__init__.py",
    "assets.py",
    "brief.py",
    "wizard.py",
    "curator.py",
    "embedder.py",
    "engine.py",
    "manage.py",
    "recall.py",
    "store.py",
    "temporal.py",
)
MODEL_SUBDIR = "multilingual-e5-small"
MODEL_FILES = ("model.onnx", "tokenizer.json", "provenance.json")
BUILD_MARKER = ".ellie-build.json"
_REQUIRED_ROOT_FILES = ("LICENSE", "THIRD_PARTY_NOTICES.md")
_OPTIONAL_ROOT_FILES = ("README.md", "requirements-semantic.txt")
_POSIX_SYSTEM_SYMLINKS = {"/var", "/tmp", "/etc", "/bin", "/sbin", "/lib", "/lib64"}
_REPARSE_LINK_TAGS = frozenset(
    tag
    for tag in (
        getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C),
        getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
    )
    if tag
)
_PYC_RE = re.compile(r"\A([A-Za-z0-9_]+)\.cpython-\d+(?:\.opt-\d+)?\.pyc\Z")


def _default_packages() -> tuple[Path, Path]:
    return (
        (ROOT / "dist" / "ellie").resolve(),
        (ROOT / "dist-keyword" / "ellie").resolve(),
    )


def _is_link_or_junction(path: Path) -> bool:
    """Detect POSIX/Windows symlinks and Windows NTFS junctions (Python 3.11+)."""
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if callable(isjunction) and isjunction(path):
        return True
    try:
        st = os.lstat(path)
    except OSError:
        return False
    tag = getattr(st, "st_reparse_tag", 0)
    if tag and tag in _REPARSE_LINK_TAGS:
        return True
    attrs = getattr(st, "st_file_attributes", 0)
    if not tag and (attrs & 0x0400):  # FILE_ATTRIBUTE_REPARSE_POINT fallback
        return True
    return False


def _is_regular_file(path: Path) -> bool:
    return not _is_link_or_junction(path) and path.is_file()


def _is_regular_dir(path: Path) -> bool:
    return not _is_link_or_junction(path) and path.is_dir()


def _ensure_no_unsafe_links(raw_path: Path) -> None:
    """Reject symlinks and NTFS junctions at the output path or any user-controlled ancestor."""
    abs_path = Path(os.path.abspath(str(raw_path)))
    if _is_link_or_junction(abs_path):
        raise SystemExit(
            f"Refusing to write build output to a symlink or junction: {raw_path}"
        )
    for parent in abs_path.parents:
        if parent == parent.parent:
            break
        if os.name != "nt" and str(parent) in _POSIX_SYSTEM_SYMLINKS:
            continue
        if _is_link_or_junction(parent):
            raise SystemExit(
                f"Refusing to write build output beneath a symlink or junction: {parent}"
            )


def _same_or_ancestor(candidate: Path, protected: Path) -> bool:
    return candidate == protected or candidate in protected.parents


def _same_or_descendant(candidate: Path, protected: Path) -> bool:
    return candidate == protected or protected in candidate.parents


def _validate_pycache_dir(pycache_dir: Path, allowed_stems: set[str]) -> bool:
    if not _is_regular_dir(pycache_dir):
        return False
    for entry in pycache_dir.iterdir():
        if not _is_regular_file(entry):
            return False
        match = _PYC_RE.match(entry.name)
        if match is None or match.group(1) not in allowed_stems:
            return False
    return True


def _validate_models_dir(models_dir: Path) -> bool:
    if not _is_regular_dir(models_dir):
        return False
    allowed_model_files = set(MODEL_FILES)
    for child in models_dir.iterdir():
        if child.name != MODEL_SUBDIR or not _is_regular_dir(child):
            return False
        for asset in child.iterdir():
            if asset.name not in allowed_model_files or not _is_regular_file(asset):
                return False
    return True


def _has_ellie_name(text: str) -> bool:
    """Accept the project's flat manifest format with one top-level name."""
    names = [
        line
        for line in text.splitlines()
        if re.match(r"""^(?:name|"name"|'name')[ \t]*:""", line)
    ]
    return len(names) == 1 and bool(
        re.fullmatch(
            r"""name[ \t]*:[ \t]+(?:ellie|"ellie"|'ellie')(?:[ \t]+#.*)?[ \t]*""",
            names[0],
        )
    )


def _is_build_owned_package(target: Path, ellie_src: Path) -> bool:
    """Validate the complete directory tree before allowing staged replacement."""
    if not _is_regular_dir(target):
        return False
    entries = list(target.iterdir())
    if not entries:
        return True

    allowed_py_files = set(REQUIRED_PYTHON_MODULES) | {
        p.name for p in ellie_src.glob("*.py")
    }
    allowed_py_stems = {Path(name).stem for name in allowed_py_files}
    allowed_top_files = (
        allowed_py_files
        | {"plugin.yaml", BUILD_MARKER}
        | set(_REQUIRED_ROOT_FILES)
        | set(_OPTIONAL_ROOT_FILES)
    )

    # Validate every entry recursively regardless of whether the marker file is present.
    for entry in entries:
        if _is_link_or_junction(entry):
            return False
        if entry.name == "__pycache__":
            if not _validate_pycache_dir(entry, allowed_py_stems):
                return False
        elif entry.name == "models":
            if not _validate_models_dir(entry):
                return False
        elif entry.name in allowed_top_files:
            if not _is_regular_file(entry):
                return False
        else:
            return False

    plugin_yaml = target / "plugin.yaml"
    if not _is_regular_file(plugin_yaml):
        return False
    try:
        manifest_text = plugin_yaml.read_text(encoding="utf-8-sig")
    except OSError:
        return False
    if not _has_ellie_name(manifest_text):
        return False

    marker = target / BUILD_MARKER
    if marker.exists():
        if not _is_regular_file(marker):
            return False
        try:
            meta = json.loads(marker.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return False
        return (
            isinstance(meta, dict)
            and meta.get("builder") == "ellie"
            and meta.get("format") == 1
            and meta.get("variant") in ("semantic", "keyword-only")
        )

    # Allow upgrading a legacy pre-marker default build under dist/ellie or
    # dist-keyword/ellie only after the full recursive tree check above passed.
    # An intact pre-wizard package lacks the two new setup modules.
    required = (
        *[
            name
            for name in REQUIRED_PYTHON_MODULES
            if name not in {"wizard.py", "assets.py"}
        ],
        *_REQUIRED_ROOT_FILES,
    )
    return target.resolve() in _default_packages() and all(
        _is_regular_file(target / name) for name in required
    )


def _validate_inputs(
    *, keyword_only: bool, model_dir: Path | None
) -> tuple[Path, list[Path], Path | None]:
    ellie_src = (ROOT / "ellie").resolve()
    if not _is_regular_dir(ellie_src):
        raise SystemExit(f"Missing Ellie plugin source directory: {ellie_src}")

    manifest = ellie_src / "plugin.yaml"
    if not _is_regular_file(manifest):
        raise SystemExit(f"Missing required plugin manifest: {manifest}")
    try:
        manifest_text = manifest.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise SystemExit(f"Could not read plugin manifest {manifest}: {exc}") from None
    if not _has_ellie_name(manifest_text):
        raise SystemExit(f"Invalid plugin manifest (missing `name: ellie`): {manifest}")

    for mod_name in REQUIRED_PYTHON_MODULES:
        mod_path = ellie_src / mod_name
        if not _is_regular_file(mod_path):
            raise SystemExit(f"Missing required Ellie runtime module: {mod_path}")

    py_files = sorted(
        {
            *(ellie_src / name for name in REQUIRED_PYTHON_MODULES),
            *(p for p in ellie_src.glob("*.py") if _is_regular_file(p)),
        }
    )

    for name in _REQUIRED_ROOT_FILES:
        if not _is_regular_file(ROOT / name):
            raise SystemExit(f"Missing required notice or license file: {ROOT / name}")

    src_models: Path | None = None
    if not keyword_only:
        src_models = (
            model_dir if model_dir is not None else ROOT / "models" / MODEL_SUBDIR
        ).resolve()
        for name in MODEL_FILES:
            src_file = src_models / name
            if not _is_regular_file(src_file):
                raise SystemExit(
                    f"Missing required model asset: {src_file}. "
                    "Run `python tools/fetch_model.py` first, or build with `--keyword-only`."
                )
    return ellie_src, py_files, src_models


def _validate_destination(
    raw_out: Path,
    *,
    ellie_src: Path,
    src_models: Path | None,
) -> Path:
    _ensure_no_unsafe_links(raw_out)
    target = Path(os.path.abspath(str(raw_out)))
    resolved = target.resolve()
    repo_root = ROOT.resolve()

    if _same_or_ancestor(resolved, repo_root) or _same_or_ancestor(resolved, ellie_src):
        raise SystemExit(
            f"Refusing to overwrite repository or source directory: {raw_out}"
        )
    if _same_or_descendant(resolved, ellie_src):
        raise SystemExit(
            f"Refusing to build inside the Ellie source directory: {raw_out}"
        )
    if src_models is not None and (
        _same_or_ancestor(resolved, src_models)
        or _same_or_descendant(resolved, src_models)
    ):
        raise SystemExit(
            f"Refusing to write build output inside or above the input model directory: {raw_out}"
        )

    if target.exists():
        if not target.is_dir():
            raise SystemExit(f"Refusing to overwrite existing file: {raw_out}")
        if not _is_build_owned_package(target, ellie_src):
            raise SystemExit(
                f"Refusing to overwrite unrelated or modified directory: {raw_out}. "
                "Choose a new directory, an empty directory, or an unmodified prior Ellie build directory."
            )
    return target


def _strip_python_dependencies(manifest_text: str) -> str:
    """Remove top-level ``python_dependencies`` (single-line flow or multi-line YAML block)."""
    out: list[str] = []
    skipping = False
    for line in manifest_text.splitlines(keepends=True):
        stripped = line.lstrip(" \t")
        indent = len(line) - len(stripped)
        if skipping:
            if not stripped.strip() or stripped.startswith("#"):
                continue
            if indent > 0 or stripped.startswith("-"):
                continue
            skipping = False
        if indent == 0 and re.match(
            r"""^(?:python_dependencies|"python_dependencies"|'python_dependencies')[ \t]*:""",
            line,
        ):
            skipping = True
            continue
        out.append(line)
    return "".join(out)


def build(
    *,
    keyword_only: bool = False,
    model_dir: Path | None = None,
    out: Path | None = None,
) -> Path:
    # 1. Validate all required runtime modules, manifest, notices, and model assets first.
    ellie_src, py_files, src_models = _validate_inputs(
        keyword_only=keyword_only, model_dir=model_dir
    )

    folder = "dist-keyword" if keyword_only else "dist"
    raw_out = out if out is not None else ROOT / folder / "ellie"

    # 2. Validate destination safety and complete existing tree before staging anything.
    package = _validate_destination(raw_out, ellie_src=ellie_src, src_models=src_models)

    # 3. Stage the complete package in a new sibling directory.
    package.parent.mkdir(parents=True, exist_ok=True)
    token = uuid.uuid4().hex[:8]
    staging = package.parent / f".{package.name}.staging-{token}"
    backup = package.parent / f".{package.name}.old-{token}"

    try:
        staging.mkdir(parents=False, exist_ok=False)
        for py_file in py_files:
            shutil.copy2(py_file, staging / py_file.name)
        manifest_path = staging / "plugin.yaml"
        shutil.copy2(ellie_src / "plugin.yaml", manifest_path)
        if keyword_only:
            manifest_path.write_text(
                _strip_python_dependencies(manifest_path.read_text(encoding="utf-8")),
                encoding="utf-8",
            )
        for root_file in (*_REQUIRED_ROOT_FILES, *_OPTIONAL_ROOT_FILES):
            src = ROOT / root_file
            if _is_regular_file(src):
                shutil.copy2(src, staging / root_file)
        if not keyword_only and src_models is not None:
            dest_models = staging / "models" / MODEL_SUBDIR
            dest_models.mkdir(parents=True, exist_ok=True)
            for name in MODEL_FILES:
                shutil.copy2(src_models / name, dest_models / name)
        marker_payload = {
            "format": 1,
            "builder": "ellie",
            "variant": "keyword-only" if keyword_only else "semantic",
        }
        (staging / BUILD_MARKER).write_text(
            json.dumps(marker_payload, indent=2) + "\n", encoding="utf-8"
        )

        # 4. Staged replacement with rollback on rename failure.
        if package.exists():
            package.rename(backup)
            try:
                staging.rename(package)
            except Exception:
                try:
                    backup.rename(package)
                except OSError:
                    pass
                raise
            shutil.rmtree(backup, ignore_errors=True)
        else:
            staging.rename(package)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)

    return package


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--keyword-only",
        action="store_true",
        help="Build the stdlib keyword-only plugin folder without bundled ONNX model assets.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Path to verified multilingual-e5-small model directory.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional custom output directory for the built plugin folder.",
    )
    args = parser.parse_args()
    package = build(
        keyword_only=args.keyword_only,
        model_dir=args.model_dir,
        out=args.out,
    )
    print(f"Plugin folder {package}")


if __name__ == "__main__":
    main()

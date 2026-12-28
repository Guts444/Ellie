"""CPU-only local multilingual E5 embedder with pinned SHA-256 verification and bounded worker."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from typing import Any

from .assets import FILES, REVISION, sizes_match

LEGACY_MODEL_ID = f"intfloat/multilingual-e5-small/{REVISION}/q8-mean-l2-v1"
ENCODER_VERSION = "py-v2"
MODEL_ID_PREFIX = (
    f"intfloat/multilingual-e5-small/{REVISION}/q8-mean-l2-{ENCODER_VERSION}"
)
# Keep MODEL_ID as an alias to the Python encoder prefix for callers referencing it directly.
MODEL_ID = MODEL_ID_PREFIX
_MODEL_SHA256, _TOKENIZER_SHA256 = (entry["Hash"] for entry in FILES)
REQUIRED_SEMANTIC_PACKAGES = ("numpy", "onnxruntime", "tokenizers")
FAILURE_RETRY_BACKOFF_SECONDS = 30.0
MAX_PENDING_WORKER_JOBS = 16
MAX_PENDING_INIT_OVERFLOW = 4


class EmbedderUnavailableError(RuntimeError):
    """Raised when local ONNX model files or Python ML dependencies are unavailable."""

    def __init__(self, message: str, *, reason: str = "init_error"):
        super().__init__(message)
        self.reason = reason


def check_semantic_dependencies() -> tuple[bool, list[str]]:
    """Check whether optional semantic runtime packages can be imported without reading model files."""
    missing: list[str] = []
    for pkg in REQUIRED_SEMANTIC_PACKAGES:
        if pkg in sys.modules:
            if sys.modules[pkg] is None:
                missing.append(pkg)
            continue
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError):
            spec = None
        if spec is None:
            missing.append(pkg)
    return (not missing), missing


def dependency_versions() -> dict[str, str]:
    """Return installed versions for Python and optional semantic packages without importing them."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for pkg in REQUIRED_SEMANTIC_PACKAGES:
        if pkg in sys.modules:
            mod = sys.modules[pkg]
            if mod is None:
                continue
            ver = getattr(mod, "__version__", None)
            if isinstance(ver, str) and ver:
                versions[pkg] = ver
                continue
        try:
            if importlib.util.find_spec(pkg) is None:
                continue
        except (ImportError, ValueError):
            continue
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def format_model_id(ort_version: str | None) -> str:
    """Build an explicit Python encoder cache identity scoped to ONNX Runtime version."""
    if ort_version:
        cleaned = "".join(
            ch for ch in str(ort_version).strip() if ch.isalnum() or ch in "._-"
        )
        if cleaned:
            return f"{MODEL_ID_PREFIX}/ort-{cleaned}"
    return MODEL_ID_PREFIX


def _bundled_model_directory() -> Path:
    return Path(__file__).resolve().parent / "models" / "multilingual-e5-small"


def _candidate_model_dirs() -> list[Path]:
    override = (os.environ.get("ELLIE_EMBEDDING_DIRECTORY") or "").strip()
    if override:
        return [Path(override)]
    return [_bundled_model_directory()]


def default_model_directory() -> Path | None:
    for path in _candidate_model_dirs():
        if (path / "model.onnx").is_file() and (path / "tokenizer.json").is_file():
            return path
    return None


def _file_stat_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _files_signature(
    directory: Path,
) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    return (
        _file_stat_sig(directory / "model.onnx"),
        _file_stat_sig(directory / "tokenizer.json"),
    )


def _verify_sha256(path: Path, expected: str) -> None:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest().lower() != expected.lower():
        raise EmbedderUnavailableError(
            "The local memory model file does not match its pinned checksum.",
            reason="checksum_mismatch",
        )


class _Job:
    __slots__ = ("fn", "done", "cancelled", "deadline", "result", "error")

    def __init__(self, fn, deadline: float | None):
        self.fn = fn
        self.done = Event()
        self.cancelled = Event()
        self.deadline = deadline
        self.result: Any = None
        self.error: BaseException | None = None


class _EmbedderWorker:
    """Single bounded daemon worker thread so slow ONNX loads/inference never leak threads or block callers."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._cond = Condition(self._lock)
        self._queue: deque[_Job] = deque()
        self._thread: Thread | None = None

    def _ensure_thread_locked(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = Thread(target=self._run, name="ellie-embedder", daemon=True)
            self._thread.start()

    def _prune_stale_locked(self) -> None:
        now = time.monotonic()
        kept: deque[_Job] = deque()
        while self._queue:
            job = self._queue.popleft()
            if job.cancelled.is_set() or (
                job.deadline is not None and now >= job.deadline
            ):
                job.fn = None
                job.error = TimeoutError("Embedding deadline exceeded")
                job.done.set()
            else:
                kept.append(job)
        self._queue = kept

    def submit(
        self, fn, *, deadline: float | None = None, allow_overflow: bool = False
    ) -> _Job:
        job = _Job(fn, deadline)
        with self._cond:
            self._prune_stale_locked()
            limit = (
                MAX_PENDING_WORKER_JOBS + MAX_PENDING_INIT_OVERFLOW
                if allow_overflow
                else MAX_PENDING_WORKER_JOBS
            )
            if len(self._queue) >= limit:
                raise TimeoutError("Embedding worker queue is saturated")
            self._queue.append(job)
            self._ensure_thread_locked()
            self._cond.notify()
        return job

    def _run(self) -> None:
        while True:
            with self._cond:
                while not self._queue:
                    self._cond.wait()
                job = self._queue.popleft()
            try:
                if job.cancelled.is_set():
                    job.error = TimeoutError("Embedding request cancelled")
                elif job.deadline is not None and time.monotonic() >= job.deadline:
                    job.error = TimeoutError("Embedding deadline exceeded")
                else:
                    fn = job.fn
                    job.fn = None
                    try:
                        if fn is not None:
                            job.result = fn()
                    except BaseException as exc:  # noqa: BLE001 - propagate exact failure to caller
                        job.error = exc
                    finally:
                        fn = None
            finally:
                job.fn = None
                job.done.set()
                job = None


def _wait_job(
    job: _Job,
    *,
    deadline: float | None = None,
    cancel: Event | None = None,
    cancel_job_on_exit: bool = True,
) -> Any:
    while not job.done.is_set():
        if cancel is not None and cancel.is_set():
            if cancel_job_on_exit:
                job.cancelled.set()
            raise RuntimeError("Ellie engine is closed")
        if deadline is not None:
            left = deadline - time.monotonic()
            if left <= 0:
                if cancel_job_on_exit:
                    job.cancelled.set()
                raise TimeoutError("Embedding deadline exceeded")
            step = min(left, 0.02) if cancel is not None else left
        else:
            step = 0.02 if cancel is not None else None
        job.done.wait(step)
    if cancel is not None and cancel.is_set():
        raise RuntimeError("Ellie engine is closed")
    err = job.error
    if err is not None:
        if cancel_job_on_exit:
            job.error = None
        raise err
    result = job.result
    if cancel_job_on_exit:
        job.result = None
    return result


@dataclass
class _SharedEntry:
    state: str = "idle"  # "idle" | "initializing" | "ready" | "failed"
    instance: Any = None
    init_job: _Job | None = None
    error_message: str | None = None
    failure_reason: str | None = None
    file_sig: tuple[tuple[int, int] | None, tuple[int, int] | None] | None = None
    retry_after: float = 0.0


_CACHE_LOCK = Lock()
_SHARED: dict[str, Any] = {}
_WORKER = _EmbedderWorker()


def reset_embedder_cache() -> None:
    """Clear cached embedder instances and failure records (intended for tests)."""
    with _CACHE_LOCK:
        _SHARED.clear()


def _load_tokenizer(tokenizer_cls: Any, tok_path: Path) -> Any:
    """Load tokenizer.json with truncation disabled across tokenizers 0.x and 1.x."""
    tokenizer = tokenizer_cls.from_file(str(tok_path))
    if callable(getattr(tokenizer, "no_truncation", None)):
        tokenizer.no_truncation()
        return tokenizer
    if hasattr(tokenizer, "truncation"):
        tokenizer.truncation = None
    compile_fn = getattr(tokenizer, "compile", None)
    if callable(compile_fn):
        return compile_fn()
    return tokenizer


class LocalMemoryEmbedder:
    def __init__(self, directory: str | Path):
        self.directory = Path(directory).resolve()
        model_path = self.directory / "model.onnx"
        tok_path = self.directory / "tokenizer.json"
        if not model_path.is_file() or not tok_path.is_file():
            raise EmbedderUnavailableError(
                "The local memory model files are missing.",
                reason="missing_model_files",
            )
        # Check optional Python dependencies BEFORE hashing hundreds of MB of model files.
        deps_ok, missing = check_semantic_dependencies()
        if not deps_ok:
            raise EmbedderUnavailableError(
                f"Optional semantic dependencies are not installed: {', '.join(missing)}.",
                reason="missing_dependencies",
            )
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except (ImportError, OSError) as exc:
            raise EmbedderUnavailableError(
                "Optional semantic dependencies (numpy, onnxruntime, tokenizers) could not be imported.",
                reason="missing_dependencies",
            ) from exc

        # Mandatory SHA-256 verification before loading either model artifact.
        _verify_sha256(model_path, _MODEL_SHA256)
        _verify_sha256(tok_path, _TOKENIZER_SHA256)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._np = np
        self._session = ort.InferenceSession(
            str(model_path), opts, providers=["CPUExecutionProvider"]
        )
        self._has_token_type_ids = any(
            inp.name == "token_type_ids" for inp in self._session.get_inputs()
        )
        self._tokenizer = _load_tokenizer(Tokenizer, tok_path)
        self.model_id = format_model_id(getattr(ort, "__version__", None))
        self._gate = Lock()

    def embed(
        self, text: str, *, query: bool, deadline: float | None = None
    ) -> list[float]:
        with self._gate:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("Embedding deadline exceeded")
            np = self._np
            prefixed = ("query: " if query else "passage: ") + text
            encoded = self._tokenizer.encode(prefixed, add_special_tokens=True)
            all_ids = encoded.ids
            values = np.zeros(384, dtype=np.float64)
            windows = 0
            start = 1
            while start < len(all_ids) - 1:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("Embedding deadline exceeded")
                chunk = all_ids[start : start + min(510, len(all_ids) - 1 - start)]
                ids = [0, *chunk, 2]
                arr = np.asarray([ids], dtype=np.int64)
                feed = {
                    "input_ids": arr,
                    "attention_mask": np.ones_like(arr, dtype=np.int64),
                }
                if self._has_token_type_ids:
                    feed["token_type_ids"] = np.zeros_like(arr, dtype=np.int64)
                tensor = self._session.run(None, feed)[0]
                if tensor.ndim != 3 or tensor.shape[2] != 384:
                    raise EmbedderUnavailableError(
                        "The local memory model returned an unexpected tensor shape."
                    )
                values += tensor[0].astype(np.float64).mean(axis=0)
                windows += 1
                if start + 510 >= len(all_ids) - 1:
                    break
                start += 448
            if windows == 0:
                raise EmbedderUnavailableError(
                    "No tokens were produced for this memory."
                )
            norm = math.sqrt(float(np.dot(values, values)))
            if not math.isfinite(norm) or norm <= 0:
                raise EmbedderUnavailableError(
                    "The local memory model returned an invalid vector."
                )
            return (values / norm).astype(np.float32).tolist()


class DeferredEmbedder:
    """Lazy, single-flight, deadline-enforcing wrapper around LocalMemoryEmbedder."""

    def __init__(self, directory: Path):
        self.directory = directory.resolve()

    @property
    def model_id(self) -> str:
        key = str(self.directory)
        with _CACHE_LOCK:
            entry = _SHARED.get(key)
            if (
                isinstance(entry, _SharedEntry)
                and entry.state == "ready"
                and entry.instance is not None
            ):
                return str(entry.instance.model_id)
            if entry is not None and not isinstance(entry, _SharedEntry):
                return str(getattr(entry, "model_id", MODEL_ID_PREFIX))
        versions = dependency_versions()
        return format_model_id(versions.get("onnxruntime"))

    def _get_instance(
        self,
        *,
        deadline: float | None = None,
        cancel: Event | None = None,
    ) -> Any:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Ellie engine is closed")
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Embedding deadline exceeded")

        # Always verify dependency availability before touching model files or launching init.
        deps_ok, missing = check_semantic_dependencies()
        key = str(self.directory)
        if not deps_ok:
            msg = f"Optional semantic dependencies are not installed: {', '.join(missing)}."
            with _CACHE_LOCK:
                entry = _SHARED.get(key)
                if not isinstance(entry, _SharedEntry):
                    entry = _SharedEntry()
                    _SHARED[key] = entry
                if entry.state != "ready":
                    entry.state = "failed"
                    entry.error_message = msg
                    entry.failure_reason = "missing_dependencies"
            raise EmbedderUnavailableError(msg, reason="missing_dependencies")

        init_job: _Job | None = None
        with _CACHE_LOCK:
            existing = _SHARED.get(key)
            if existing is not None and not isinstance(existing, _SharedEntry):
                return existing
            entry = existing
            if entry is None:
                entry = _SharedEntry()
                _SHARED[key] = entry

            if entry.state == "ready" and entry.instance is not None:
                return entry.instance

            if entry.state == "initializing" and entry.init_job is not None:
                init_job = entry.init_job
            else:
                sig = _files_signature(self.directory)
                if sig[0] is None or sig[1] is None:
                    msg = "The local memory model files are missing."
                    entry.state = "failed"
                    entry.instance = None
                    entry.init_job = None
                    entry.error_message = msg
                    entry.failure_reason = "missing_model_files"
                    entry.file_sig = sig
                    raise EmbedderUnavailableError(msg, reason="missing_model_files")

                if entry.state == "failed":
                    if (
                        entry.failure_reason == "checksum_mismatch"
                        and entry.file_sig == sig
                    ):
                        raise EmbedderUnavailableError(
                            entry.error_message
                            or "The local memory model file does not match its pinned checksum.",
                            reason="checksum_mismatch",
                        )
                    if (
                        entry.failure_reason == "init_error"
                        and entry.file_sig == sig
                        and time.monotonic() < entry.retry_after
                    ):
                        raise EmbedderUnavailableError(
                            entry.error_message
                            or "The local memory model could not run.",
                            reason="init_error",
                        )

                directory = self.directory

                def _do_init() -> Any:
                    try:
                        inst = LocalMemoryEmbedder(directory)
                    except EmbedderUnavailableError as exc:
                        with _CACHE_LOCK:
                            if _SHARED.get(key) is entry:
                                entry.state = "failed"
                                entry.instance = None
                                entry.init_job = None
                                entry.error_message = str(exc)
                                entry.failure_reason = getattr(
                                    exc, "reason", "init_error"
                                )
                                entry.file_sig = _files_signature(directory)
                                entry.retry_after = (
                                    time.monotonic() + FAILURE_RETRY_BACKOFF_SECONDS
                                )
                        raise
                    except Exception as exc:
                        err = EmbedderUnavailableError(
                            "The local memory model could not run.",
                            reason="init_error",
                        )
                        with _CACHE_LOCK:
                            if _SHARED.get(key) is entry:
                                entry.state = "failed"
                                entry.instance = None
                                entry.init_job = None
                                entry.error_message = str(err)
                                entry.failure_reason = "init_error"
                                entry.file_sig = _files_signature(directory)
                                entry.retry_after = (
                                    time.monotonic() + FAILURE_RETRY_BACKOFF_SECONDS
                                )
                        raise err from exc
                    with _CACHE_LOCK:
                        if _SHARED.get(key) is entry:
                            entry.state = "ready"
                            entry.instance = inst
                            entry.init_job = None
                            entry.error_message = None
                            entry.failure_reason = None
                            entry.file_sig = sig
                    return inst

                entry.state = "initializing"
                entry.init_job = _WORKER.submit(
                    _do_init, deadline=None, allow_overflow=True
                )
                init_job = entry.init_job

        # Never cancel the shared single-flight init job if one caller times out;
        # the caller simply stops waiting at its deadline and falls back to keyword.
        return _wait_job(
            init_job,
            deadline=deadline,
            cancel=cancel,
            cancel_job_on_exit=False,
        )

    def prepare(
        self,
        *,
        deadline: float | None = None,
        cancel: Event | None = None,
    ) -> str:
        """Ensure the local model is ready within deadline and return its active model ID."""
        inst = self._get_instance(deadline=deadline, cancel=cancel)
        return str(inst.model_id)

    def embed(
        self,
        text: str,
        *,
        query: bool,
        deadline: float | None = None,
        cancel: Event | None = None,
    ) -> list[float]:
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Ellie engine is closed")
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Embedding deadline exceeded")
        inst = self._get_instance(deadline=deadline, cancel=cancel)
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Ellie engine is closed")
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Embedding deadline exceeded")

        def _do_embed() -> list[float]:
            try:
                return inst.embed(text, query=query, deadline=deadline)
            except (TimeoutError, EmbedderUnavailableError):
                raise
            except Exception as exc:
                raise EmbedderUnavailableError(
                    "The local memory model could not run.",
                    reason="init_error",
                ) from exc

        job = _WORKER.submit(_do_embed, deadline=deadline)
        return _wait_job(
            job,
            deadline=deadline,
            cancel=cancel,
            cancel_job_on_exit=True,
        )

    def diagnostics(self, *, verify: bool = False) -> dict[str, Any]:
        """Return lightweight status without hashing model files unless verify=True."""
        deps_ok, missing = check_semantic_dependencies()
        versions = dependency_versions()
        sig = _files_signature(self.directory)
        files_present = sig[0] is not None and sig[1] is not None

        if verify and deps_ok and files_present:
            try:
                self.prepare()
            except (EmbedderUnavailableError, TimeoutError, RuntimeError):
                pass

        key = str(self.directory)
        with _CACHE_LOCK:
            existing = _SHARED.get(key)

        expected_id = format_model_id(versions.get("onnxruntime")) if deps_ok else None
        if not deps_ok:
            return {
                "retrievalMode": "keyword",
                "retrievalReason": "missing_dependencies",
                "model": {
                    "revision": REVISION,
                    "encoderVersion": ENCODER_VERSION,
                    "activeModelId": None,
                    "filesPresent": files_present,
                    "state": "failed",
                    "error": f"Missing optional packages: {', '.join(missing)}",
                },
                "dependencies": {
                    "available": False,
                    "missing": missing,
                    "versions": versions,
                },
            }
        if not files_present:
            return {
                "retrievalMode": "keyword",
                "retrievalReason": "missing_model_files",
                "model": {
                    "revision": REVISION,
                    "encoderVersion": ENCODER_VERSION,
                    "activeModelId": None,
                    "filesPresent": False,
                    "state": "absent",
                    "error": "The local memory model files are missing.",
                },
                "dependencies": {
                    "available": True,
                    "missing": [],
                    "versions": versions,
                },
            }

        if isinstance(existing, _SharedEntry):
            if existing.state == "ready" and existing.instance is not None:
                return {
                    "retrievalMode": "semantic",
                    "retrievalReason": "ready",
                    "model": {
                        "revision": REVISION,
                        "encoderVersion": ENCODER_VERSION,
                        "activeModelId": str(existing.instance.model_id),
                        "filesPresent": True,
                        "state": "ready",
                        "error": None,
                    },
                    "dependencies": {
                        "available": True,
                        "missing": [],
                        "versions": versions,
                    },
                }
            if existing.state == "initializing":
                return {
                    "retrievalMode": "semantic",
                    "retrievalReason": "initializing",
                    "model": {
                        "revision": REVISION,
                        "encoderVersion": ENCODER_VERSION,
                        "activeModelId": expected_id,
                        "filesPresent": True,
                        "state": "initializing",
                        "error": None,
                    },
                    "dependencies": {
                        "available": True,
                        "missing": [],
                        "versions": versions,
                    },
                }
            if existing.state == "failed" and existing.file_sig == sig:
                if (
                    existing.failure_reason == "checksum_mismatch"
                    or existing.failure_reason == "missing_model_files"
                    or time.monotonic() < existing.retry_after
                ):
                    return {
                        "retrievalMode": "keyword",
                        "retrievalReason": existing.failure_reason or "init_error",
                        "model": {
                            "revision": REVISION,
                            "encoderVersion": ENCODER_VERSION,
                            "activeModelId": None,
                            "filesPresent": True,
                            "state": "failed",
                            "error": existing.error_message,
                        },
                        "dependencies": {
                            "available": True,
                            "missing": [],
                            "versions": versions,
                        },
                    }
        elif existing is not None:
            return {
                "retrievalMode": "semantic",
                "retrievalReason": "ready",
                "model": {
                    "revision": REVISION,
                    "encoderVersion": ENCODER_VERSION,
                    "activeModelId": str(getattr(existing, "model_id", expected_id)),
                    "filesPresent": True,
                    "state": "ready",
                    "error": None,
                },
                "dependencies": {
                    "available": True,
                    "missing": [],
                    "versions": versions,
                },
            }

        return {
            "retrievalMode": "semantic",
            "retrievalReason": "ready_on_demand",
            "model": {
                "revision": REVISION,
                "encoderVersion": ENCODER_VERSION,
                "activeModelId": expected_id,
                "filesPresent": True,
                "state": "idle",
                "error": None,
            },
            "dependencies": {
                "available": True,
                "missing": [],
                "versions": versions,
            },
        }


def _profile_settings(profile_dir: Path | None) -> dict:
    if profile_dir is None:
        return {}
    try:
        cfg = json.loads(
            (profile_dir / "curation.json").read_text(encoding="utf-8-sig")
        )
    except (OSError, ValueError):
        return {}
    return cfg if isinstance(cfg, dict) else {}


def semantic_disabled_by_config(profile_dir: Path | None) -> bool:
    return _profile_settings(profile_dir).get("semantic") is False


def resolve_model_directory(profile_dir: Path | None = None) -> Path | None:
    """Resolve the active local model directory with consistent setup/runtime precedence.

    Precedence:
    1. Disabled in profile curation.json (semantic: false) -> None.
    2. Explicit ELLIE_EMBEDDING_DIRECTORY override (never bypassed).
    3. Prefer the bundle unless setup verified a profile copy in its place.
       Check sizes here and verify pinned hashes lazily before loading.
    """
    config = _profile_settings(profile_dir)
    if config.get("semantic") is False:
        return None
    override = (os.environ.get("ELLIE_EMBEDDING_DIRECTORY") or "").strip()
    if override:
        path = Path(override)
        if (path / "model.onnx").is_file() and (path / "tokenizer.json").is_file():
            return path
        return None
    candidates: list[Path] = []
    bundled = _bundled_model_directory()
    if (bundled / "model.onnx").is_file() and (bundled / "tokenizer.json").is_file():
        candidates.append(bundled)
    if profile_dir is not None:
        profile_model = profile_dir / "models" / "multilingual-e5-small"
        if (
            (profile_model / "model.onnx").is_file()
            and (profile_model / "tokenizer.json").is_file()
            and profile_model != bundled
        ):
            candidates.append(profile_model)
    if not candidates:
        return None
    if config.get("prefer_profile_model") is True:
        candidates.reverse()
    for candidate in candidates:
        if sizes_match(candidate):
            return candidate
    return candidates[0]


def default_embedder(profile_dir: Path | None = None) -> DeferredEmbedder | None:
    directory = resolve_model_directory(profile_dir)
    return DeferredEmbedder(directory) if directory is not None else None

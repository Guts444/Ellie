"""Fetch and SHA-256 verify the pinned multilingual-e5-small ONNX model and tokenizer."""

from __future__ import annotations

import hashlib
import json
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
FILES = [
    {
        "Remote": "onnx/model_qint8_avx512_vnni.onnx",
        "Local": "model.onnx",
        "Hash": "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
    },
    {
        "Remote": "onnx/tokenizer.json",
        "Local": "tokenizer.json",
        "Hash": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
    },
]
_MAX_BYTES = {
    "model.onnx": 128 << 20,
    "tokenizer.json": 24 << 20,
}
_EXPECTED_SIZES = {
    "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88": 118346824,
    "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39": 17082730,
}
_DEFAULT_MAX_BYTES = 200 << 20
_CHUNK_BYTES = 1 << 20
_STDLIB_URLOPEN = urllib.request.urlopen


class _HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse redirects away from HTTPS when downloading pinned assets."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if urllib.parse.urlsplit(newurl).scheme.lower() != "https":
            raise ValueError("Refusing non-HTTPS model redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open_https(url: str, *, timeout: float = 60.0):
    if urllib.parse.urlsplit(url).scheme.lower() != "https":
        raise ValueError("Model download URL must use HTTPS")
    if urllib.request.urlopen is not _STDLIB_URLOPEN:
        return urllib.request.urlopen(url, timeout=timeout)
    opener = urllib.request.build_opener(_HttpsOnlyRedirectHandler())
    return opener.open(url, timeout=timeout)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(_CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def sizes_match(dest: Path) -> bool:
    """Fast O(1) stat check for pinned asset sizes without hashing full files."""
    for entry in FILES:
        name = entry["Local"]
        target = dest / name
        try:
            if not target.is_file():
                return False
            actual = target.stat().st_size
        except OSError:
            return False
        expected = entry.get("Size")
        if expected is None:
            expected = _EXPECTED_SIZES.get(str(entry.get("Hash", "")).lower())
        if expected is not None:
            if actual != expected:
                return False
        elif actual <= 0:
            return False
    return True


def verify_local(dest: Path) -> bool:
    """Return True only when all pinned assets exist in *dest* and match SHA-256."""
    for entry in FILES:
        target = dest / entry["Local"]
        try:
            if not target.is_file() or _sha256(target) != entry["Hash"].lower():
                return False
        except OSError:
            return False
    return True


def fetch(dest: Path):
    """Verify both assets before publishing either. Only invoked by explicit setup."""
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest) as scratch:
        staged = Path(scratch)
        for entry in FILES:
            target = dest / entry["Local"]
            expected = entry["Hash"].lower()
            if target.is_file() and _sha256(target) == expected:
                continue
            tmp = staged / entry["Local"]
            url = f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{REVISION}/{entry['Remote']}"
            limit = _MAX_BYTES.get(entry["Local"], _DEFAULT_MAX_BYTES)
            digest = hashlib.sha256()
            written = 0
            with _open_https(url, timeout=60) as response, tmp.open("xb") as stream:
                while True:
                    chunk = response.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > limit:
                        raise ValueError("Model download exceeded size limit")
                    digest.update(chunk)
                    stream.write(chunk)
            if digest.hexdigest().lower() != expected:
                raise ValueError("Model checksum mismatch")
        provenance = {
            "model": "intfloat/multilingual-e5-small",
            "revision": REVISION,
            "license": "MIT",
            "files": FILES,
        }
        (staged / "provenance.json").write_text(
            json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
        )
        for path in list(staged.iterdir()):
            path.replace(dest / path.name)

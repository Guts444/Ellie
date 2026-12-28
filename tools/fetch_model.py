"""Fetch and SHA-256 verify the pinned multilingual-e5-small ONNX model and tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import json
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


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def main() -> None:
    default_dest = (
        Path(__file__).resolve().parents[1] / "models" / "multilingual-e5-small"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=default_dest)
    args = parser.parse_args()
    dest = args.destination.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    for entry in FILES:
        target = dest / entry["Local"]
        if target.is_file() and _sha256(target) == entry["Hash"]:
            continue
        tmp = dest / (entry["Local"] + ".download")
        url = f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{REVISION}/{entry['Remote']}"
        urllib.request.urlretrieve(url, tmp)
        if _sha256(tmp) != entry["Hash"]:
            tmp.unlink(missing_ok=True)
            raise SystemExit(
                "Downloaded memory model checksum mismatch; the unverified file was not installed."
            )
        tmp.replace(target)
    provenance = {
        "model": "intfloat/multilingual-e5-small",
        "revision": REVISION,
        "license": "MIT",
        "files": FILES,
    }
    (dest / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print("Pinned local memory model and tokenizer verified.")


if __name__ == "__main__":
    main()

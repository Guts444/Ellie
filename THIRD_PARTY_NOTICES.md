# Third-Party Notices

The Ellie source repository is licensed under the MIT License (see `LICENSE`).
The keyword-only plugin (`dist-keyword/ellie`) uses only the Python 3.11+ standard library
and includes no third-party runtime dependencies or model weights.

Optional semantic bundles (`dist/ellie`) include quantized embedding model weights and
rely on optional third-party Python packages listed below. Retain this file and `LICENSE`
when distributing built bundles.

## Local Embedding Model (semantic bundle only)
- **Component**: `intfloat/multilingual-e5-small` (pinned commit `614241f622f53c4eeff9890bdc4f31cfecc418b3`)
- **Files and SHA-256 checksums** (also recorded in `models/multilingual-e5-small/provenance.json`):
  - `onnx/model_qint8_avx512_vnni.onnx` -> `model.onnx` (`dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88`)
  - `onnx/tokenizer.json` -> `tokenizer.json` (`0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39`)
- **License**: MIT License (derived from XLM-RoBERTa [MIT] and SentencePiece [Apache-2.0])
- **Source**: https://huggingface.co/intfloat/multilingual-e5-small

## Optional Semantic Runtime Dependencies (not bundled in source)
- **ONNX Runtime** (`onnxruntime`): MIT License — https://github.com/microsoft/onnxruntime
- **Hugging Face Tokenizers** (`tokenizers`): Apache License, Version 2.0 — https://github.com/huggingface/tokenizers
- **NumPy** (`numpy`): BSD 3-Clause License — https://github.com/numpy/numpy

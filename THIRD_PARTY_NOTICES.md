# Third-Party Notices

The Ellie source repository is licensed under the MIT License (see `LICENSE`).
Built self-contained plugin bundles (`dist/ellie` and `dist-keyword/ellie`) redistribute
runtime libraries, native packages, and optionally quantized embedding model weights from
the third-party projects listed below. Retain this file and `LICENSE` when distributing
built bundles.

## .NET Runtime and Libraries
- **Component**: .NET 10 Self-Contained Runtime and `Microsoft.Data.Sqlite` (10.0.14)
- **License**: MIT License (Copyright (c) .NET Foundation and Contributors)
- **Source**: https://github.com/dotnet/runtime and https://github.com/dotnet/efcore

## SQLitePCLRaw and SQLite
- **Component**: `SQLitePCLRaw.bundle_e_sqlite3` (3.0.5)
- **License**: Apache License, Version 2.0 (SQLitePCLRaw) and Public Domain (SQLite)
- **Source**: https://github.com/ericsink/SQLitePCL.raw
- **Notice**: Licensed under the Apache License, Version 2.0 (the "License"); you may not
  use this file except in compliance with the License. You may obtain a copy of the License
  at http://www.apache.org/licenses/LICENSE-2.0. Unless required by applicable law or agreed
  to in writing, software distributed under the License is distributed on an "AS IS" BASIS,
  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License
  for the specific language governing permissions and limitations under the License.

## ONNX Runtime
- **Component**: `Microsoft.ML.OnnxRuntime` (1.31.1)
- **License**: MIT License (Copyright (c) Microsoft Corporation)
- **Source**: https://github.com/microsoft/onnxruntime

## Hugging Face Tokenizers (.NET binding & Rust library)
- **Component**: `Tokenizers.HuggingFace` (3.23.1) wrapping Hugging Face `tokenizers`
- **License**: MIT License (.NET wrapper) and Apache License, Version 2.0 (Hugging Face `tokenizers`)
- **Source**: https://github.com/huggingface/tokenizers
- **Notice**: The underlying `tokenizers` library is licensed under the Apache License,
  Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

## Local Embedding Model (semantic build only)
- **Component**: `intfloat/multilingual-e5-small` (revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`,
  `onnx/model_qint8_avx512_vnni.onnx` and `onnx/tokenizer.json`)
- **License**: MIT License (derived from XLM-RoBERTa / SentencePiece)
- **Source**: https://huggingface.co/intfloat/multilingual-e5-small

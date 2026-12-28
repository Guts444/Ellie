"""Run under the separate benchmark venv. Inject a local E5 encoder, keep Mem0 ranking."""

import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from cases import CASES, DOCUMENTS

temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
os.environ.update(MEM0_TELEMETRY="false", MEM0_DIR=temp.name, HF_HUB_OFFLINE="1")
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from mem0 import Memory
from mem0.embeddings.base import EmbeddingBase
from mem0.utils.factory import EmbedderFactory, LlmFactory

root = Path(__file__).resolve().parents[1]
model = root / "dist/ellie/engine/Models/multilingual-e5-small"


class LocalE5(EmbeddingBase):
    def __init__(self):
        super().__init__()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model / "model.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))

    def embed(self, text, memory_action="add"):
        prefix = "query: " if memory_action == "search" else "passage: user: "
        ids = np.array([self.tokenizer.encode(prefix + text).ids], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        if any(i.name == "token_type_ids" for i in self.session.get_inputs()):
            feed["token_type_ids"] = np.zeros_like(ids)
        vector = self.session.run(None, feed)[0].mean(axis=1)[0]
        return (vector / np.linalg.norm(vector)).tolist()


with (
    patch.object(EmbedderFactory, "create", return_value=LocalE5()),
    patch.object(LlmFactory, "create", return_value=None),
):
    memory = Memory.from_config(
        {
            "vector_store": {
                "provider": "qdrant",
                "config": {
                    "path": str(Path(temp.name) / "vectors"),
                    "embedding_model_dims": 384,
                },
            }
        }
    )
for doc in DOCUMENTS:
    memory.add(doc, user_id="synthetic", infer=False)
ranks = []
for _, target, _, query in CASES:
    matches = memory.search(query, top_k=3, filters={"user_id": "synthetic"})["results"]
    texts = [m["memory"] for m in matches]
    ranks.append(texts.index(target) + 1 if target in texts else 0)
print(json.dumps(ranks))

memory.vector_store.client.close()

"""Original-message recall in the isolated Mem0 environment."""

import json

from cases import CASES, DOCUMENTS
from evaluation.local_mem0 import create_memory

memory = create_memory()
for doc in DOCUMENTS:
    memory.add(doc, user_id="synthetic", infer=False)
ranks = []
for _, target, _, query in CASES:
    matches = memory.search(query, top_k=3, filters={"user_id": "synthetic"})["results"]
    texts = [m["memory"] for m in matches]
    ranks.append(texts.index(target) + 1 if target in texts else 0)
print(json.dumps(ranks))

memory.vector_store.client.close()

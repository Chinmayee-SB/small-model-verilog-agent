"""Knowledge retrieval backends.

Order of preference:
1. Local index at data/indexes/knowledge (scripts/build_knowledge_index.py),
   embedded with the model in configs/models.toml.
2. The paper's hosted Pinecone index, if PINECONE_API_KEY and OPENAI_API_KEY
   are set.
3. Nothing: return an empty list so the run continues without knowledge.
"""

import os
from pathlib import Path

KNOWLEDGE_INDEX = Path(os.environ.get("KNOWLEDGE_INDEX", "data/indexes/knowledge"))


def knowledge_available() -> bool:
    from rtl_harness.core.embeddings import VectorStore

    if VectorStore.exists(KNOWLEDGE_INDEX):
        return True
    return bool(os.environ.get("PINECONE_API_KEY") and os.environ.get("OPENAI_API_KEY"))


def _query_local(query_text_list, mytop_k):
    from rtl_harness.core.embeddings import VectorStore

    store = VectorStore.load(KNOWLEDGE_INDEX)
    seen, ans = set(), []
    for _, record in store.query_many(query_text_list, top_k=mytop_k):
        if record["id"] in seen:
            continue
        seen.add(record["id"])
        ans.append(record)
    return ans


def _query_pinecone(query_text_list, mytop_k):
    from langchain_openai import OpenAIEmbeddings
    from pinecone import Pinecone

    pinecone_client = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    index = pinecone_client.Index(name="textbooks-pa")
    openai_embedding_model = OpenAIEmbeddings(
        model="text-embedding-3-large",
        openai_api_key=os.environ["OPENAI_API_KEY"],
        request_timeout=30,
    )
    ans = []
    for query_text in query_text_list:
        query_embedding = openai_embedding_model.embed_query(query_text)
        matches = index.query(
            vector=query_embedding,
            top_k=mytop_k,
            include_values=False,
            include_metadata=True,
            namespace="textbooks",
            _request_timeout=(5, 20),
        )["matches"]
        ans.extend(m["metadata"] for m in matches)
    return ans


def queryPinecone(query_text_list, mytop_k=10):
    from rtl_harness.core.embeddings import VectorStore

    if VectorStore.exists(KNOWLEDGE_INDEX):
        return _query_local(query_text_list, mytop_k)
    if os.environ.get("PINECONE_API_KEY") and os.environ.get("OPENAI_API_KEY"):
        return _query_pinecone(query_text_list, mytop_k)
    print("[knowledge] no local index and no Pinecone keys; returning no documents")
    return []

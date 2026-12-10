import json
import os
import shutil
import chromadb
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "zomato_help_center"


def main() -> None:
    docs = json.load(open("data/help_center.json", "r", encoding="utf-8"))
    raw_texts = [d["text"] for d in docs]
    indexed_texts = [f"{d['doc_id']}: {d['text']}" for d in docs]
    doc_ids = [d["doc_id"] for d in docs]
    metadatas = [{"category": d["doc_id"].split("-")[1], "doc_id": d["doc_id"]} for d in docs]

    max_raw_len = max(len(t) for t in raw_texts)
    max_idx_len = max(len(t) for t in indexed_texts)

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    raw_chunks = splitter.split_text("\n\n".join(raw_texts))
    per_doc_chunks = [len(splitter.split_text(t)) for t in indexed_texts]
    assert all(c == 1 for c in per_doc_chunks), f"Expected 1 chunk per doc, got {per_doc_chunks}"

    model = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = model.encode(indexed_texts, normalize_embeddings=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    assert embeddings.shape == (len(docs), 384), f"Unexpected shape: {embeddings.shape}"
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6), f"Embeddings not unit length: {norms}"

    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
    )
    collection.add(
        ids=doc_ids,
        documents=indexed_texts,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )

    q_vec = model.encode(["How do I get a refund for a wrong item?"], normalize_embeddings=True).tolist()
    filtered_res = collection.query(
        query_embeddings=q_vec,
        n_results=2,
        where={"category": "RF"},
    )

    print(f"Max policy text len: {max_raw_len} | Max indexed string len: {max_idx_len} | Chunks per doc: 1")
    print(f"Embedding dim: {embeddings.shape[1]} | Max unit-norm diff: {np.max(np.abs(norms - 1.0)):.2e}")
    print(f"Chroma collection count: {collection.count()}")
    print(f"Metadata filter (category='RF') top match: {filtered_res['ids'][0][0]} (dist={filtered_res['distances'][0][0]:.4f})")


if __name__ == "__main__":
    main()
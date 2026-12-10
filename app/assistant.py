import json
import os
import re
import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from guardrails.input_guard import run_input_guard
from guardrails.output_guard import sanitize_output

REFUSAL_TEXT = "I don't have information about that. Please contact support."
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHROMA_DIR = "chroma_store"
COLLECTION_NAME = "zomato_help_center"
DEFAULT_SIM_THRESHOLD = 0.35

ALLOWED_CATEGORIES = [
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
]


def tokenize_alnum(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class SupportAssistant:
    def __init__(self, sim_threshold: float = DEFAULT_SIM_THRESHOLD):
        self.sim_threshold = sim_threshold
        self.docs = json.load(open("data/help_center.json", "r", encoding="utf-8"))
        self.doc_ids = [d["doc_id"] for d in self.docs]
        self.indexed_texts = [f"{d['doc_id']}: {d['text']}" for d in self.docs]
        self.id_to_text = dict(zip(self.doc_ids, self.indexed_texts))

        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)
        self.cross_encoder = CrossEncoder(CROSS_ENCODER_NAME)

        # BM25 over alphanumeric tokens
        tokenized_corpus = [tokenize_alnum(t) for t in self.indexed_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Connect to persisted ChromaDB (or rebuild in-memory if missing inside container)
        if os.path.exists(CHROMA_DIR):
            self.chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
            try:
                self.collection = self.chroma_client.get_collection(COLLECTION_NAME)
            except Exception:
                self.collection = self._build_ephemeral_collection()
        else:
            self.collection = self._build_ephemeral_collection()

    def _build_ephemeral_collection(self):
        client = chromadb.Client()
        col = client.create_collection(
            name=COLLECTION_NAME,
            configuration={"hnsw": {"space": "cosine"}},
        )
        embs = self.embedder.encode(self.indexed_texts, normalize_embeddings=True).tolist()
        metas = [{"category": d.split("-")[1], "doc_id": d} for d in self.doc_ids]
        col.add(ids=self.doc_ids, documents=self.indexed_texts, embeddings=embs, metadatas=metas)
        return col

    def retrieve_dense(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        q_emb = self.embedder.encode([query], normalize_embeddings=True).tolist()
        res = self.collection.query(query_embeddings=q_emb, n_results=min(top_k, len(self.doc_ids)))
        ids = res["ids"][0]
        dists = res["distances"][0]
        # Cosine space: similarity = 1 - distance
        return [(doc_id, float(1.0 - dist)) for doc_id, dist in zip(ids, dists)]

    def retrieve_bm25(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        q_tokens = tokenize_alnum(query)
        scores = self.bm25.get_scores(q_tokens)
        ranked = [
            (self.doc_ids[i], float(scores[i]))
            for i in np.argsort(scores)[::-1]
            if scores[i] > 0.0
        ]
        return ranked[:top_k]

    def retrieve_hybrid_rrf(self, query: str, k: int = 60, top_k: int = 10) -> list[tuple[str, float]]:
        dense_res = self.retrieve_dense(query, top_k=top_k)
        bm25_res = self.retrieve_bm25(query, top_k=top_k)
        rrf_scores: dict[str, float] = {}
        for rank, (doc_id, _) in enumerate(dense_res, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        for rank, (doc_id, _) in enumerate(bm25_res, start=1):
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + 1.0 / (k + rank)
        return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

    def retrieve_reranked(self, query: str, top_k: int = 10) -> list[tuple[str, float]]:
        hybrid = self.retrieve_hybrid_rrf(query, k=60, top_k=top_k)
        if not hybrid:
            return []
        pairs = [(query, self.id_to_text[doc_id]) for doc_id, _ in hybrid]
        ce_scores = self.cross_encoder.predict(pairs)
        reranked = [(hybrid[i][0], float(ce_scores[i])) for i in range(len(hybrid))]
        reranked.sort(key=lambda x: x[1], reverse=True)
        return reranked

    def answer(self, question: str, threshold: float | None = None) -> dict:
        thresh = self.sim_threshold if threshold is None else threshold
        in_guard = run_input_guard(question)
        if in_guard["blocked"]:
            return {
                "answer": in_guard["override_response"],
                "refused": True,
                "sources": [],
                "guardrail_decisions": {
                    "input_guard": in_guard["reason"],
                    "threshold_guard": "skipped",
                    "output_guard": "skipped",
                },
            }

        dense_top = self.retrieve_dense(question, top_k=1)
        top_sim = dense_top[0][1] if dense_top else 0.0
        if top_sim < thresh:
            return {
                "answer": REFUSAL_TEXT,
                "refused": True,
                "sources": [],
                "guardrail_decisions": {
                    "input_guard": "passed",
                    "threshold_guard": f"refused (top_sim={top_sim:.4f} < {thresh:.2f})",
                    "output_guard": "skipped",
                },
            }

        reranked = self.retrieve_reranked(question, top_k=3)
        top_docs = [self.id_to_text[doc_id] for doc_id, _ in reranked[:2]]
        # Grounded policy response built directly from retrieved policy text
        raw_answer = " ".join([txt.split(": ", 1)[1] for txt in top_docs])
        out_guard = sanitize_output(raw_answer)

        return {
            "answer": out_guard["text"],
            "refused": False,
            "sources": [doc_id for doc_id, _ in reranked[:2]],
            "guardrail_decisions": {
                "input_guard": "passed",
                "threshold_guard": f"passed (top_sim={top_sim:.4f} >= {thresh:.2f})",
                "output_guard": f"pii_masked={out_guard['pii_masked_count']}, links_removed={out_guard['links_removed_count']}",
            },
        }
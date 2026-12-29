
import re
from pathlib import Path

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient


# ==============================================
# 1. CONFIGURATION
# ==============================================

BASE_DIR = Path(__file__).resolve().parents[2]

DB_PATH = (
    BASE_DIR
    / "day1"
    / "vector_database"
    / "qdrant_data"
)

COLLECTION_NAME = "deep_learning_documents"

DENSE_TOP_K = 10
SPARSE_TOP_K = 10
FINAL_TOP_K = 5

RRF_K = 60


# ==============================================
# 2. LOAD MODELS
# ==============================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded.")

print("\nLoading cross-encoder reranker...")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

print("Reranker loaded.")


# ==============================================
# 3. CONNECT TO QDRANT
# ==============================================

client = QdrantClient(
    path=str(DB_PATH)
)

if not client.collection_exists(COLLECTION_NAME):
    client.close()
    raise ValueError("Qdrant collection not found.")


# ==============================================
# 4. LOAD DOCUMENT CHUNKS
# ==============================================

def load_all_chunks():

    all_chunks = []
    offset = None

    while True:

        points, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False
        )

        for point in points:

            payload = point.payload or {}

            content = payload.get("content", "")

            if not content.strip():
                continue

            chunk_id = str(
                payload.get("chunk_id", point.id)
            )

            all_chunks.append({
                "id": chunk_id,
                "content": content,
                "payload": payload
            })

        if next_offset is None:
            break

        offset = next_offset

    return all_chunks


# ==============================================
# 5. TOKENIZE TEXT FOR BM25
# ==============================================

def tokenize(text):

    return re.findall(
        r"\b\w+\b",
        text.lower()
    )


# ==============================================
# 6. PREPARE BM25 INDEX
# ==============================================

print("\nLoading document chunks...")

documents = load_all_chunks()

if not documents:
    client.close()
    raise ValueError("No readable chunks found in Qdrant.")

tokenized_documents = [
    tokenize(doc["content"])
    for doc in documents
]

bm25 = BM25Okapi(tokenized_documents)

print("Total chunks loaded:", len(documents))


# ==============================================
# 7. DENSE RETRIEVAL
# ==============================================

def dense_search(question):

    query_vector = embedding_model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=DENSE_TOP_K,
        with_payload=True
    ).points

    output = []

    for result in results:

        payload = result.payload or {}

        output.append({
            "id": str(
                payload.get("chunk_id", result.id)
            ),
            "content": payload.get("content", ""),
            "payload": payload,
            "score": float(result.score)
        })

    return output


# ==============================================
# 8. SPARSE RETRIEVAL USING BM25
# ==============================================

def sparse_search(question):

    query_tokens = tokenize(question)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )

    output = []

    for index in ranked_indices[:SPARSE_TOP_K]:

        output.append({
            "id": documents[index]["id"],
            "content": documents[index]["content"],
            "payload": documents[index]["payload"],
            "score": float(scores[index])
        })

    return output


# ==============================================
# 9. RECIPROCAL RANK FUSION
# ==============================================

def reciprocal_rank_fusion(
    dense_results,
    sparse_results
):

    fused = {}

    ranked_lists = [
        dense_results,
        sparse_results
    ]

    for ranked_list in ranked_lists:

        for rank, item in enumerate(
            ranked_list,
            start=1
        ):

            chunk_id = item["id"]

            if chunk_id not in fused:

                fused[chunk_id] = {
                    **item,
                    "rrf_score": 0.0
                }

            fused[chunk_id]["rrf_score"] += (
                1 / (RRF_K + rank)
            )

    return sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )


# ==============================================
# 10. CROSS-ENCODER RERANKING
# ==============================================

def rerank_results(question, candidates):

    if not candidates:
        return []

    pairs = [
        (question, item["content"])
        for item in candidates
    ]

    scores = reranker.predict(pairs)

    for item, score in zip(candidates, scores):

        item["rerank_score"] = float(score)

    return sorted(
        candidates,
        key=lambda item: item["rerank_score"],
        reverse=True
    )


# ==============================================
# 11. COMPLETE HYBRID RETRIEVAL
# ==============================================

def advanced_retrieval(question):

    print("\n[1] Running dense retrieval...")

    dense_results = dense_search(question)

    print(
        "Dense results:",
        len(dense_results)
    )

    print("\n[2] Running BM25 sparse retrieval...")

    sparse_results = sparse_search(question)

    print(
        "Sparse results:",
        len(sparse_results)
    )

    print("\n[3] Combining results using RRF...")

    fused_results = reciprocal_rank_fusion(
        dense_results,
        sparse_results
    )

    print(
        "Fused candidates:",
        len(fused_results)
    )

    print("\n[4] Reranking candidates...")

    reranked_results = rerank_results(
        question,
        fused_results
    )

    return reranked_results[:FINAL_TOP_K]


# ==============================================
# 12. INTERACTIVE SEARCH
# ==============================================

def main():

    print("\n======================================")
    print(" ADVANCED HYBRID RAG RETRIEVAL")
    print("======================================")

    print("Dense: Sentence Transformers + Qdrant")
    print("Sparse: BM25")
    print("Fusion: Reciprocal Rank Fusion")
    print("Reranking: Cross-Encoder")

    while True:

        question = input(
            "\nEnter question (exit to stop): "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        results = adaptive_retrieval(question)

        print("\n========== FINAL RESULTS ==========")

        for rank, item in enumerate(
            results,
            start=1
        ):

            print(f"\nResult {rank}")

            print("Chunk ID:", item["id"])

            print(
                "RRF score:",
                round(item["rrf_score"], 5)
            )

            print(
                "Rerank score:",
                round(item["rerank_score"], 4)
            )

            print("\nContent:")
            print(item["content"][:1200])

            print("-" * 60)

# ==============================================
# 13. ADAPTIVE QUERY ROUTER
# ==============================================

def classify_query(question):

    query = question.lower()

    comparison_words = [
        "compare",
        "difference",
        "versus",
        "vs",
        "advantages and disadvantages"
    ]

    exact_words = [
        "exact term",
        "exact keyword",
        "find the word",
        "search for the term"
    ]

    # Comparison questions use hybrid retrieval
    if any(word in query for word in comparison_words):
        return "hybrid"

    # Exact terminology queries use BM25
    if any(word in query for word in exact_words):
        return "sparse"

    # Default: semantic retrieval
    return "dense"


# ==============================================
# 14. ADAPTIVE RETRIEVAL
# ==============================================

def adaptive_retrieval(question):

    strategy = classify_query(question)

    print("\nSelected strategy:", strategy)

    if strategy == "dense":

        results = dense_search(question)

        return results[:FINAL_TOP_K]

    elif strategy == "sparse":

        results = sparse_search(question)

        return results[:FINAL_TOP_K]

    elif strategy == "hybrid":

        results = advanced_retrieval(question)

        return results

    return []



if __name__ == "__main__":

    try:
        main()

    finally:
        client.close()
        print("\nQdrant connection closed.")


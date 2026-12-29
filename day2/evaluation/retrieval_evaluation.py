
import json
from pathlib import Path

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

DB_PATH = (
    BASE_DIR
    / "day1"
    / "vector_database"
    / "qdrant_data"
)

COLLECTION_NAME = "deep_learning_documents"

DATASET_PATH = (
    BASE_DIR
    / "day2"
    / "evaluation"
    / "evaluation_dataset.json"
)

OUTPUT_PATH = (
    BASE_DIR
    / "day2"
    / "evaluation"
    / "evaluation_results.json"
)

TOP_K = 5


# ==========================================
# 2. LOAD DATASET
# ==========================================

with open(DATASET_PATH, "r", encoding="utf-8") as file:
    dataset = json.load(file)


# ==========================================
# 3. LOAD EMBEDDING MODEL
# ==========================================

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)


# ==========================================
# 4. CONNECT TO QDRANT
# ==========================================

client = QdrantClient(path=str(DB_PATH))


# ==========================================
# 5. RETRIEVE CHUNKS
# ==========================================

def retrieve(question):

    query_vector = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=TOP_K,
        with_payload=True
    ).points

    return results


# ==========================================
# 6. EVALUATION METRICS
# ==========================================

def precision_at_k(retrieved_ids, relevant_ids):

    if not retrieved_ids:
        return 0.0

    relevant_found = sum(
        1 for chunk_id in retrieved_ids
        if chunk_id in relevant_ids
    )

    return relevant_found / len(retrieved_ids)


def recall_at_k(retrieved_ids, relevant_ids):

    if not relevant_ids:
        return 0.0

    relevant_found = sum(
        1 for chunk_id in retrieved_ids
        if chunk_id in relevant_ids
    )

    return relevant_found / len(relevant_ids)


def reciprocal_rank(retrieved_ids, relevant_ids):

    for rank, chunk_id in enumerate(retrieved_ids, start=1):

        if chunk_id in relevant_ids:
            return 1 / rank

    return 0.0


# ==========================================
# 7. RUN EVALUATION
# ==========================================

evaluation_results = []

for item in dataset:

    question = item["question"]

    relevant_ids = set(
        item["relevant_chunk_ids"]
    )

    results = retrieve(question)

    retrieved_ids = [
        str(result.payload.get("chunk_id", result.id))
        for result in results
    ]

    precision = precision_at_k(
        retrieved_ids,
        relevant_ids
    )

    recall = recall_at_k(
        retrieved_ids,
        relevant_ids
    )

    mrr = reciprocal_rank(
        retrieved_ids,
        relevant_ids
    )

    result = {
        "question": question,
        "retrieved_ids": retrieved_ids,
        "relevant_ids": list(relevant_ids),
        "precision_at_k": precision,
        "recall_at_k": recall,
        "mrr": mrr
    }

    evaluation_results.append(result)

    print("\nQuestion:", question)
    print("Retrieved:", retrieved_ids)
    print("Precision@K:", round(precision, 3))
    print("Recall@K:", round(recall, 3))
    print("MRR:", round(mrr, 3))


# ==========================================
# 8. CALCULATE AVERAGES
# ==========================================

count = len(evaluation_results)

if count:

    average_precision = sum(
        r["precision_at_k"]
        for r in evaluation_results
    ) / count

    average_recall = sum(
        r["recall_at_k"]
        for r in evaluation_results
    ) / count

    average_mrr = sum(
        r["mrr"]
        for r in evaluation_results
    ) / count

else:
    average_precision = 0
    average_recall = 0
    average_mrr = 0


summary = {
    "top_k": TOP_K,
    "total_questions": count,
    "average_precision_at_k": average_precision,
    "average_recall_at_k": average_recall,
    "average_mrr": average_mrr,
    "individual_results": evaluation_results
}


# ==========================================
# 9. SAVE RESULTS
# ==========================================

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

    json.dump(
        summary,
        file,
        indent=4
    )

print("\n========== FINAL EVALUATION ==========")

print("Average Precision:", round(average_precision, 3))
print("Average Recall:", round(average_recall, 3))
print("Average MRR:", round(average_mrr, 3))

print("\nResults saved to:", OUTPUT_PATH)

client.close()

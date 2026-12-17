
from pathlib import Path

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[2]

DB_PATH = (
    BASE_DIR
    / "day1"
    / "vector_database"
    / "qdrant_data"
)

COLLECTION_NAME = "deep_learning_documents"

# Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Connect to database
client = QdrantClient(path=str(DB_PATH))

while True:
    question = input("\nAsk a question (type exit): ")

    if question.lower() == "exit":
        break

    # Convert question into vector
    query_vector = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    # Search database
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=5,
        with_payload=True
    ).points

    print("\nRETRIEVED RESULTS\n")

    for i, result in enumerate(results, start=1):

        print(f"\nResult {i}")
        print("Score:", round(result.score, 4))
        print("Content:")

        print(
            result.payload.get("content", "")
        )

        print("-" * 60)

client.close()

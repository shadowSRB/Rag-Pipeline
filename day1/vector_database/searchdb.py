
from pathlib import Path

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# STEP 1: Define database path
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "qdrant_data"

# STEP 2: Connect to Qdrant
client = QdrantClient(path=str(DB_PATH))

collection_name = "deep_learning_documents"

# STEP 3: Load the same embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# STEP 4: Ask a question
query = "Explain Neural Networks"

# STEP 5: Convert query into vector
query_vector = model.encode(
    query,
    normalize_embeddings=True
).tolist()

# STEP 6: Search database
results = client.query_points(
    collection_name=collection_name,
    query=query_vector,
    limit=3,
    with_payload=True
).points

# STEP 7: Display results
print("\nTOP SEARCH RESULTS\n")

for index, result in enumerate(results, start=1):

    print(f"\nRESULT {index}")

    print("Score:", result.score)

    print("Chunk ID:", result.payload["chunk_id"])

    print("Source:", result.payload["metadata"]["source"])

    print("\nContent:")
    print(result.payload["content"])

    print("-" * 60)

client.close()

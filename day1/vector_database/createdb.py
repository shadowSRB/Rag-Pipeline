
import json
import numpy as np

from pathlib import Path
from qdrant_client import QdrantClient, models

# STEP 1: Define paths
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

EMBEDDING_FILE = (
    PROJECT_DIR / "embeddings" /
    "output" / "document_embeddings.npy"
)

DOCUMENT_FILE = (
    PROJECT_DIR / "embeddings" /
    "output" / "embedded_documents.json"
)

DB_PATH = BASE_DIR / "qdrant_data"

# STEP 2: Load embeddings
embeddings = np.load(EMBEDDING_FILE)

# STEP 3: Load original documents
with open(DOCUMENT_FILE, "r", encoding="utf-8") as file:
    documents = json.load(file)

# STEP 4: Validate data
if len(embeddings) != len(documents):
    raise ValueError("Embedding and document counts do not match")

vector_size = embeddings.shape[1]

print("Total vectors:", len(embeddings))
print("Vector dimensions:", vector_size)

# STEP 5: Initialize local Qdrant
client = QdrantClient(path=str(DB_PATH))

collection_name = "deep_learning_documents"

# STEP 6: Create collection
if not client.collection_exists(collection_name):

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(
            size=vector_size,
            distance=models.Distance.COSINE
        )
    )

    print("Collection created successfully!")

else:
    print("Collection already exists.")

# STEP 7: Prepare points
points = []

for index, document in enumerate(documents):

    payload = {
        "chunk_id": document["chunk_id"],
        "content": document["content"],
        "metadata": document["metadata"]
    }

    points.append(
        models.PointStruct(
            id=index + 1,
            vector=embeddings[index].tolist(),
            payload=payload
        )
    )

# STEP 8: Upload points
client.upload_points(
    collection_name=collection_name,
    points=points,
    batch_size=64,
    wait=True
)

# STEP 9: Check collection information
info = client.get_collection(collection_name)

print("\nDATABASE CREATED!")
print("Collection:", collection_name)
print("Stored points:", info.points_count)

client.close()

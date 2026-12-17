
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"

# STEP 1: Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# STEP 2: Load stored vectors
document_embeddings = np.load(
    OUTPUT_DIR / "document_embeddings.npy"
)

# STEP 3: Load original chunks
with open(
    OUTPUT_DIR / "embedded_documents.json",
    "r",
    encoding="utf-8"
) as file:
    documents = json.load(file)

# STEP 4: Enter user query
query = "Explain the Adam optimization algorithm"

# STEP 5: Convert query into an embedding
query_embedding = model.encode(
    query,
    normalize_embeddings=True
)

# STEP 6: Calculate similarities
scores = document_embeddings @ query_embedding

# STEP 7: Find top 3 relevant chunks
top_indices = np.argsort(scores)[::-1][:3]

# STEP 8: Display results
print("\nSEARCH RESULTS\n")

for rank, index in enumerate(top_indices, start=1):

    print(f"\nRESULT {rank}")

    print("Similarity:", float(scores[index]))

    print("Content:")
    print(documents[index]["content"])

    print("-" * 60)

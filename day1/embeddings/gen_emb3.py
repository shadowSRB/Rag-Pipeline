
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer

# STEP 1: Define project paths
BASE_DIR = Path(__file__).resolve().parent

CHUNK_FILE = (
    BASE_DIR.parent
    / "chunking"
    / "chunks.json"
)

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# STEP 2: Load chunks
with open(CHUNK_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

# STEP 3: Extract text
texts = [
    item["content"]
    for item in chunks
]

# STEP 4: Load embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Model loaded!")
print("Dimensions:", model.get_sentence_embedding_dimension())

# STEP 5: Generate embeddings in batches
embeddings = model.encode(
    texts,
    batch_size=16,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True
)

# STEP 6: Save vectors
np.save(
    OUTPUT_DIR / "document_embeddings.npy",
    embeddings
)

# STEP 7: Save metadata and chunks
with open(
    OUTPUT_DIR / "embedded_documents.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        chunks,
        file,
        indent=4,
        ensure_ascii=False
    )

# STEP 8: Display information
print("\nEmbedding generation completed!")

print("Total chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)

print("\nFirst embedding:")
print(embeddings[0])

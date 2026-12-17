
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

sentences = [
    "Machine learning is a branch of artificial intelligence.",
    "AI includes machine learning algorithms.",
    "I enjoy eating pizza."
]

# Generate normalized embeddings
embeddings = model.encode(
    sentences,
    normalize_embeddings=True
)

# Calculate similarity matrix
similarities = model.similarity(
    embeddings,
    embeddings
)

print("Similarity Matrix:\n")
print(similarities)

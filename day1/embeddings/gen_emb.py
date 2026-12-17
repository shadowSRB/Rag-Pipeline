
from sentence_transformers import SentenceTransformer

# Load pretrained embedding model
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded successfully!")
print("Vector dimensions:", model.get_sentence_embedding_dimension())

sentences = [
    "Machine learning is a branch of artificial intelligence.",
    "Deep learning uses neural networks.",
    "The weather is sunny today."
]

# Generate embeddings
embeddings = model.encode(sentences)

print("Embedding shape:", embeddings.shape)

# Display first vector
print("\nFirst embedding:")
print(embeddings[0])


print("Maximum sequence length:")
print(model.max_seq_length)
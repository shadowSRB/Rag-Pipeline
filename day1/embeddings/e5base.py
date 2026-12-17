from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "intfloat/multilingual-e5-base"
)

documents = [
    "Adam optimizer combines momentum and adaptive learning rates."
]

query = "Explain Adam optimizer"

document_vectors = model.encode_document(documents)

query_vector = model.encode_query(query)

print(document_vectors.shape)
print(query_vector.shape)
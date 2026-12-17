
import json
import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter

# Read extracted Markdown
with open("extracted_content.md", "r", encoding="utf-8") as file:
    text = file.read()

# Initialize splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# Generate chunks
chunks = splitter.split_text(text)

documents = []

for index, chunk in enumerate(chunks):

    chunk_hash = hashlib.sha256(
        chunk.encode("utf-8")
    ).hexdigest()

    document = {
        "chunk_id": f"CHUNK_{index + 1:04d}",
        "content": chunk,
        "metadata": {
            "source": "Deep_Learning_Notes.pdf",
            "content_type": "text",
            "chunk_index": index,
            "content_hash": chunk_hash
        }
    }

    documents.append(document)

# Save as JSON
with open("chunks.json", "w", encoding="utf-8") as file:
    json.dump(documents, file, indent=4, ensure_ascii=False)

print("Chunking completed!")
print("Total chunks:", len(documents))
print("Saved to chunks.json")

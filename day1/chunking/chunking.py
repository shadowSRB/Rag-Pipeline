
# chunking.py

# STEP 1: Read extracted document
with open("extracted_content.md", "r", encoding="utf-8") as file:
    text = file.read()

# STEP 2: Define parameters
chunk_size = 500
overlap = 100

# STEP 3: Create chunks
chunks = []

start = 0

while start < len(text):

    end = start + chunk_size

    chunk = text[start:end]

    chunks.append(chunk)

    # Move forward, keeping overlap
    start += chunk_size - overlap

# STEP 4: Display chunks
print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks):

    print(f"\nCHUNK {index + 1}")
    print(chunk)

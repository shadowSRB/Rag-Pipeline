
from langchain_text_splitters import RecursiveCharacterTextSplitter

# STEP 1: Read document
with open("extracted_content.md", "r", encoding="utf-8") as file:
    text = file.read()

# STEP 2: Initialize splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]
)

# STEP 3: Split document
chunks = splitter.split_text(text)

# STEP 4: Display results
print("Total chunks:", len(chunks))

for index, chunk in enumerate(chunks):

    print(f"\nCHUNK {index + 1}")
    print(chunk)

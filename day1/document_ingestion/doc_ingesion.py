
from pathlib import Path
from docling.document_converter import DocumentConverter

# STEP 1: Specify document path
file_path = Path(
    "C:/Users/Alphabet Computers/OneDrive/Desktop/Syllbus/DL/Unit02DL.pdf"
)

# STEP 2: Check whether file exists
if not file_path.exists():
    print(f"Error: File not found at {file_path}")
    exit()

# STEP 3: Initialize document converter
converter = DocumentConverter()

# STEP 4: Convert document
result = converter.convert(str(file_path))

# STEP 5: Access structured document
doc = result.document

# STEP 6: Export as Markdown
markdown_content = doc.export_to_markdown()

# STEP 7: Save extracted content
output_path = Path("extracted_content.md")

output_path.write_text(
    markdown_content,
    encoding="utf-8"
)

print("Document ingestion completed!")
print(f"Markdown saved at: {output_path.resolve()}")

# STEP 8: Display extracted content
print("\nExtracted Content:\n")
print(markdown_content)

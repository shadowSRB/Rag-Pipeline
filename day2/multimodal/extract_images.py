
import json
import hashlib

from pathlib import Path
import pymupdf


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

PDF_PATH = (
    BASE_DIR
    / "day1"
    / "document_ingestion"
    / "Deep_Learning_Notes.pdf"
)

OUTPUT_DIR = (
    BASE_DIR
    / "day2"
    / "multimodal"
    / "extracted_images"
)

METADATA_PATH = (
    BASE_DIR
    / "day2"
    / "multimodal"
    / "image_metadata.json"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# 2. CHECK PDF
# ==========================================

if not PDF_PATH.exists():
    raise FileNotFoundError(
        f"PDF not found: {PDF_PATH}"
    )


# ==========================================
# 3. EXTRACT IMAGES
# ==========================================

document = pymupdf.open(PDF_PATH)

image_metadata = []

image_counter = 0

for page_index, page in enumerate(document):

    page_number = page_index + 1

    images = page.get_images(full=True)

    for image_index, image_info in enumerate(images):

        xref = image_info[0]

        extracted = document.extract_image(xref)

        image_bytes = extracted["image"]
        image_ext = extracted["ext"]

        # Generate image hash to identify duplicates
        image_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        image_counter += 1

        filename = (
            f"page_{page_number}_"
            f"image_{image_index + 1}."
            f"{image_ext}"
        )

        image_path = OUTPUT_DIR / filename

        image_path.write_bytes(image_bytes)

        metadata = {
            "image_id": f"IMAGE_{image_counter:04d}",
            "filename": filename,
            "image_path": str(image_path),
            "page": page_number,
            "extension": image_ext,
            "width": extracted["width"],
            "height": extracted["height"],
            "sha256": image_hash,
            "source": PDF_PATH.name
        }

        image_metadata.append(metadata)

        print(
            f"Extracted {filename} "
            f"from page {page_number}"
        )


# ==========================================
# 4. SAVE METADATA
# ==========================================

with open(
    METADATA_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        image_metadata,
        file,
        indent=4
    )


document.close()

print("\n==============================")
print("IMAGE EXTRACTION COMPLETED")
print("==============================")

print("Total images:", image_counter)

print("Images folder:", OUTPUT_DIR)

print("Metadata file:", METADATA_PATH)

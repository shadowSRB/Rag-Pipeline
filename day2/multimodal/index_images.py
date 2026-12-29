
import json
import uuid

from pathlib import Path

from sentence_transformers import SentenceTransformer

from qdrant_client import QdrantClient
from qdrant_client.models import (
    PointStruct,
    VectorParams,
    Distance
)


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]

METADATA_PATH = (
    BASE_DIR
    / "day2"
    / "multimodal"
    / "image_metadata.json"
)

DB_PATH = (
    BASE_DIR
    / "day1"
    / "vector_database"
    / "qdrant_data"
)

COLLECTION_NAME = "multimodal_images"


# ==========================================
# 2. LOAD IMAGE METADATA
# ==========================================

with open(
    METADATA_PATH,
    "r",
    encoding="utf-8"
) as file:

    images = json.load(file)


# ==========================================
# 3. ADD IMAGE DESCRIPTIONS
# ==========================================

# Add accurate descriptions after inspecting
# each image or generating them with a VLM.

descriptions = {
    "IMAGE_0001": "Add actual image description here."
}


for image in images:

    image_id = image["image_id"]

    image["description"] = descriptions.get(
        image_id,
        ""
    )


# ==========================================
# 4. FILTER DESCRIBED IMAGES
# ==========================================

images = [
    image for image in images
    if image["description"].strip()
]


if not images:
    raise ValueError(
        "No image descriptions available. "
        "Add descriptions before indexing."
    )


# ==========================================
# 5. LOAD EMBEDDING MODEL
# ==========================================

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

texts = [
    image["description"]
    for image in images
]

vectors = model.encode(
    texts,
    normalize_embeddings=True
)


# ==========================================
# 6. CONNECT TO QDRANT
# ==========================================

client = QdrantClient(
    path=str(DB_PATH)
)

if client.collection_exists(COLLECTION_NAME):

    client.delete_collection(COLLECTION_NAME)


client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(
        size=384,
        distance=Distance.COSINE
    )
)


# ==========================================
# 7. PREPARE QDRANT POINTS
# ==========================================

points = []

for image, vector in zip(images, vectors):

    points.append(
        PointStruct(
            id=str(uuid.uuid4()),

            vector=vector.tolist(),

            payload={
                "image_id": image["image_id"],
                "description": image["description"],
                "image_path": image["image_path"],
                "source": image["source"],
                "page": image["page"],
                "content_type": "image"
            }
        )
    )


# ==========================================
# 8. STORE IN QDRANT
# ==========================================

client.upload_points(
    collection_name=COLLECTION_NAME,
    points=points,
    batch_size=32,
    wait=True
)

print("Image descriptions indexed:", len(points))

client.close()

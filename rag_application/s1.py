
import os
from dotenv import load_dotenv
from pymilvus import MilvusClient

load_dotenv()

client = MilvusClient(
    uri=os.getenv("ZILLIZ_URI"),
    token=os.getenv("ZILLIZ_TOKEN")
)

COLLECTION = os.getenv("ZILLIZ_COLLECTION")

try:
    print("Connected to Zilliz!")

    print("Collections:", client.list_collections())

    if client.has_collection(COLLECTION):
        print("Collection found:", COLLECTION)
        print("Total records:", client.get_collection_stats(COLLECTION))
    else:
        print("Collection not found!")

except Exception as e:
    print("Connection failed:", e)

finally:
    client.close()

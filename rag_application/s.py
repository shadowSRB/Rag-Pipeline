
import os
import requests

ACCOUNT_ID = "bf0906501e7c48524bc3886037e7cf05"
API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")

MODEL = "@cf/baai/bge-m3"

URL = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/run/{MODEL}"

headers = {
    "Authorization": f"Bearer {API_TOKEN}",
    "Content-Type": "application/json"
}

payload = {
    "text": [
        "Retrieval Augmented Generation combines information retrieval with language models.",
        "Cloudflare Workers AI provides serverless AI inference."
    ]
}

try:
    response = requests.post(
        URL,
        headers=headers,
        json=payload,
        timeout=120
    )

    print("Status:", response.status_code)

    result = response.json()
    print("Success:", result.get("success"))

    if response.ok and result.get("success"):
        embeddings = result["result"]["data"]

        print("\nSUCCESS: BGE-M3 is working!")
        print("Number of embeddings:", len(embeddings))
        print("Embedding dimensions:", len(embeddings[0]))
        print("First 5 values:", embeddings[0][:5])

    else:
        print("\nMODEL INFERENCE FAILED")
        print(result)

except Exception as e:
    print("ERROR:", str(e))

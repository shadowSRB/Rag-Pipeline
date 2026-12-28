
import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load environment variables
load_dotenv()

API_KEY = os.getenv("VISION_API_KEY")
MODEL = os.getenv("VISION_MODEL", "gemini-3.8-flash")

if not API_KEY:
    raise ValueError("VISION_API_KEY is missing from .env")

try:
    print("Connecting to Gemini Vision API...")

    client = genai.Client(api_key=API_KEY)

    # ---------------------------------
    # TEST 1: Text API
    # ---------------------------------

    print("\nTesting text generation...")

    response = client.models.generate_content(
        model=MODEL,
        contents="Reply with: Gemini API is working!"
    )

    print("Text response:", response.text)
    print("TEXT TEST: PASSED")

    # ---------------------------------
    # TEST 2: Image understanding
    # ---------------------------------

    image_path = "image.png"

    if os.path.exists(image_path):
        print("\nTesting image understanding...")

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        image_part = types.Part.from_bytes(
            data=image_bytes,
            mime_type="image/png"
        )

        response = client.models.generate_content(
            model=MODEL,
            contents=[
                "Describe this image in detail.",
                image_part
            ]
        )

        print("Image description:", response.text)
        print("IMAGE TEST: PASSED")

    else:
        print("\nImage test skipped: test_image.jpg not found")

    print("\nALL AVAILABLE TESTS COMPLETED SUCCESSFULLY!")

except Exception as e:
    print("\nGEMINI API TEST FAILED")
    print("Error:", str(e))

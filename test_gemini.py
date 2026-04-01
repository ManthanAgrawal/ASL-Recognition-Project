import os
from google import genai
from dotenv import load_dotenv

load_dotenv()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

words = ["hello", "where", "mom"]
prompt = (
    f"Signed words: {', '.join(words)}. "
    "Make one simple English sentence using ONLY these concepts. "
    "Do not add extra information or emotions. "
    "Max 8 words. Return only the sentence."
)

try:
    print(f"Using key: {GEMINI_API_KEY[:10]}...")
    response = client.models.generate_content(
        model="gemini-2.0-flash", contents=prompt
    )
    print("SUCCESS!")
    print(response.text)
except Exception as e:
    print("ERROR:")
    print(e)


import os
from dotenv import load_dotenv
from google import genai

# Step 1: Load environment variables from .env
load_dotenv()

# Step 2: Get the Gemini API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY was not found. "
        "Check that your .env file exists and contains your API key."
    )

# Step 3: Create the Gemini client
client = genai.Client(api_key=api_key)

# Step 4: Send a prompt to Gemini
response = client.models.generate_content(
    model="gemma-4-26b-a4b-it",
    contents="What is the world talking about? Give me inn a news format, with a title and a short description of the news. Make sure to include the date of the news.",
)

# Step 5: Display the generated response
print("\n========== LLM Response ==========\n")
print(response.text)
print("\n==================================")

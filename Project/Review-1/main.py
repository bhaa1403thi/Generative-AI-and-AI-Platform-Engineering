
import os
from dotenv import load_dotenv

from llm_client import (
    GeminiProvider,
    OllamaProvider,
    LLMClient
)

# Load environment variables from .env
load_dotenv(override=True)


# 1. Select the LLM provider
provider_name = input(
    "Choose provider (gemini/ollama): "
).strip().lower()


# 2. Initialize the selected provider
if provider_name == "gemini":

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError(
            "Gemini API key not found in .env file"
        )

    provider = GeminiProvider(api_key)

elif provider_name == "ollama":

    provider = OllamaProvider("llama3.2")

else:

    raise ValueError(
        "Invalid provider selected. Choose gemini or ollama."
    )


# 3. Create the common LLM client
client = LLMClient(provider)


# 4. Get user input
prompt = input("\nEnter your question: ").strip()

if not prompt:
    raise ValueError("Prompt cannot be empty")


# 5. Generate response
answer = client.generate(prompt)


# 6. Display the response
print("\nLLM Response:")
print(answer)

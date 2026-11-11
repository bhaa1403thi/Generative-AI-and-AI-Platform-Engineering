
import unittest
from llm_client import LLMClient


# 1. Fake provider for testing
class FakeProvider:

    def generate(self, prompt):
        return "AI stands for Artificial Intelligence."


# 2. Test class
class TestLLMClient(unittest.TestCase):

    def test_generate(self):

        # Create fake provider
        provider = FakeProvider()

        # Create LLM client
        client = LLMClient(provider)

        # Generate response
        result = client.generate("Explain AI")

        # Verify expected output
        self.assertEqual(
            result,
            "AI stands for Artificial Intelligence."
        )


# 3. Run the test
if __name__ == "__main__":
    unittest.main()

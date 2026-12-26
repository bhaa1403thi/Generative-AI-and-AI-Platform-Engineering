
import requests
import time
import json
from pathlib import Path
from statistics import mean

# -------------------------------
# CONFIGURATION
# -------------------------------

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2"

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

PROMPT = """
Explain Retrieval Augmented Generation (RAG).
Include its meaning, working process, advantages,
and one practical example.
"""

# Different generation configurations
CONFIGURATIONS = [
    {
        "name": "Default",
        "temperature": 0.7,
        "num_predict": 150
    },
    {
        "name": "Low Temperature",
        "temperature": 0.2,
        "num_predict": 150
    },
    {
        "name": "Short Output",
        "temperature": 0.7,
        "num_predict": 75
    },
    {
        "name": "Long Output",
        "temperature": 0.7,
        "num_predict": 250
    }
]


# -------------------------------
# GENERATE RESPONSE
# -------------------------------

def generate_response(config):

    payload = {
        "model": MODEL_NAME,
        "prompt": PROMPT,
        "stream": False,
        "options": {
            "temperature": config["temperature"],
            "num_predict": config["num_predict"]
        }
    }

    start_time = time.time()

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=300
        )

        response.raise_for_status()
        data = response.json()

        elapsed_time = time.time() - start_time
        answer = data.get("response", "")

        return {
            "name": config["name"],
            "temperature": config["temperature"],
            "num_predict": config["num_predict"],
            "response_time": round(elapsed_time, 2),
            "output_words": len(answer.split()),
            "answer": answer,
            "error": None
        }

    except requests.RequestException as error:

        return {
            "name": config["name"],
            "temperature": config["temperature"],
            "num_predict": config["num_predict"],
            "response_time": None,
            "output_words": 0,
            "answer": "",
            "error": str(error)
        }


# -------------------------------
# RUN EXPERIMENT
# -------------------------------

def run_experiment():

    results = []

    print("\nWEEK-12: GENERATION CONFIGURATION COMPARISON")
    print("=" * 65)

    for config in CONFIGURATIONS:

        print(f"\nTesting: {config['name']}")

        result = generate_response(config)
        results.append(result)

        if result["error"]:
            print("Error:", result["error"])
        else:
            print("Response time:", result["response_time"], "seconds")
            print("Output words:", result["output_words"])

    successful = [
        result for result in results
        if result["error"] is None
    ]

    if not successful:
        print("\nNo successful results. Check Ollama and try again.")
        return

    # Choose the fastest successful configuration
    best = min(
        successful,
        key=lambda item: item["response_time"]
    )

    print("\n" + "=" * 65)
    print("EXPERIMENT SUMMARY")
    print("=" * 65)

    for result in results:
        print("\nConfiguration:", result["name"])
        print("Temperature:", result["temperature"])
        print("Maximum output tokens:", result["num_predict"])
        print("Response time:", result["response_time"])
        print("Output words:", result["output_words"])
        print("Error:", result["error"])

    # Save experiment results
    results_file = RESULTS_DIR / "generation_results.json"

    with open(results_file, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    # Create ADR-001
    adr_file = BASE_DIR / "ADR-001.md"

    adr_content = f"""# ADR-001: Generation Configuration Defaults

## Status
Accepted

## Context
Different generation configurations were tested using Ollama.
The configurations were compared using response time and output length.

## Decision
The selected configuration is: {best['name']}

- Model: {MODEL_NAME}
- Temperature: {best['temperature']}
- Maximum output tokens: {best['num_predict']}

## Evidence

- Response time: {best['response_time']} seconds
- Output words: {best['output_words']}

## Rationale
The selected configuration had the lowest measured response time
among the successful configurations in this experiment.

## Consequences
The selected configuration will be used as the initial generation
default. It should be re-evaluated if the model, hardware, prompt,
or application requirements change.

## Limitations
This experiment uses one prompt and one run per configuration.
The results may vary between runs. More prompts and repeated trials
are needed for a stronger decision.
"""

    with open(adr_file, "w", encoding="utf-8") as file:
        file.write(adr_content)

    print("\nBest configuration:", best["name"])
    print("Results saved to:", results_file)
    print("Decision record saved to:", adr_file)


# -------------------------------
# MAIN
# -------------------------------

if __name__ == "__main__":
    run_experiment()

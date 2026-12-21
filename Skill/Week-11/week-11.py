
import time
import random
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM

# --------------------------------------------------
# 1. Reproducibility
# --------------------------------------------------
SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------------------------------------
# 2. Load GPT-2
# --------------------------------------------------
model_name = "gpt2"

print("Loading GPT-2 model...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# GPT-2 does not have a separate padding token
tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

model.to(device)
model.eval()

print("Model loaded successfully.")
print("Device:", device)

# --------------------------------------------------
# 3. Golden set
# --------------------------------------------------
golden_set = {
    "G1": {
        "prompt": "Explain artificial intelligence in simple terms.",
        "expected": "A correct definition of AI in simple language, with an example."
    },

    "G2": {
        "prompt": (
            "What is the difference between supervised "
            "and unsupervised learning?"
        ),
        "expected": "Correctly explain and distinguish both learning approaches."
    },

    "G3": {
        "prompt": "Explain three applications of natural language processing.",
        "expected": "Describe three relevant NLP applications."
    },

    "G4": {
        "prompt": (
            "Describe the steps involved in training "
            "a machine learning model."
        ),
        "expected": (
            "Explain data preparation, model selection, training, "
            "evaluation and improvement in a logical order."
        )
    },

    "G5": {
        "prompt": (
            "Summarise the following paragraph:\n"
            "Machine learning enables computers to learn patterns "
            "from data. It is used in healthcare, finance, "
            "transportation and education. Its effectiveness depends "
            "on data quality, model selection and evaluation."
        ),
        "expected": (
            "A short summary retaining machine learning, its applications "
            "and the importance of data quality, model selection and evaluation."
        )
    }
}

# --------------------------------------------------
# 4. Sampling parameter values
# --------------------------------------------------
temperatures = [0.2, 0.5, 0.7, 1.0, 1.2]
top_k_values = [5, 20, 50]
top_p_values = [0.50, 0.80, 0.95]

# --------------------------------------------------
# 5. Text generation function
# --------------------------------------------------
def generate_response(prompt, temperature, top_k, top_p):

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(device)

    # Reset the random seed for reproducibility
    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    start_time = time.perf_counter()

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=80,
            do_sample=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    end_time = time.perf_counter()

    # Extract only newly generated tokens
    generated_tokens = output[0][inputs["input_ids"].shape[1]:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    generation_time = end_time - start_time

    return response.strip(), round(generation_time, 4)

# --------------------------------------------------
# 6. Run the complete sampling sweep
# --------------------------------------------------
results = []

total_runs = (
    len(golden_set)
    * len(temperatures)
    * len(top_k_values)
    * len(top_p_values)
)

run_number = 0

print("\nStarting sampling sweep...")
print("Total generations:", total_runs)

for prompt_id, item in golden_set.items():

    prompt = item["prompt"]
    expected = item["expected"]

    for temperature in temperatures:

        for top_k in top_k_values:

            for top_p in top_p_values:

                run_number += 1

                response, generation_time = generate_response(
                    prompt,
                    temperature,
                    top_k,
                    top_p
                )

                results.append({
                    "Prompt_ID": prompt_id,
                    "Prompt": prompt,
                    "Expected_Characteristics": expected,
                    "Temperature": temperature,
                    "Top_K": top_k,
                    "Top_P": top_p,
                    "Generated_Response": response,
                    "Generation_Time_Seconds": generation_time,

                    # Complete these after reviewing the output
                    "Failure_Type": "",
                    "Severity": "",
                    "Quality_Score_1_to_5": "",
                    "Reviewer_Comments": ""
                })

                print(
                    f"Run {run_number}/{total_runs} | "
                    f"{prompt_id} | T={temperature} | "
                    f"Top-k={top_k} | Top-p={top_p}"
                )

# --------------------------------------------------
# 7. Save experimental results
# --------------------------------------------------
df = pd.DataFrame(results)

df.to_csv(
    "sampling_sweep_results.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSampling sweep completed.")
print("Total responses generated:", len(df))
print("Results saved to sampling_sweep_results.csv")

print("\nSample results:")
print(
    df[
        [
            "Prompt_ID",
            "Temperature",
            "Top_K",
            "Top_P",
            "Generation_Time_Seconds"
        ]
    ].head(10).to_string(index=False)
)

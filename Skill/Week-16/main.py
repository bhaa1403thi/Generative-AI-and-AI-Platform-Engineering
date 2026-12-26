
import re
import time
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

MODEL_NAME = "all-MiniLM-L6-v2"

CHUNK_SIZES = [80, 120, 180]
K_VALUES = [1, 3, 5]

print("\nLoading Sentence Transformer model...")

embedding_model = SentenceTransformer(MODEL_NAME)

print("Model loaded successfully.")


# ==========================================
# 2. EVALUATION DATASET
# ==========================================

EVALUATION_SET = [
    {
        "query": "What is Retrieval Augmented Generation?",
        "relevant_sources": ["rag_basics.txt"]
    },
    {
        "query": "Explain information retrieval techniques.",
        "relevant_sources": ["information_retrieval.txt"]
    },
    {
        "query": "What are transformers in deep learning?",
        "relevant_sources": ["transformers.txt"]
    }
]


# ==========================================
# 3. LOAD DOCUMENTS
# ==========================================

def load_documents():
    """Read all text files from the data folder."""

    documents = []

    if not DATA_DIR.exists():
        print("Data folder does not exist.")
        return documents

    for file_path in DATA_DIR.glob("*.txt"):

        text = file_path.read_text(encoding="utf-8")

        documents.append({
            "source": file_path.name,
            "text": text
        })

    return documents


# ==========================================
# 4. CLEAN TEXT
# ==========================================

def clean_text(text):
    """Remove unwanted characters and extra spaces."""

    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# 5. SPLIT TEXT INTO CHUNKS
# ==========================================

def split_into_chunks(text, chunk_size=120, overlap=30):
    """Split documents into overlapping word chunks."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    words = text.split()

    chunks = []
    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        if end >= len(words):
            break

        start = end - overlap

    return chunks


# ==========================================
# 6. PREPARE DOCUMENT CHUNKS
# ==========================================

def prepare_chunks(chunk_size=120, overlap=30):
    """Load, clean and split documents into chunks."""

    all_chunks = []

    documents = load_documents()

    for document in documents:

        cleaned_text = clean_text(document["text"])

        pieces = split_into_chunks(
            cleaned_text,
            chunk_size,
            overlap
        )

        for number, piece in enumerate(pieces):

            all_chunks.append({
                "source": document["source"],
                "chunk_number": number,
                "text": piece
            })

    return all_chunks


# ==========================================
# 7. RETRIEVE RELEVANT CHUNKS
# ==========================================

def retrieve_from_chunks(query, chunks, k=3):
    """Retrieve the top K most similar document chunks."""

    if not chunks:
        return []

    query_embedding = embedding_model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    documents = [
        chunk["text"]
        for chunk in chunks
    ]

    document_embeddings = embedding_model.encode(
        documents,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    similarities = np.dot(
        document_embeddings,
        query_embedding
    )

    top_indices = np.argsort(similarities)[::-1][:k]

    results = []

    for index in top_indices:

        results.append({
            "source": chunks[index]["source"],
            "chunk_number": chunks[index]["chunk_number"],
            "text": chunks[index]["text"],
            "score": float(similarities[index])
        })

    return results


# ==========================================
# 8. CALCULATE HIT RATE@K AND MRR
# ==========================================

def calculate_hit_rate_and_mrr(chunks, k=3):
    """Calculate Hit Rate@K and Mean Reciprocal Rank."""

    total_queries = len(EVALUATION_SET)

    if total_queries == 0:
        return 0.0, 0.0

    hits = 0
    reciprocal_rank_sum = 0.0

    for item in EVALUATION_SET:

        query = item["query"]

        relevant_sources = set(
            item["relevant_sources"]
        )

        results = retrieve_from_chunks(
            query,
            chunks,
            k
        )

        # Check whether a relevant source appears in top K
        found = False

        for rank, result in enumerate(results, start=1):

            if result["source"] in relevant_sources:

                if not found:
                    reciprocal_rank_sum += 1.0 / rank
                    found = True

        if found:
            hits += 1

    hit_rate = hits / total_queries

    mrr = reciprocal_rank_sum / total_queries

    return hit_rate, mrr


# ==========================================
# 9. DISPLAY RETRIEVAL RESULTS
# ==========================================

def display_retrieval_results(chunks, k=3):

    print("\nSample Retrieval Results")
    print("------------------------------------------")

    for item in EVALUATION_SET:

        query = item["query"]

        print("\nQuery:", query)

        results = retrieve_from_chunks(
            query,
            chunks,
            k
        )

        for rank, result in enumerate(results, start=1):

            print(
                f"Rank {rank}: {result['source']} "
                f"| Chunk: {result['chunk_number']} "
                f"| Score: {result['score']:.4f}"
            )


# ==========================================
# 10. EXPERIMENT 4 - EVALUATION
# ==========================================

def experiment_4_evaluate():

    print("\n==========================================")
    print(" WEEK-16: RETRIEVAL EVALUATION")
    print("==========================================")

    documents = load_documents()

    if not documents:
        print("\nNo documents found.")
        print("Add .txt files inside the data folder.")
        return

    print(f"\nLoaded {len(documents)} documents.")

    all_results = []

    # Compare different chunk sizes
    for chunk_size in CHUNK_SIZES:

        print("\n==========================================")
        print(f"Testing Chunk Size: {chunk_size}")
        print("==========================================")

        chunks = prepare_chunks(
            chunk_size=chunk_size,
            overlap=30
        )

        print(f"Total chunks created: {len(chunks)}")

        if not chunks:
            print("No chunks available for evaluation.")
            continue

        # Compare different K values
        for k in K_VALUES:

            start_time = time.perf_counter()

            hit_rate, mrr = calculate_hit_rate_and_mrr(
                chunks,
                k
            )

            elapsed_time = (
                time.perf_counter() - start_time
            ) * 1000

            result = {
                "chunk_size": chunk_size,
                "k": k,
                "hit_rate": hit_rate,
                "mrr": mrr,
                "latency": elapsed_time,
                "total_chunks": len(chunks)
            }

            all_results.append(result)

            print(f"\nK Value: {k}")
            print(f"Hit Rate@{k}: {hit_rate:.4f}")
            print(f"MRR: {mrr:.4f}")
            print(f"Evaluation Time: {elapsed_time:.2f} ms")

    # ======================================
    # 11. FINAL COMPARISON
    # ======================================

    print("\n==========================================")
    print(" FINAL RETRIEVAL EVALUATION REPORT")
    print("==========================================")

    print(
        f"{'Chunk':<12}"
        f"{'K':<8}"
        f"{'Hit Rate':<14}"
        f"{'MRR':<12}"
        f"{'Time(ms)':<12}"
    )

    print("-" * 58)

    for result in all_results:

        print(
            f"{result['chunk_size']:<12}"
            f"{result['k']:<8}"
            f"{result['hit_rate']:<14.4f}"
            f"{result['mrr']:<12.4f}"
            f"{result['latency']:<12.2f}"
        )

    # ======================================
    # 12. SELECT BEST CONFIGURATION
    # ======================================

    if all_results:

        best_result = max(
            all_results,
            key=lambda result: (
                result["mrr"],
                result["hit_rate"],
                -result["latency"]
            )
        )

        print("\n==========================================")
        print(" SELECTED CONFIGURATION")
        print("==========================================")

        print("Best Chunk Size:", best_result["chunk_size"])
        print("Best K Value:", best_result["k"])
        print("Hit Rate:", round(best_result["hit_rate"], 4))
        print("MRR:", round(best_result["mrr"], 4))
        print("Evaluation Time:", round(best_result["latency"], 2), "ms")

        print(
            "\nSelection is based on MRR first, "
            "then Hit Rate, then evaluation time."
        )

        # Display sample results using selected configuration
        selected_chunks = prepare_chunks(
            chunk_size=best_result["chunk_size"],
            overlap=30
        )

        display_retrieval_results(
            selected_chunks,
            best_result["k"]
        )

    print("\nWeek-16 experiment completed successfully.")


# ==========================================
# 13. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    try:
        experiment_4_evaluate()

    except Exception as error:
        print("\nExperiment failed.")
        print("Error:", error)

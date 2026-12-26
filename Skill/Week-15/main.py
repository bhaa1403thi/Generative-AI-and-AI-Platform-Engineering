
import time
import numpy as np
import chromadb

from sentence_transformers import SentenceTransformer
from pymongo import MongoClient


# ==========================================
# 1. CONFIGURATION
# ==========================================

MONGO_URI = "mongodb://localhost:27017/"
MONGO_DATABASE = "course_rag_lab"
MONGO_COLLECTION = "course_chunks"

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "course_material"

MODEL_NAME = "all-MiniLM-L6-v2"

TOP_K = 3

# Sample queries for testing retrieval
TEST_QUERIES = [
    "What is Retrieval Augmented Generation?",
    "Explain information retrieval techniques.",
    "What are transformers in deep learning?"
]


# ==========================================
# 2. LOAD EMBEDDING MODEL
# ==========================================

print("\nLoading Sentence Transformer model...")

embedding_model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded successfully.")


# ==========================================
# 3. READ CHUNKS FROM MONGODB
# ==========================================

def read_chunks_from_mongodb():
    """Read previously stored document chunks from MongoDB."""

    client = None

    try:
        client = MongoClient(
            MONGO_URI,
            serverSelectionTimeoutMS=3000
        )

        client.admin.command("ping")

        collection = client[MONGO_DATABASE][MONGO_COLLECTION]

        chunks = list(
            collection.find({}, {"_id": 0})
        )

        return chunks

    except Exception as error:
        print("\nMongoDB connection failed.")
        print("Details:", error)
        return []

    finally:
        if client is not None:
            client.close()


# ==========================================
# 4. GENERATE DOCUMENT EMBEDDINGS
# ==========================================

def generate_embeddings(chunks):
    """Generate vector embeddings for document chunks."""

    texts = [chunk["text"] for chunk in chunks]

    embeddings = embedding_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    return embeddings


# ==========================================
# 5. CREATE CHROMA COLLECTION
# ==========================================

def create_chroma_collection(chunks, embeddings):
    """Create a persistent Chroma collection using HNSW."""

    client = chromadb.PersistentClient(
        path=CHROMA_DIR
    )

    # Delete an older collection to avoid duplicate records
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={
            "hnsw:space": "cosine",
            "hnsw:construction_ef": 100,
            "hnsw:M": 16,
            "hnsw:search_ef": 50
        }
    )

    ids = [
        str(chunk["id"])
        for chunk in chunks
    ]

    documents = [
        chunk["text"]
        for chunk in chunks
    ]

    metadatas = [
        {
            "source": str(chunk["source"]),
            "chunk_number": int(chunk["chunk_number"])
        }
        for chunk in chunks
    ]

    # Insert records in batches
    batch_size = 500

    for start in range(0, len(chunks), batch_size):

        end = start + batch_size

        collection.add(
            ids=ids[start:end],
            embeddings=embeddings[start:end].tolist(),
            documents=documents[start:end],
            metadatas=metadatas[start:end]
        )

    print(f"\nSuccessfully indexed {len(chunks)} chunks in ChromaDB.")

    return collection


# ==========================================
# 6. EXACT VECTOR SEARCH
# ==========================================

def exact_vector_search(query_embedding, document_embeddings, k=3):
    """Perform exact cosine similarity search using NumPy."""

    start_time = time.perf_counter()

    similarities = np.dot(
        document_embeddings,
        query_embedding
    )

    top_indices = np.argsort(similarities)[::-1][:k]

    elapsed_time = (
        time.perf_counter() - start_time
    ) * 1000

    return top_indices, elapsed_time


# ==========================================
# 7. HNSW APPROXIMATE SEARCH
# ==========================================

def hnsw_search(collection, query_embedding, k=3):
    """Perform approximate nearest-neighbor search using ChromaDB."""

    start_time = time.perf_counter()

    results = collection.query(
        query_embeddings=[
            query_embedding.tolist()
        ],
        n_results=k
    )

    elapsed_time = (
        time.perf_counter() - start_time
    ) * 1000

    retrieved_ids = results["ids"][0]

    return retrieved_ids, elapsed_time


# ==========================================
# 8. CALCULATE RECALL
# ==========================================

def calculate_recall(exact_indices, hnsw_ids, chunks):
    """Calculate HNSW recall against exact search."""

    exact_ids = {
        str(chunks[index]["id"])
        for index in exact_indices
    }

    hnsw_id_set = set(hnsw_ids)

    if not exact_ids:
        return 0.0

    common_results = exact_ids.intersection(
        hnsw_id_set
    )

    recall = len(common_results) / len(exact_ids)

    return recall


# ==========================================
# 9. RUN HNSW EXPERIMENT
# ==========================================

def experiment_3_hnsw():

    print("\n========================================")
    print(" WEEK-15: CHROMA HNSW EXPERIMENT")
    print("========================================")

    # Step 1: Load chunks
    print("\nStep 1: Reading chunks from MongoDB...")

    chunks = read_chunks_from_mongodb()

    if not chunks:
        print("\nNo chunks found in MongoDB.")
        print("Run the Week-14 ingestion experiment first.")
        return

    print(f"Loaded {len(chunks)} chunks.")

    # Step 2: Generate embeddings
    print("\nStep 2: Generating document embeddings...")

    document_embeddings = generate_embeddings(chunks)

    print("Document embeddings generated.")
    print("Embedding shape:", document_embeddings.shape)

    # Step 3: Create Chroma collection
    print("\nStep 3: Creating ChromaDB HNSW index...")

    collection = create_chroma_collection(
        chunks,
        document_embeddings
    )

    # Step 4: Compare exact search and HNSW
    print("\nStep 4: Comparing exact search and HNSW...")

    results_table = []

    for query in TEST_QUERIES:

        print("\n----------------------------------------")
        print("Query:", query)

        query_embedding = embedding_model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        # Exact vector search
        exact_indices, exact_latency = exact_vector_search(
            query_embedding,
            document_embeddings,
            TOP_K
        )

        # Approximate HNSW search
        hnsw_ids, hnsw_latency = hnsw_search(
            collection,
            query_embedding,
            TOP_K
        )

        # Calculate recall
        recall = calculate_recall(
            exact_indices,
            hnsw_ids,
            chunks
        )

        print("\nExact Search Results:")

        for index in exact_indices:
            print(
                "-",
                chunks[index]["source"],
                "| Chunk:",
                chunks[index]["chunk_number"]
            )

        print("\nHNSW Search Results:")

        for chunk_id in hnsw_ids:
            print("- Chunk ID:", chunk_id)

        print("\nPerformance:")

        print(
            f"Exact Search Latency: {exact_latency:.4f} ms"
        )

        print(
            f"HNSW Search Latency: {hnsw_latency:.4f} ms"
        )

        print(
            f"HNSW Recall@{TOP_K}: {recall:.4f}"
        )

        results_table.append({
            "query": query,
            "exact_latency": exact_latency,
            "hnsw_latency": hnsw_latency,
            "recall": recall
        })

    # Step 5: Display average results
    print("\n========================================")
    print(" FINAL PERFORMANCE SUMMARY")
    print("========================================")

    avg_exact = np.mean([
        result["exact_latency"]
        for result in results_table
    ])

    avg_hnsw = np.mean([
        result["hnsw_latency"]
        for result in results_table
    ])

    avg_recall = np.mean([
        result["recall"]
        for result in results_table
    ])

    print(f"\nAverage Exact Search Latency: {avg_exact:.4f} ms")
    print(f"Average HNSW Search Latency: {avg_hnsw:.4f} ms")
    print(f"Average HNSW Recall@{TOP_K}: {avg_recall:.4f}")

    print("\nExperiment 15 completed successfully.")


# ==========================================
# 10. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    try:
        experiment_3_hnsw()

    except Exception as error:
        print("\nExperiment failed.")
        print("Error:", error)

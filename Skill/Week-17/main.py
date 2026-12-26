
import re
import time
import requests
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn


# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

MODEL_NAME = "all-MiniLM-L6-v2"

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"

DEFAULT_K = 3

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(MODEL_NAME)

print("Embedding model loaded successfully.")


# ==========================================
# 2. LOAD DOCUMENTS
# ==========================================

def load_documents():
    """Read all text files from the data folder."""

    documents = []

    if not DATA_DIR.exists():
        return documents

    for file_path in DATA_DIR.glob("*.txt"):

        text = file_path.read_text(encoding="utf-8")

        documents.append({
            "source": file_path.name,
            "text": text
        })

    return documents


# ==========================================
# 3. CLEAN TEXT
# ==========================================

def clean_text(text):
    """Clean unwanted characters and spaces."""

    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# 4. SPLIT TEXT INTO CHUNKS
# ==========================================

def split_into_chunks(text, chunk_size=120, overlap=30):
    """Split text into overlapping chunks."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid overlap value.")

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
# 5. PREPARE DOCUMENT CHUNKS
# ==========================================

def prepare_chunks(chunk_size=120, overlap=30):
    """Load, clean and split course documents."""

    all_chunks = []

    documents = load_documents()

    for document in documents:

        cleaned = clean_text(document["text"])

        pieces = split_into_chunks(
            cleaned,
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
# 6. RETRIEVE RELEVANT CHUNKS
# ==========================================

def retrieve_from_chunks(query, chunks, k=3):
    """Find the top K relevant chunks using embeddings."""

    if not chunks:
        return []

    query_embedding = embedding_model.encode(
        query,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    document_texts = [
        chunk["text"]
        for chunk in chunks
    ]

    document_embeddings = embedding_model.encode(
        document_texts,
        convert_to_numpy=True,
        normalize_embeddings=True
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
# 7. BUILD CONTEXT AND CITATIONS
# ==========================================

def make_context(results):
    """Construct context and source citations."""

    context_parts = []
    citations = []

    for number, result in enumerate(results, start=1):

        source = result["source"]
        chunk_number = result["chunk_number"]

        context_parts.append(
            f"[Source {number}: {source}, "
            f"Chunk {chunk_number}]\n"
            f"{result['text']}"
        )

        citations.append({
            "citation_id": number,
            "source": source,
            "chunk_number": chunk_number,
            "relevance_score": round(result["score"], 4)
        })

    context = "\n\n".join(context_parts)

    return context, citations


# ==========================================
# 8. GROUNDED ANSWER GENERATION
# ==========================================

def generate_grounded_answer(question, context):
    """Generate an answer using only retrieved context."""

    prompt = f"""
You are a helpful course-material assistant.

Answer the user's question using ONLY the provided context.

Rules:
1. Do not invent facts.
2. Do not use outside knowledge.
3. If the answer is not available in the context,
   clearly state that the provided course material
   does not contain enough information.
4. Mention source labels such as [Source 1]
   when supporting your answer.
5. Give a clear and understandable answer.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    data = response.json()

    answer = data.get("response", "").strip()

    if not answer:
        raise ValueError("The LLM returned an empty answer.")

    return answer


# ==========================================
# 9. COMPLETE RAG ANSWER FUNCTION
# ==========================================

def rag_answer(question, k=DEFAULT_K):
    """Retrieve documents and generate a grounded answer."""

    chunks = prepare_chunks(
        chunk_size=120,
        overlap=30
    )

    if not chunks:
        return {
            "answer": "No course documents are available.",
            "citations": []
        }

    results = retrieve_from_chunks(
        question,
        chunks,
        k
    )

    if not results:
        return {
            "answer": "No relevant course material was retrieved.",
            "citations": []
        }

    context, citations = make_context(results)

    try:
        answer = generate_grounded_answer(
            question,
            context
        )

    except requests.RequestException as error:
        raise RuntimeError(
            f"Unable to connect to Ollama: {error}"
        ) from error

    return {
        "answer": answer,
        "citations": citations
    }


# ==========================================
# 10. FASTAPI REQUEST MODEL
# ==========================================

class QuestionRequest(BaseModel):

    question: str = Field(
        min_length=3,
        max_length=1000
    )

    k: int = Field(
        default=3,
        ge=1,
        le=10
    )


# ==========================================
# 11. CREATE FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="Course Material RAG API",
    description="RAG endpoint with grounded answers and citations.",
    version="1.0"
)


@app.get("/")
def home():

    return {
        "message": "Course Material RAG API is running.",
        "endpoint": "/ask",
        "documentation": "/docs"
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):
    """API endpoint for asking course-related questions."""

    start_time = time.perf_counter()

    try:

        result = rag_answer(
            request.question,
            request.k
        )

        elapsed_time = (
            time.perf_counter() - start_time
        )

        return {
            "question": request.question,
            "answer": result["answer"],
            "citations": result["citations"],
            "response_time_seconds": round(elapsed_time, 3)
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        ) from error


# ==========================================
# 12. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    print("\n==========================================")
    print(" WEEK-17: RAG API")
    print("==========================================")

    print("\nStarting FastAPI server...")

    print("API URL: http://127.0.0.1:8000")
    print("Swagger UI: http://127.0.0.1:8000/docs")

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )

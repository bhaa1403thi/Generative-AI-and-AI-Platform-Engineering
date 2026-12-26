
import re
import uuid
from pathlib import Path
from pymongo import MongoClient

# ==========================================
# 1. CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

MONGO_URI = "mongodb://localhost:27017/"
MONGO_DATABASE = "course_rag_lab"
MONGO_COLLECTION = "course_chunks"


# ==========================================
# 2. LOAD DOCUMENTS
# ==========================================

def load_documents():
    """Read every .txt file in the data folder."""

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
# 3. CLEAN TEXT
# ==========================================

def clean_text(text):
    """Remove unwanted characters and extra spaces."""

    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ==========================================
# 4. SPLIT TEXT INTO CHUNKS
# ==========================================

def split_into_chunks(text, chunk_size=120, overlap=30):
    """Split text into word chunks with overlapping context."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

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
    """Load, clean, add metadata and split documents."""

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
                "id": str(uuid.uuid4()),
                "source": document["source"],
                "chunk_number": number,
                "text": piece
            })

    return all_chunks


# ==========================================
# 6. SAVE CHUNKS TO MONGODB
# ==========================================

def save_chunks_to_mongodb(chunks):
    """Store chunk text and metadata in MongoDB."""

    client = None

    try:
        client = MongoClient(
            MONGO_URI,
            serverSelectionTimeoutMS=3000
        )

        # Check MongoDB connection
        client.admin.command("ping")

        collection = client[MONGO_DATABASE][MONGO_COLLECTION]

        # Remove previous records
        collection.delete_many({})

        # Insert new chunks
        if chunks:
            collection.insert_many(chunks)

        print(f"Successfully saved {len(chunks)} chunks in MongoDB.")

        return True

    except Exception as error:

        print("\nMongoDB connection failed.")
        print("Start MongoDB and try again.")
        print("Details:", error)

        return False

    finally:
        if client is not None:
            client.close()


# ==========================================
# 7. READ CHUNKS FROM MONGODB
# ==========================================

def read_chunks_from_mongodb():
    """Read stored chunks from MongoDB."""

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

    finally:
        if client is not None:
            client.close()


# ==========================================
# 8. EXPERIMENT 14 - INGESTION PIPELINE
# ==========================================

def experiment_2_ingestion():
    """Run the complete document ingestion experiment."""

    print("\nStep 1: Loading and processing documents...")

    chunks = prepare_chunks(
        chunk_size=120,
        overlap=30
    )

    if not chunks:
        print("\nNo course documents found.")
        print("Add .txt files inside the data folder.")
        return

    print(f"\nTotal chunks created: {len(chunks)}")

    print("\nStep 2: Saving chunks to MongoDB...")

    saved = save_chunks_to_mongodb(chunks)

    if not saved:
        print("\nIngestion could not be completed.")
        return

    print("\nStep 3: Reading chunks from MongoDB...")

    try:
        stored_chunks = read_chunks_from_mongodb()

        print(f"Total chunks retrieved: {len(stored_chunks)}")

        if stored_chunks:
            print("\nSample retrieved chunk:")
            print("------------------------------------")
            print(stored_chunks[0]["text"])
            print("------------------------------------")

    except Exception as error:
        print("Unable to read from MongoDB:", error)

    print("\nExperiment 14 completed successfully.")


# ==========================================
# 9. MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    print("========================================")
    print(" WEEK-14: DOCUMENT INGESTION PIPELINE")
    print("========================================")

    experiment_2_ingestion()

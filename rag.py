
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# =====================================
# 1. SETTINGS
# =====================================

POLICY_DIR = Path("data/policies")

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# =====================================
# 2. LOAD EMBEDDING MODEL
# =====================================

print("Loading embedding model...")

model = SentenceTransformer(EMBEDDING_MODEL)


# =====================================
# 3. CREATE CHROMA DATABASE
# =====================================

client = chromadb.Client()

collection = client.get_or_create_collection(
    name="tata_play_policies",
    metadata={"hnsw:space": "cosine"}
)


# =====================================
# 4. TEXT CHUNKING
# =====================================

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# =====================================
# 5. LOAD POLICY DOCUMENTS
# =====================================

def load_policy_documents():

    documents = []
    metadatas = []
    ids = []

    chunk_number = 0

    policy_files = sorted(POLICY_DIR.glob("*.txt"))

    if not policy_files:
        raise FileNotFoundError(
            "No policy files found in data/policies"
        )

    for file_path in policy_files:

        print("Reading:", file_path.name)

        text = file_path.read_text(encoding="utf-8")

        chunks = chunk_text(text)

        print("Chunks created:", len(chunks))

        for chunk in chunks:

            documents.append(chunk)

            metadatas.append({
                "source": file_path.name
            })

            ids.append(f"chunk_{chunk_number}")

            chunk_number += 1

    return documents, metadatas, ids


# =====================================
# 6. BUILD VECTOR DATABASE
# =====================================

def build_vector_database():

    documents, metadatas, ids = load_policy_documents()

    if not documents:
        raise ValueError("No policy chunks available")

    print("\nCreating embeddings...")

    embeddings = model.encode(
        documents,
        show_progress_bar=True
    ).tolist()

    # Replace old collection contents safely
    existing_ids = collection.get()["ids"]

    if existing_ids:
        collection.delete(ids=existing_ids)

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas,
        embeddings=embeddings
    )

    print("\nVector database created successfully!")
    print("Total policy chunks:", collection.count())


# =====================================
# 7. RETRIEVAL FUNCTION
# =====================================

def retrieve(query, k=3):

    if collection.count() == 0:
        raise ValueError(
            "Vector database is empty. Build it first."
        )

    query_embedding = model.encode(
        [query]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    for i in range(len(results["documents"][0])):

        retrieved_chunks.append({

            "text": results["documents"][0][i],

            "source": results["metadatas"][0][i]["source"],

            "distance": results["distances"][0][i]

        })

    return retrieved_chunks


# =====================================
# 8. BUILD DATABASE ON IMPORT
# =====================================

build_vector_database()


# =====================================
# 9. TEST RAG
# =====================================

if __name__ == "__main__":

    print("\nStarting Tata Play RAG system...")

    test_query = (
        "How long does a failed recharge refund take?"
    )

    print("\n--- RETRIEVAL TEST ---")

    print("Question:", test_query)

    results = retrieve(test_query, k=3)

    for number, result in enumerate(results, start=1):

        print(f"\nResult {number}")

        print("Source:", result["source"])

        print(
            "Distance:",
            round(result["distance"], 4)
        )

        print("Text:", result["text"])

    print("\nRAG system test completed!")

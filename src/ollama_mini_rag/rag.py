
from pathlib import Path
import chromadb
import ollama

# Project paths
ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = ROOT / "chroma_db"

COLLECTION_NAME = "kamalika_personal_info"

# Response when information is unavailable
FALLBACK = (
    "I'm sorry, I don't have that information about Kamalika yet. "
    "If you share it, I can answer once it is added to my knowledge base."
)

# Starting similarity threshold (cosine distance)
MAX_DISTANCE = 0.55


def split_text(text, chunk_size=700, overlap=100):
    """Divide personal information into smaller chunks."""

    text = " ".join(text.split())
    chunks = []

    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        chunks.append(text[start:end])

        if end == len(text):
            break

        start = end - overlap

    return chunks


def create_knowledge_base(file_path):
    """Read personal information and store embeddings in ChromaDB."""

    text = Path(file_path).read_text(encoding="utf-8")

    chunks = split_text(text)

    if not chunks:
        raise ValueError("Personal information file is empty!")

    client = chromadb.PersistentClient(path=str(DB_PATH))

    # Remove old collection and create a fresh one
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    print("Creating personal knowledge base...")

    result = ollama.embed(
        model="nomic-embed-text",
        input=chunks
    )

    collection.add(
        ids=[f"info_{i}" for i in range(len(chunks))],
        documents=chunks,
        embeddings=result["embeddings"]
    )

    print("Knowledge base created successfully!")


def get_answer(question):
    """Retrieve relevant information and generate an answer."""

    client = chromadb.PersistentClient(path=str(DB_PATH))

    collection = client.get_collection(COLLECTION_NAME)

    # Convert question into embedding
    result = ollama.embed(
        model="nomic-embed-text",
        input=question
    )

    question_embedding = result["embeddings"][0]

    # Retrieve relevant personal information
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=3,
        include=["documents", "distances"]
    )

    documents = results["documents"][0]
    distances = results["distances"][0]

    # Check whether relevant information exists
    if not documents or distances[0] > MAX_DISTANCE:
        return FALLBACK

    context = "\n\n".join(documents)

    system_prompt = f"""
You are a personalized chatbot about Kamalika P.

Answer the user's question using ONLY the information
provided in the PERSONAL INFORMATION section.

Rules:
1. Never invent personal information.
2. Never guess missing details.
3. Do not use outside knowledge to answer personal questions.
4. If the answer is unavailable, reply exactly:

{FALLBACK}

5. Keep answers simple, friendly and clear.

PERSONAL INFORMATION:
{context}
"""

    # Generate answer using Ollama
    response = ollama.chat(
        model="llama3.2:1b",
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": question
            }
        ]
    )

    return response["message"]["content"].strip()

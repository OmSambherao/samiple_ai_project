import os
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


# -------------------- CONFIGURATION --------------------

client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)

EMBEDDING_MODEL = os.getenv("EMBED_MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")


# -------------------- CHROMADB CLIENT --------------------

chroma = chromadb.PersistentClient(
    path=CHROMA_PATH
)


# -------------------- CREATE COLLECTION --------------------

collection = chroma.get_or_create_collection(
    name="knowledge_base",
    embedding_function=None,
    configuration={
        "hnsw": {
            "space": "cosine"
        }
    }
)


# -------------------- GET EMBEDDING --------------------

def get_embedding(text):

    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=text
    )

    return response.data[0].embedding


# -------------------- LOAD DOCUMENTS --------------------

def load_document(folder=KB_FOLDER):

    documents = []

    for filename in sorted(os.listdir(folder)):

        if not filename.endswith(".txt"):
            continue

        path = os.path.join(folder, filename)

        with open(path, "r", encoding="utf-8") as f:

            documents.append({
                "source": filename,
                "text": f.read()
            })

    return documents


# -------------------- CHUNKING --------------------

def chunk_document(document):

    chunks = []
    chunk_id = 0

    for part in document["text"].split("\n\n"):

        part = part.strip()

        if part:

            chunks.append({
                "source": document["source"],
                "chunk_id": chunk_id,
                "text": part,
                "size": len(part)
            })

            chunk_id += 1

    return chunks


# -------------------- CREATE CHUNKS --------------------

def create_chunks():

    chunks = []
    documents = load_document()

    for doc in documents:
        chunks.extend(chunk_document(doc))

    return chunks


# -------------------- SAVE CHUNKS IN CHROMADB --------------------

def save_to_chromadb(chunks):

    ids = []
    embeddings = []
    documents = []
    metadatas = []

    for chunk in chunks:

        # Unique ID for every chunk
        unique_id = f"{chunk['source']}_{chunk['chunk_id']}"

        # Generate embedding using Ollama
        vector = get_embedding(chunk["text"])

        ids.append(unique_id)

        embeddings.append(vector)

        documents.append(chunk["text"])

        metadatas.append({
            "source": chunk["source"],
            "chunk_id": chunk["chunk_id"],
            "size": chunk["size"]
        })

        print(f"Embedding generated for {unique_id}")

    if ids:

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

    print(f"{len(ids)} chunks saved in ChromaDB")


# -------------------- LOAD VECTOR STORE --------------------

def load_chunks():

    if collection.count() > 0:

        print(
            f"ChromaDB loaded with {collection.count()} chunks"
        )

    else:

        print("Creating new vector store...")

        chunks = create_chunks()

        save_to_chromadb(chunks)


# -------------------- NEAREST NEIGHBOR SEARCH --------------------

def search(query, top_k=3):

    if not query.strip() or top_k <= 0:
        return []

    count = collection.count()

    if count == 0:
        return []

    # Convert query into embedding
    query_vector = get_embedding(query)

    # Search nearest vectors using ChromaDB
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, count),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    result = []

    for i in range(len(results["ids"][0])):

        metadata = results["metadatas"][0][i]

        distance = results["distances"][0][i]

        result.append({
            "score": 1 - distance,
            "source": metadata["source"],
            "chunk_id": metadata["chunk_id"],
            "text": results["documents"][0][i],
            "size": metadata["size"]
        })

    return result


# -------------------- MAIN --------------------

if __name__ == "__main__":

    load_chunks()

    while True:

        query = input("\n🧑 User: ").strip()

        if query.lower() in ["exit", "quit", "bye"]:
            break

        if not query:
            continue

        results = search(query, top_k=3)

        for index, chunk in enumerate(results, start=1):

            print(f"\n---------- Result {index} ----------")

            print("Source:", chunk["source"])
            print("Chunk ID:", chunk["chunk_id"])
            print("Similarity:", round(chunk["score"], 4))
            print("Size:", chunk["size"])
            print("Text:", chunk["text"])

import chromadb
import ollama

# 1. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# 2. Create a separate collection for chunks
collection = client.get_or_create_collection(
    name="hr_policy_chunks"
)

# 3. Read the HR policy
with open("documents/hr_policy.txt", "r", encoding="utf-8") as file:
    document = file.read()


# 4. Split document into chunks

def split_into_chunks(text, chunk_size=300, overlap=50):
    paragraphs = text.split("\n\n")

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:
        if len(current_chunk) + len(paragraph) <= chunk_size:
            current_chunk += paragraph + "\n\n"
        else:
            if current_chunk:
                chunks.append(current_chunk.strip())

            current_chunk = paragraph + "\n\n"

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks



# 5. Generate chunks
chunks = split_into_chunks(document)

print("Total chunks:", len(chunks))

# 6. Generate embeddings for all chunks
response = ollama.embed(
    model="nomic-embed-text",
    input=chunks
)

embeddings = response["embeddings"]

# 7. Store chunks in ChromaDB
collection.upsert(
    ids=[f"hr-policy-chunk-{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings
)

print("Chunks stored successfully!")
print("Total stored chunks:", collection.count())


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



# 8. Test chunk retrieval
question = "How many annual leave days do employees receive?"

# Generate question embedding
query_response = ollama.embed(
    model="nomic-embed-text",
    input=question
)

query_embedding = query_response["embeddings"][0]

# Search individual chunks
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=1
)


# 9. Generate answer using retrieved chunk
retrieved_context = results["documents"][0][0]

llm_response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "system",
            "content": (
                "Answer only using the provided context. "
                "If the answer is unavailable, say so. "
                "Do not invent information."
            )
        },
        {
            "role": "user",
            "content": f"""
Context:
{retrieved_context}

Question:
{question}
"""
        }
    ]
)

print("\nAI Answer:")
print(llm_response["message"]["content"])


print("\nUser question:", question)
print("\nRetrieved chunk:")
print(results["documents"][0][0])

print("\nDistance:")
print(results["distances"][0][0])

print("Chunks stored successfully!")
print("Total stored chunks:", collection.count())

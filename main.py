
import chromadb
import ollama


# 1. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="hr_policy_chunks"
)


# 2. Read the HR policy
with open("documents/hr_policy.txt", "r", encoding="utf-8") as file:
    document = file.read()


# 3. Split document into chunks with overlap
def split_into_chunks(text, chunk_size=300, overlap=50):
    sentences = text.replace("\n", " ").split(". ")

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        sentence = sentence.rstrip(".") + "."

        # Add sentence if it fits
        if len(current_chunk) + len(sentence) + 1 <= chunk_size:
            current_chunk += sentence + " "

        else:
            if current_chunk:
                chunks.append(current_chunk.strip())

            # Preserve complete sentences for overlap
            words = current_chunk.strip().split()
            overlap_words = []
            overlap_length = 0

            for word in reversed(words):
                if overlap_length + len(word) + 1 > overlap:
                    break

                overlap_words.insert(0, word)
                overlap_length += len(word) + 1

            current_chunk = " ".join(overlap_words)

            if current_chunk:
                current_chunk += " "

            current_chunk += sentence + " "

    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks


chunks = split_into_chunks(document)

print("\nGenerated chunks:")

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i + 1} ({len(chunk)} characters):")
    print(chunk)

print("\nTotal chunks:", len(chunks))


# 4. Generate embeddings for all chunks
response = ollama.embed(
    model="nomic-embed-text",
    input=chunks
)

embeddings = response["embeddings"]


# 5. Store chunks in ChromaDB
collection.upsert(
    ids=[f"hr-policy-chunk-{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings
)

print("\nChunks stored successfully!")
print("Total stored chunks:", collection.count())


# 6. Get user question
question = "How many annual leave days do employees receive?"


# 7. Generate question embedding
query_response = ollama.embed(
    model="nomic-embed-text",
    input=question
)

query_embedding = query_response["embeddings"][0]


# 8. Retrieve the most relevant chunk
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=1
)

retrieved_context = results["documents"][0][0]


print("\nUser question:", question)

print("\nRetrieved chunk:")
print(retrieved_context)

print("\nDistance:")
print(results["distances"][0][0])


# 9. Generate answer using retrieved context
try:
    llm_response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an HR policy assistant. "
                    "Answer the question using only the provided context. "
                    "Give a short and direct answer. "
                    "If the answer is unavailable in the context, "
                    "say that the information is unavailable. "
                    "Do not invent information."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{retrieved_context}\n\n"
                    f"Question:\n{question}"
                )
            }
        ],
        options={
            "temperature": 0,
            "num_predict": 100
        }
    )

    print("\nAI Answer:")
    print(llm_response["message"]["content"])

except ollama.ResponseError as error:
    print("\nOllama generation error:")
    print(error)

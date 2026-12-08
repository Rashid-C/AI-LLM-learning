
import re
import chromadb
import ollama


# 1. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="hr_policy_chunks"
)


# 2. Read the HR policy document
with open("documents/hr_policy.txt", "r", encoding="utf-8") as file:
    document = file.read()


# 3. Split document into sections and generate metadata
def split_into_chunks(text):

    pattern = r"(?m)^\s*(\d+)\.\s+(.+?)\s*$"
    matches = list(re.finditer(pattern, text))

    chunks = []
    metadatas = []

    for i, match in enumerate(matches):

        start = match.start()

        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(text)

        section = text[start:end].strip()

        section_number = match.group(1)
        category = match.group(2).strip()

        chunks.append(section)

        metadatas.append({
            "department": "HR",
            "category": category,
            "document": "hr_policy.txt",
            "section_number": section_number
        })

    return chunks, metadatas


chunks, metadatas = split_into_chunks(document)

if not chunks:
    raise ValueError("No numbered HR policy sections found.")


# 4. Display generated chunks and metadata
print("\nGenerated chunks:")

for i, chunk in enumerate(chunks):

    print(f"\nChunk {i + 1}:")
    print(chunk)

    print("Metadata:", metadatas[i])

print("\nTotal chunks:", len(chunks))


# 5. Generate embeddings for document chunks
response = ollama.embed(
    model="nomic-embed-text",
    input=chunks
)

embeddings = response["embeddings"]


# 6. Store chunks, embeddings and metadata in ChromaDB
collection.upsert(
    ids=[f"hr-policy-chunk-{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings,
    metadatas=metadatas
)

print("\nChunks stored successfully!")
print("Total stored chunks:", collection.count())


# 7. Get user question
question = "How many annual leave days do employees receive?"


# 8. Generate question embedding
query_response = ollama.embed(
    model="nomic-embed-text",
    input=question
)

query_embedding = query_response["embeddings"][0]


# 9. Retrieve chunks using metadata filtering
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3,
    where={
        "category": "Annual Leave"
    },
    include=["documents", "metadatas", "distances"]
)


# 10. Apply distance threshold
MAX_DISTANCE = 0.60

filtered_chunks = []

print("\nUser question:", question)
print("\nRetrieved chunks:")

for i, chunk in enumerate(results["documents"][0]):

    distance = results["distances"][0][i]
    metadata = results["metadatas"][0][i]

    print(f"\nChunk {i + 1}:")
    print(chunk)

    print("Metadata:", metadata)
    print("Distance:", distance)

    if distance <= MAX_DISTANCE:

        filtered_chunks.append(chunk)
        print("Status: Accepted")

    else:
        print("Status: Rejected")


# 11. Prepare context
if filtered_chunks:

    retrieved_context = "\n\n".join(filtered_chunks)

    print("\nFiltered context:")
    print(retrieved_context)

else:
    retrieved_context = None


# 12. Generate answer using retrieved context
if retrieved_context is None:

    print("\nAI Answer:")
    print("The information is unavailable in the HR policy.")

else:

    try:

        llm_response = ollama.chat(
            model="llama3.2:3b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an HR policy assistant. "
                        "Answer using only the provided context. "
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

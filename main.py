
import chromadb
import ollama

# 1. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="hr_policy")

# 2. User question
question = "Does the company provide free international flights every month?"

# 3. Generate question embedding
response = ollama.embed(
    model="nomic-embed-text",
    input=question
)

query_embedding = response["embeddings"][0]

# 4. Retrieve relevant document
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=1
)

retrieved_context = results["documents"][0][0]

# 5. Send context and question to LLM
response = ollama.chat(
    model="llama3.2:3b",
    messages=[
        {
            "role": "system",
            "content": (
                "Answer only using the provided context. "
                "If the answer is not available in the context, "
                "say that the information is unavailable. "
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

# 6. Display final answer
print("Question:", question)
print("\nAI Answer:")
print(response["message"]["content"])

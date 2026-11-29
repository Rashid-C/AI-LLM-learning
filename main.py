
import chromadb
import ollama

# 1. Connect to ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(name="hr_policy")

# 2. User question
question = "How many days of vacation can an employee take?"

# 3. Convert question into embedding
response = ollama.embed(
    model="nomic-embed-text",
    input=question
)

query_embedding = response["embeddings"][0]

# 4. Search ChromaDB
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=1
)

# 5. Display result
print("User question:", question)
print("\nRetrieved document:")
print(results["documents"][0][0])

print("\nDistance:")
print(results["distances"][0][0])

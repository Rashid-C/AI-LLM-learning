
import chromadb
import ollama

# 1. Create a local ChromaDB database
client = chromadb.PersistentClient(path="./chroma_db")

# 2. Create a collection
collection = client.get_or_create_collection(
    name="hr_policy"
)

# 3. Read the HR policy document
with open("documents/hr_policy.txt", "r", encoding="utf-8") as file:
    document = file.read()

# 4. Generate embeddings
response = ollama.embed(
    model="nomic-embed-text",
    input=document
)

embedding = response["embeddings"][0]

# 5. Store document and embedding
collection.add(
    ids=["hr-policy-001"],
    documents=[document],
    embeddings=[embedding]
)

print("Document stored successfully!")
print("Total documents:", collection.count())

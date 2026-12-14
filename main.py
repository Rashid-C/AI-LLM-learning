
import re
import chromadb
import ollama
from rank_bm25 import BM25Okapi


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


# 4. Detect category from question
def detect_category(question):

    question = question.lower()

    if "salary" in question or "salaries" in question:
        return "Salary"

    elif "annual leave" in question or "leave days" in question:
        return "Annual Leave"

    elif "working hours" in question or "hours per day" in question:
        return "Working Hours"

    elif "sick leave" in question or "illness" in question or "sick" in question:
        return "Sick Leave"

    elif "leave application" in question or "leave approval" in question:
        return "Leave Application"

    return None


# 5. Reciprocal Rank Fusion
def reciprocal_rank_fusion(rankings, k=60):

    fused_scores = {}

    for ranking in rankings:

        for rank, document in enumerate(ranking, start=1):

            score = 1 / (k + rank)

            fused_scores[document] = (
                fused_scores.get(document, 0) + score
            )

    return sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )


# 6. Generate chunks
chunks, metadatas = split_into_chunks(document)

if not chunks:
    raise ValueError("No numbered HR policy sections found.")

print("\nGenerated chunks:")

for i, chunk in enumerate(chunks):

    print(f"\nChunk {i + 1}:")
    print(chunk)
    print("Metadata:", metadatas[i])

print("\nTotal chunks:", len(chunks))


# 7. Create BM25 keyword search engine
tokenized_chunks = [
    chunk.lower().split()
    for chunk in chunks
]

bm25 = BM25Okapi(tokenized_chunks)

print("\nBM25 search engine created!")


# 8. Generate embeddings for document chunks
response = ollama.embed(
    model="nomic-embed-text",
    input=chunks
)

embeddings = response["embeddings"]


# 9. Store chunks, embeddings and metadata in ChromaDB
collection.upsert(
    ids=[f"hr-policy-chunk-{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings,
    metadatas=metadatas
)

print("\nChunks stored successfully!")
print("Total stored chunks:", collection.count())


# 10. Get user question
question = "When is salary paid?"

category = detect_category(question)

print("\nUser question:", question)
print("Detected category:", category)


# 11. BM25 keyword search
tokenized_query = question.lower().split()

bm25_scores = bm25.get_scores(tokenized_query)

ranked_results = sorted(
    zip(bm25_scores, chunks),
    key=lambda item: item[0],
    reverse=True
)

print("\nBM25 Search Results:")

for score, chunk in ranked_results:

    print(f"\nScore: {score:.4f}")
    print(chunk)


# 12. Generate question embedding
query_response = ollama.embed(
    model="nomic-embed-text",
    input=question
)

query_embedding = query_response["embeddings"][0]


# 13. Retrieve chunks from ChromaDB
query_args = {
    "query_embeddings": [query_embedding],
    "n_results": 3,
    "include": ["documents", "metadatas", "distances"]
}

if category:
    query_args["where"] = {"category": category}

results = collection.query(**query_args)


# 14. Prepare BM25 ranking
# Apply the same category filter to BM25
bm25_ranking = [
    chunk
    for score, chunk in ranked_results
    if score > 0
    and (
        category is None
        or any(
            chunk == stored_chunk
            and metadata["category"] == category
            for stored_chunk, metadata in zip(chunks, metadatas)
        )
    )
]


# 15. Prepare semantic ranking
MAX_DISTANCE = 0.60

semantic_ranking = []

print("\nChromaDB Semantic Search Results:")

for i, chunk in enumerate(results["documents"][0]):

    distance = results["distances"][0][i]

    print(f"\nDistance: {distance:.4f}")
    print(chunk)

    if distance <= MAX_DISTANCE:

        semantic_ranking.append(chunk)
        print("Status: Accepted")

    else:
        print("Status: Rejected")


# 16. Combine rankings using RRF
hybrid_results = reciprocal_rank_fusion([
    bm25_ranking,
    semantic_ranking
])

print("\nHybrid Retrieval Results:")

for rank, (chunk, score) in enumerate(hybrid_results, start=1):

    print(f"\nRank: {rank}")
    print(f"RRF Score: {score:.4f}")
    print(chunk)


# 17. Prepare final context
# Require at least one accepted semantic result for now.
# This prevents weak BM25 keyword matches alone from
# supplying irrelevant context to the LLM.

if semantic_ranking and hybrid_results:

    retrieved_context = "\n\n".join(
        chunk for chunk, score in hybrid_results[:3]
    )

else:

    retrieved_context = None


print("\nFinal Hybrid Context:")

if retrieved_context:
    print(retrieved_context)
else:
    print("No sufficiently relevant context found.")


# 18. Generate answer using retrieved context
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
        "num_predict": 100,
        "num_gpu": 0,
        "num_ctx": 2048,
        "repeat_penalty": 1.1
    }
)

        print("\nAI Answer:")
        print(llm_response["message"]["content"])

    except ollama.ResponseError as error:

        print("\nOllama generation error:")
        print(error)


# 19. Test category detection
test_questions = [
    "When is salary paid?",
    "How many annual leave days?",
    "How many hours per day?",
    "What happens if an employee is sick?",
    "When can I get free international flights?"
]

print("\nCategory Detection Tests:")

for test_question in test_questions:

    detected = detect_category(test_question)

    print(f"\nQuestion: {test_question}")
    print(f"Detected category: {detected}")
    print("-" * 40)

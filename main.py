
import ollama

text = """
Employees are entitled to 30 calendar days
of annual leave after completing one year of service.
"""

response = ollama.embed(
    model="nomic-embed-text",
    input=text
)

embedding = response["embeddings"][0]

print("Embedding generated successfully!")
print("Vector length:", len(embedding))
print("First 5 values:", embedding[:5])

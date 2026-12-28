
import chromadb
from sentence_transformers import SentenceTransformer

# Step 1: Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 2: Connect to existing ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# Step 3: Access collection
collection = client.get_collection(
    name="aws_knowledge"
)

# Step 4: Ask a question
question = "What AWS service is used for data integration?"

# Step 5: Generate query embedding
query_embedding = model.encode(question).tolist()

# Step 6: Perform vector similarity search
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=3
)

# Step 7: Display retrieved results
print("\nUser Question:", question)
print("\nRetrieved Documents:")
print("--------------------------------")

for i in range(len(results["documents"][0])):

    print("\nResult:", i + 1)
    print("Text:", results["documents"][0][i])
    print("Metadata:", results["metadatas"][0][i])
    print("Distance:", results["distances"][0][i])

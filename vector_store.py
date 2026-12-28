
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Load AWS document
file_path = "documents/aws_notes.txt"

with open(file_path, "r", encoding="utf-8") as file:
    document_text = file.read()

# Step 2: Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_text(document_text)

# Step 3: Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 4: Generate embeddings
embeddings = model.encode(chunks).tolist()

# Step 5: Connect to persistent ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")

# Step 6: Create collection
collection = client.get_or_create_collection(
    name="aws_knowledge"
)

# Step 7: Store chunks, embeddings and metadata
collection.upsert(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    documents=chunks,
    embeddings=embeddings,
    metadatas=[
        {
            "source": "aws_notes.txt",
            "chunk_number": i + 1
        }
        for i in range(len(chunks))
    ]
)

# Step 8: Verify storage
print("Documents stored successfully!")
print("Total records:", collection.count())

# Display stored records
results = collection.get()

for i in range(len(results["ids"])):
    print("\nID:", results["ids"][i])
    print("Metadata:", results["metadatas"][i])
    print("Text:", results["documents"][i])

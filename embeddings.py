
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Load AWS document
file_path = "documents/aws_notes.txt"

with open(file_path, "r", encoding="utf-8") as file:
    document_text = file.read()

# Step 2: Split document into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_text(document_text)

# Step 3: Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 4: Generate embeddings
embeddings = model.encode(chunks)

# Step 5: Display results
print("Total chunks:", len(chunks))
print("Total embeddings:", len(embeddings))
print("Embedding dimensions:", len(embeddings[0]))

# Step 6: Display each chunk and its embedding shape
for i, embedding in enumerate(embeddings, start=1):
    print(f"\nChunk {i}")
    print("Text:", chunks[i - 1])
    print("Vector dimensions:", len(embedding))
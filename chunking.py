
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Load AWS notes
file_path = "documents/aws_notes.txt"

with open(file_path, "r", encoding="utf-8") as file:
    document_text = file.read()

# Step 2: Create text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

# Step 3: Split document
chunks = splitter.split_text(document_text)

# Step 4: Attach metadata
chunked_documents = []

for i, chunk in enumerate(chunks, start=1):

    chunk_data = {
        "chunk_id": f"chunk_{i}",
        "text": chunk,
        "metadata": {
            "source": "aws_notes.txt",
            "chunk_number": i
        }
    }

    chunked_documents.append(chunk_data)

# Step 5: Display results
for document in chunked_documents:
    print("\nChunk ID:", document["chunk_id"])
    print("Metadata:", document["metadata"])
    print("Text:", document["text"])
    print("-" * 50)

print("\nTotal chunks:", len(chunked_documents))

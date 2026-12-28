
from rank_bm25 import BM25Okapi

# Step 1: Load AWS document
file_path = "documents/aws_notes.txt"

with open(file_path, "r", encoding="utf-8") as file:
    document_text = file.read()

# Step 2: Split document into chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_text(document_text)

# Step 3: Tokenize documents
tokenized_documents = [
    chunk.lower().split()
    for chunk in chunks
]

# Step 4: Create BM25 index
bm25 = BM25Okapi(tokenized_documents)

# Step 5: User question
question = "What AWS service is used for data integration?"

# Step 6: Tokenize query
tokenized_query = question.lower().split()

# Step 7: Search using BM25
scores = bm25.get_scores(tokenized_query)

# Step 8: Rank documents
ranked_results = sorted(
    zip(chunks, scores),
    key=lambda x: x[1],
    reverse=True
)

# Step 9: Display results
print("\nBM25 Search Results")
print("-----------------------------")

for i, (document, score) in enumerate(ranked_results[:3], start=1):
    print(f"\nResult {i}")
    print("Text:", document)
    print("BM25 Score:", score)

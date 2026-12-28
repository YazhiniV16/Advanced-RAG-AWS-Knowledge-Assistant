
import chromadb
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

# 1. Load AWS document
with open("documents/aws_notes.txt", "r", encoding="utf-8") as file:
    document_text = file.read()

# 2. Split document into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)
chunks = splitter.split_text(document_text)

# Create matching IDs for both search methods
chunk_ids = [f"chunk_{i}" for i in range(len(chunks))]

# 3. Load embedding model and ChromaDB
model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="aws_knowledge")

# 4. Vector Search
question = "What AWS service is used for data integration?"

query_embedding = model.encode(question).tolist()

vector_results = collection.query(
    query_embeddings=[query_embedding],
    n_results=min(3, collection.count())
)

vector_ids = vector_results["ids"][0]

# 5. BM25 Search
tokenized_chunks = [chunk.lower().split() for chunk in chunks]
bm25 = BM25Okapi(tokenized_chunks)

tokenized_query = question.lower().split()
bm25_scores = bm25.get_scores(tokenized_query)

bm25_ranked_indices = sorted(
    range(len(bm25_scores)),
    key=lambda i: bm25_scores[i],
    reverse=True
)[:3]

bm25_ids = [chunk_ids[i] for i in bm25_ranked_indices]

# 6. Reciprocal Rank Fusion
rrf_scores = {}
rrf_constant = 60

rankings = [vector_ids, bm25_ids]

for ranking in rankings:
    for rank, document_id in enumerate(ranking, start=1):
        if document_id not in rrf_scores:
            rrf_scores[document_id] = 0

        rrf_scores[document_id] += (
            1 / (rrf_constant + rank)
        )

# 7. Sort by RRF score
ranked_ids = sorted(
    rrf_scores,
    key=lambda doc_id: rrf_scores[doc_id],
    reverse=True
)

# 8. Display Hybrid Search results
print("\nHybrid Search Results using RRF")
print("--------------------------------")

for i, document_id in enumerate(ranked_ids, start=1):
    chunk_index = int(document_id.split("_")[1])

    print(f"\nResult {i}")
    print("Text:", chunks[chunk_index])
    print("RRF Score:", rrf_scores[document_id])

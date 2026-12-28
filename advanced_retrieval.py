
import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

# --------------------------------
# 1. Load documents and create chunks
# --------------------------------

with open("documents/aws_notes.txt", "r", encoding="utf-8") as file:
    document_text = file.read()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_text(document_text)

chunk_ids = [f"chunk_{i}" for i in range(len(chunks))]

# --------------------------------
# 2. Load Vector Database
# --------------------------------

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="aws_knowledge")

# --------------------------------
# 3. Load Cross-Encoder
# --------------------------------

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# --------------------------------
# 4. Define retrieval function
# --------------------------------

def retrieve_documents(question, top_k=3):

    # Vector Search
    query_embedding = embedding_model.encode(
        question
    ).tolist()

    vector_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(5, collection.count())
    )

    vector_ids = vector_results["ids"][0]

    # BM25 Search
    tokenized_chunks = [
        chunk.lower().split()
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_chunks)

    tokenized_query = question.lower().split()

    bm25_scores = bm25.get_scores(tokenized_query)

    bm25_indices = sorted(
        range(len(bm25_scores)),
        key=lambda i: bm25_scores[i],
        reverse=True
    )[:5]

    bm25_ids = [
        chunk_ids[i]
        for i in bm25_indices
    ]

    # RRF
    rrf_scores = {}
    rrf_constant = 60

    for ranking in [vector_ids, bm25_ids]:

        for rank, doc_id in enumerate(ranking, start=1):

            rrf_scores[doc_id] = (
                rrf_scores.get(doc_id, 0)
                + 1 / (rrf_constant + rank)
            )

    ranked_ids = sorted(
        rrf_scores,
        key=lambda doc_id: rrf_scores[doc_id],
        reverse=True
    )

    # Select candidate documents
    candidate_chunks = [
        chunks[int(doc_id.split("_")[1])]
        for doc_id in ranked_ids
    ]

    # Cross-Encoder Reranking
    pairs = [
        [question, chunk]
        for chunk in candidate_chunks
    ]

    rerank_scores = reranker.predict(pairs)

    reranked_results = sorted(
        zip(candidate_chunks, rerank_scores),
        key=lambda x: float(x[1]),
        reverse=True
    )

    return reranked_results[:top_k]


# --------------------------------
# 5. Test the retrieval pipeline
# --------------------------------

question = "What AWS service is used for data integration?"

results = retrieve_documents(question)

print("\nAdvanced RAG Retrieval Results")
print("--------------------------------")

for rank, (document, score) in enumerate(results, start=1):

    print(f"\nRank: {rank}")
    print("Document:", document)
    print("Cross-Encoder Score:", float(score))

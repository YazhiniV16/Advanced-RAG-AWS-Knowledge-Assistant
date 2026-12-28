
import chromadb
import ollama

from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi


# --------------------------------
# 1. Load AWS Documents
# --------------------------------

with open("documents/aws_notes.txt", "r", encoding="utf-8") as file:
    document_text = file.read()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = splitter.split_text(document_text)

chunk_ids = [f"chunk_{i}" for i in range(len(chunks))]

chunk_metadatas = [
    {
        "source": "aws_notes.txt",
        "chunk_number": i + 1
    }
    for i in range(len(chunks))
]


# --------------------------------
# 2. Load Models and ChromaDB
# --------------------------------

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection(name="aws_knowledge")


# --------------------------------
# 3. Retrieval Function
# --------------------------------

def retrieve_documents(question, top_k=3):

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

    for ranking in [vector_ids, bm25_ids]:
        for rank, doc_id in enumerate(ranking, start=1):
            rrf_scores[doc_id] = (
                rrf_scores.get(doc_id, 0)
                + 1 / (60 + rank)
            )

    ranked_ids = sorted(
        rrf_scores,
        key=lambda doc_id: rrf_scores[doc_id],
        reverse=True
    )

    candidate_chunks = [
        chunks[int(doc_id.split("_")[1])]
        for doc_id in ranked_ids
    ]

    # Cross-Encoder Reranking
    pairs = [
        [question, chunk]
        for chunk in candidate_chunks
    ]

    scores = reranker.predict(pairs)

    reranked_results = sorted(
        zip(candidate_chunks, scores),
        key=lambda x: float(x[1]),
        reverse=True
    )

    final_results = []

    for document, score in reranked_results[:top_k]:

            chunk_index = chunks.index(document)

            metadata = chunk_metadatas[chunk_index]

            final_results.append({
                 "text": document,
                 "score": float(score),
                 "source": metadata["source"],
                 "chunk_number": metadata["chunk_number"]
              })

    # Minimum Cross-Encoder relevance score
    CONFIDENCE_THRESHOLD = 0.0

    # Keep only relevant documents
    filtered_results = [
        result
        for result in final_results
        if result["score"] >= CONFIDENCE_THRESHOLD
    ]

    return filtered_results


# --------------------------------
# 4. Generate Answer using Ollama
# --------------------------------

def generate_answer(question, retrieved_documents):

    context = "\n\n".join(
    result["text"]
    for result in retrieved_documents
)

    prompt = f"""
You are an AWS Data Engineering assistant.

Answer the question using only the provided context.

If the answer is not available in the context,
say:
"I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""

    response = ollama.generate(
        model="qwen2.5:3b",
        prompt=prompt
    )

    return response["response"]


# --------------------------------
# 5. Complete RAG Pipeline
# --------------------------------

question = "What is AWS Glue used for?"

retrieved_documents = retrieve_documents(question)

answer = generate_answer(
    question,
    retrieved_documents
)

print("\nUser Question:")
print(question)

print("\nRetrieved Documents:")

for i, result in enumerate(retrieved_documents, start=1):

    print(f"\nDocument {i}:")
    print("Text:", result["text"])
    print("Source:", result["source"])
    print("Chunk Number:", result["chunk_number"])
    print("Reranking Score:", result["score"])

print("\nFinal RAG Answer:")
print(answer)

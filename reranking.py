
from sentence_transformers import CrossEncoder

# 1. Load Cross-Encoder model
model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# 2. User question
question = "What is AWS Glue used for?"

# 3. Retrieved documents
documents = [
    "Python is a programming language.",
    "AWS Glue is a serverless data integration service.",
    "Amazon S3 is an object storage service.",
    "AWS Glue is used to build ETL pipelines."
]

# 4. Create question-document pairs
pairs = [
    [question, document]
    for document in documents
]

# 5. Predict relevance scores
scores = model.predict(pairs)

# 6. Combine documents and scores
ranked_results = sorted(
    zip(documents, scores),
    key=lambda x: float(x[1]),
    reverse=True
)

# 7. Display reranked documents
print("\nCross-Encoder Reranking Results")
print("--------------------------------")

for i, (document, score) in enumerate(ranked_results, start=1):
    print(f"\nRank: {i}")
    print("Document:", document)
    print("Relevance Score:", float(score))

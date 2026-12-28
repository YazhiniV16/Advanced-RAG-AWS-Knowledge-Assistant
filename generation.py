
import ollama

# 1. User question
question = "What is AWS Glue used for?"

# 2. Retrieved context
context = """
AWS Glue is a serverless data integration service
provided by Amazon Web Services.

It is used to discover, prepare, transform,
and integrate data from different sources.

AWS Glue supports ETL pipelines.
"""

# 3. Create RAG prompt
prompt = f"""
You are an AWS Data Engineering assistant.

Answer the question using only the
provided context.

If the answer is not available in the context,
say:
"I don't know based on the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""

# 4. Generate answer using Ollama
response = ollama.generate(
    model="qwen2.5:3b",
    prompt=prompt
)

# 5. Display answer
print("\nUser Question:")
print(question)

print("\nGenerated Answer:")
print(response["response"])

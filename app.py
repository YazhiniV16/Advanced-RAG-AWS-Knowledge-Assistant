
import streamlit as st

from rag_pipeline import (
    retrieve_documents,
    generate_answer
)

st.set_page_config(
    page_title="AWS Knowledge Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("AWS Knowledge Assistant")
st.caption(
    "Advanced RAG using ChromaDB, BM25, RRF, "
    "Cross-Encoder and Qwen 2.5 3B"
)

# Initialize conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Accept a new question
question = st.chat_input("Ask your AWS question...")

if question:

    # Save user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.spinner("Retrieving relevant documents..."):
        retrieved_documents = retrieve_documents(question)

    if not retrieved_documents:

        answer = (
            "I don't know based on the provided documents. "
            "No sufficiently relevant information was found."
        )

    else:
        with st.spinner("Generating answer..."):
            answer = generate_answer(
                question,
                retrieved_documents
            )

    # Save assistant response and sources
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer,
        "sources": retrieved_documents
    })

# Display conversation history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display retrieved sources
        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:
                with st.expander("View Retrieved Sources"):

                    for i, result in enumerate(
                        sources, start=1
                    ):
                        st.write(f"Source {i}")
                        st.write(
                            "Document:",
                            result["source"]
                        )
                        st.write(
                            "Chunk Number:",
                            result["chunk_number"]
                        )
                        st.write(
                            "Cross-Encoder Score:",
                            round(result["score"], 4)
                        )
                        st.write("Retrieved Text:")
                        st.write(result["text"])
                        st.divider()

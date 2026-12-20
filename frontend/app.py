# ============================================================
# AuroraStay Streamlit Frontend Application (Port 8501)
# ============================================================

import streamlit as st
import requests

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
BACKEND_URL = "http://localhost:7860"

# ---------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Aurora Stays",
    page_icon="🏨",
    layout="wide"
)

# ---------------------------------------------------------
# Sidebar - Model & Retrieval Parameters
# ---------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Parameters")

    k = st.slider(
        "k (chunks to retrieve)",
        min_value=1,
        max_value=10,
        value=3,
        help="Number of relevant policy chunks fetched from the vector store."
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        help="Higher values make the output more creative; lower values make it more focused."
    )

    max_tokens = st.slider(
        "Max tokens",
        min_value=64,
        max_value=2048,
        value=512,
        step=64,
        help="Maximum number of tokens in the generated answer."
    )

# ---------------------------------------------------------
# Main Interface
# ---------------------------------------------------------
st.title("🏨 Aurora Stays")
st.write("Ask a question about Aurora Stays policies.")

# Response mode selector (Answer only vs. Answer + Supporting Source Chunks)
response_type = st.radio(
    "Response mode",
    ["Answer only", "Answer + Relevant Chunks"],
    horizontal=True
)

# Natural-language query input box
query = st.text_input(
    "Your question",
    placeholder="e.g., Is breakfast free at the Miami Brickell property?"
)

# ---------------------------------------------------------
# Submit Query to Flask Backend API
# ---------------------------------------------------------
if st.button("Submit", type="primary"):
    if not query.strip():
        st.warning("Please enter a question.")
    else:
        # Select backend endpoint based on chosen response mode
        if response_type == "Answer only":
            endpoint = "/v1/answer"
        else:
            endpoint = "/v1/answer_with_relevant_chunks"

        # Assemble JSON request payload
        payload = {
            "query": query,
            "k": k,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        try:
            with st.spinner("Thinking…"):
                response = requests.post(
                    f"{BACKEND_URL}{endpoint}",
                    json=payload
                )

            if response.status_code == 200:
                result = response.json()

                # Mode 1: Display grounded answer only
                if response_type == "Answer only":
                    st.subheader("Answer")
                    st.write(result["answer"])

                # Mode 2: Display grounded answer + expandable supporting source chunks
                else:
                    st.subheader("Answer")
                    st.write(result["answer"])

                    st.subheader("Relevant Chunks")
                    for i, chunk in enumerate(result["relevant_chunks"], start=1):
                        with st.expander(f"Chunk {i}"):
                            st.write(chunk)
            else:
                st.error(
                    f"Unable to get a response from the RAG API. "
                    f"Status code: {response.status_code}"
                )

        except requests.exceptions.RequestException:
            st.error(
                "Unable to connect to the RAG API. "
                "Please make sure the backend service is running."
            )

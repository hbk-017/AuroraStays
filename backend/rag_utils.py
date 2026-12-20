# ============================================================
# AuroraStay RAG Utility Functions (Retrieval & Grounded Generation)
# ============================================================

import os
from langchain_openai import ChatOpenAI


# Retrieve the top-k most semantically similar chunks from the FAISS vector store
def retrieve(query: str, k: int = 3, vectorstore=None) -> list[str]:
    results = vectorstore.similarity_search(query, k=k)
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]


# Generate a strictly grounded policy answer using the 10-rule prompt
def generate(query: str, retrieved_chunks: list[str], model) -> str:
    prompt = f"""
    You are an AI assistant answering questions about AuroraStay Hotels policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use only information explicitly supported by the retrieved policy information.
    2. Do not use outside knowledge, assumptions, or information not present in the retrieved policy information.
    3. Include all relevant information needed to answer the query completely.
    4. Do not omit important conditions, exclusions, limitations, exceptions, or coverage details.
    5. Focus only on information directly relevant to the user's query.
    6. Do not include unrelated information from the retrieved policy information.
    7. Answer the user's specific question directly and ensure the response addresses what was asked.
    8. Keep the answer concise, clear, and easy to understand.
    9. Do not invent benefits, exclusions, limits, waiting periods, conditions, or coverage details.
    10. If the information is insufficient, say:
        "The available policy documents do not contain enough information to answer this question."
        If the retrieved information conflicts, clearly mention the conflict.

    Answer:
    """
    return model.invoke(prompt)


# End-to-end RAG pipeline combining retrieval and LLM generation
def rag(
    query: str,
    k: int = 3,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Read OpenAI credentials injected via GitHub Codespaces environment variables
    llm_kwargs = {
        "model": model_name,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "openai_api_key": os.getenv("OPENAI_API_KEY"),
    }
    if os.getenv("OPENAI_API_BASE"):
        llm_kwargs["openai_api_base"] = os.getenv("OPENAI_API_BASE")

    model = ChatOpenAI(**llm_kwargs)

    # Step 1: Retrieve top-k policy chunks
    retrieved_chunks = retrieve(query=query, k=k, vectorstore=vectorstore)

    # Step 2: Generate strictly grounded answer
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks

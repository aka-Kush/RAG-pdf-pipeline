import os

from langchain_groq import ChatGroq

from src.retrieval.retrieve import Retrieval


def prompt(retriever: Retrieval, query: str, model_name: str = "llama-3.1-8b-instant"):

    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    print(f"Initializing llm model {model_name}")
    llm = ChatGroq(
        api_key=GROQ_API_KEY, model=model_name, temperature=0.1, max_tokens=1024
    )

    results = retriever.retrieve(query)

    context = "\n\n".join([doc["content"] for doc in results]) if results else ""

    prompt = f"""
        Use the following context to answer the question
        Context :
        {context}

        Question:
        {query}
    """

    response = llm.invoke(prompt)
    return response.content

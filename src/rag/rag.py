from src.ingestion.chunker import chunker
from src.ingestion.embedding import Embedder
from src.ingestion.loader import load_docs
from src.rag.prompt import prompt
from src.retrieval.retrieve import Retrieval
from src.vectorstore.vectorstore import VectorStore


def rag():
    docs = load_docs()
    chunks = chunker(docs=docs)
    embedder = Embedder()
    embeddings = embedder.embedding_doc(chunks=chunks)

    vectorstore = VectorStore()
    vectorstore.add_docs(chunks, embeddings)

    retrieve = Retrieval(embedder, vectorstore)

    query = input("Enter your query: ")
    response = prompt(retriever=retrieve, query=query)
    print(response)

from typing import Any, Dict, List

from src.ingestion.embedding import Embedder
from src.vectorstore.vectorstore import VectorStore


class Retrieval:
    def __init__(self, embedding: Embedder, vectorstore: VectorStore):
        self.embedding = embedding
        self.vectorstore = vectorstore

    def retrieve(self, query: str, top_n: int = 5) -> List[Dict[str, Any]]:
        embedding_query = self.embedding.embedding_query(query)

        results = self.vectorstore.collection.query(
            query_embeddings=[embedding_query.tolist()], n_results=top_n
        )

        retrieved_docs = []

        if results and results["documents"][0]:
            distances = results["distances"][0]
            ids = results["ids"][0]
            metadatas = results["metadatas"][0]
            documents = results["documents"][0]

            for i, (distance, doc_id, metadata, document) in enumerate(
                zip(distances, ids, metadatas, documents)
            ):

                retrieved_docs.append(
                    {
                        "id": doc_id,
                        "content": document,
                        "metadata": metadata,
                        "rank": i + 1,
                        "distance": distance,
                    }
                )
            return retrieved_docs
        else:
            print("No relevant docs found")
            return []

from typing import Any, List

import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.__initialize_model()

    def __initialize_model(self):
        print(f"Loading model {self.model_name}")
        self.model = SentenceTransformer(self.model_name)

    def embedding_doc(self, chunks: List[Any]) -> np.ndarray:
        print("Starting Embedding..")
        texts = [doc.page_content for doc in chunks]

        embeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"Embedding completed! Shape = {embeddings.shape}")

        return embeddings

    def embedding_query(self, query: str) -> np.ndarray:
        print("Starting Query Embedding..")
        embedding_query = self.model.encode(query, show_progress_bar=True)
        print(f"Query Embedding completed!")

        return embedding_query

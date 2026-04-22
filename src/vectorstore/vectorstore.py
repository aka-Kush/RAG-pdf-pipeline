import os
import uuid
from pathlib import Path
from typing import Any, List

import numpy as np
from chromadb import PersistentClient


class VectorStore:
    def __init__(
        self, collection_name: str = "rag-collection", persistent_path: str = "./store"
    ):
        self.BASE_DIR = Path(__file__).resolve().parent
        self.collection = None
        self.collection_name = collection_name
        self.client = None
        self.persistent_path = persistent_path
        self.__initialize_store()

    def __initialize_store(self):
        print("Initializing vector store")
        store_path = Path(self.BASE_DIR / self.persistent_path).resolve()
        os.makedirs(store_path, exist_ok=True)

        self.client = PersistentClient(path=store_path)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name
        )
        print(
            f"Vector Store created at {store_path}, collection name {self.collection_name}"
        )

    def add_docs(self, docs: List[Any], embeddings: np.ndarray):

        if len(docs) != len(embeddings):
            raise ValueError("Number of docs and embeddings are not same")

        print("Adding data to store...")

        ids = []
        metadatas = []
        texts = []
        embeddings_out = []

        for i, (doc, embedding) in enumerate(zip(docs, embeddings)):
            doc_id = f"doc_{i}_{uuid.uuid4().hex[:8]}"
            ids.append(doc_id)

            metadata = dict(doc.metadata) if doc.metadata else {}
            metadata["doc_index"] = i
            metadatas.append(metadata)

            texts.append(doc.page_content)
            embeddings_out.append(embedding.tolist())

        self.collection.add(
            ids=ids, embeddings=embeddings_out, documents=texts, metadatas=metadatas
        )
        print(f"Collection count = {self.collection.count()}")

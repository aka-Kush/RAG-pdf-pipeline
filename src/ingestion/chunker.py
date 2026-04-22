from typing import Any, List

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunker(docs: List[Any], chunk_overlap: int = 300, chunk_size: int = 1000):
    print("Starting chunking of data!")
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_overlap=chunk_overlap,
        chunk_size=chunk_size,
        length_function=len,
    )

    chunks = splitter.split_documents(docs)
    print(f"Chunking completed! {len(chunks)} chunks created.")
    return chunks

from pathlib import Path

from langchain_community.document_loaders import PyPDFDirectoryLoader

BASE_DIR = Path(__file__).resolve().parent


def load_docs(pdf_dir: str = "../data/"):
    pdf_path = Path(BASE_DIR / pdf_dir).resolve()
    pdfs = list(pdf_path.glob("**/*.pdf"))
    print(f"Found {len(pdfs)} pdfs")
    print("Converting to Documents!")
    docs = PyPDFDirectoryLoader(path=pdf_path).load()
    print("Done!")

    return docs
